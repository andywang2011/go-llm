package llm

import (
	"context"
	"errors"
	"iter"
	"sort"
	"strings"
	"time"
)

// StreamEvent is one increment of a streamed chat response. Several fields
// may be set in one event; empty fields carry nothing.
type StreamEvent struct {
	// ID and Model identify the response; set on the first event at least.
	ID    string
	Model string
	// TextDelta is the next piece of answer text.
	TextDelta string
	// ReasoningDelta is the next piece of reasoning text.
	ReasoningDelta string
	// ReasoningSignature completes a signed reasoning block.
	ReasoningSignature string
	// ToolCall is a fragment of a tool call; fragments with the same Index
	// belong to one call. ID and Name arrive in the first fragment.
	ToolCall *ToolCallDelta
	// Images carries generated images for multimodal models that return them inline.
	Images []Image
	// FinishReason is set on the event that ends a choice.
	FinishReason    FinishReason
	RawFinishReason string
	// Usage is set when the vendor reports usage, usually on the last event.
	Usage *Usage
}

// ToolCallDelta is a fragment of a streamed tool call.
type ToolCallDelta struct {
	Index          int
	ID             string
	Name           string
	ArgumentsDelta string
	// Signature is the vendor signature of the call, when it has one.
	Signature string
}

// StreamAccumulator rebuilds a [ChatResp] from stream events, so a handler
// can forward deltas to a user and still keep the full answer.
type StreamAccumulator struct {
	resp      ChatResp
	text      strings.Builder
	reasoning strings.Builder
	signature string
	calls     map[int]*ToolCall
	args      map[int]*strings.Builder
	images    []Image
}

// Add folds one event into the accumulator.
func (a *StreamAccumulator) Add(ev *StreamEvent) {
	if ev == nil {
		return
	}
	if ev.ID != "" {
		a.resp.ID = ev.ID
	}
	if ev.Model != "" {
		a.resp.Model = ev.Model
	}
	a.text.WriteString(ev.TextDelta)
	a.reasoning.WriteString(ev.ReasoningDelta)
	if ev.ReasoningSignature != "" {
		a.signature = ev.ReasoningSignature
	}
	if d := ev.ToolCall; d != nil {
		if a.calls == nil {
			a.calls = map[int]*ToolCall{}
			a.args = map[int]*strings.Builder{}
		}
		tc, ok := a.calls[d.Index]
		if !ok {
			tc = &ToolCall{}
			a.calls[d.Index] = tc
			a.args[d.Index] = &strings.Builder{}
		}
		if d.ID != "" {
			tc.ID = d.ID
		}
		if d.Name != "" {
			tc.Name = d.Name
		}
		if d.Signature != "" {
			tc.Signature = d.Signature
		}
		a.args[d.Index].WriteString(d.ArgumentsDelta)
	}
	a.images = append(a.images, ev.Images...)
	if ev.FinishReason != "" {
		a.resp.FinishReason = ev.FinishReason
		a.resp.RawFinishReason = ev.RawFinishReason
	}
	if ev.Usage != nil {
		a.resp.Usage = *ev.Usage
	}
}

// Resp returns the response built so far.
func (a *StreamAccumulator) Resp() *ChatResp {
	r := a.resp
	r.Message = Message{Role: RoleAssistant}
	if a.reasoning.Len() > 0 || a.signature != "" {
		r.Message.Parts = append(r.Message.Parts, Part{Type: PartReasoning, Text: a.reasoning.String(), Signature: a.signature})
	}
	if a.text.Len() > 0 {
		r.Message.Parts = append(r.Message.Parts, Text(a.text.String()))
	}
	for _, img := range a.images {
		r.Message.Parts = append(r.Message.Parts, Part{Type: PartImage, Data: img.Data, URL: img.URL, MIMEType: img.MIMEType})
	}
	idx := make([]int, 0, len(a.calls))
	for i := range a.calls {
		idx = append(idx, i)
	}
	sort.Ints(idx)
	for _, i := range idx {
		tc := *a.calls[i]
		tc.Arguments = a.args[i].String()
		r.Message.ToolCalls = append(r.Message.ToolCalls, tc)
	}
	return &r
}

// CollectStream drains a stream into one [ChatResp]. On error it returns the
// partial response together with the error.
func CollectStream(stream iter.Seq2[*StreamEvent, error]) (*ChatResp, error) {
	var acc StreamAccumulator
	for ev, err := range stream {
		if err != nil {
			return acc.Resp(), err
		}
		acc.Add(ev)
	}
	return acc.Resp(), nil
}

// ChatStream implements [Client]. A failure before the first event is
// retried like [Client.Chat]; once events have been yielded, an error ends
// the stream.
func (c *client) ChatStream(ctx context.Context, req ChatReq) iter.Seq2[*StreamEvent, error] {
	return func(yield func(*StreamEvent, error) bool) {
		if err := validateChat(&req); err != nil {
			yield(nil, err)
			return
		}
		info := CallInfo{Op: OpChatStream, Start: time.Now()}
		targets, resolved, err := c.targets(req.Model, req.Provider, CapChat, true)
		info.Model = resolved
		if resolved != req.Model {
			info.Alias = req.Model
		}
		defer func() { c.observe(ctx, info) }()
		if err != nil {
			info.Err = err
			yield(nil, err)
			return
		}
		var errs []error
		for i, t := range targets {
			last := i == len(targets)-1
			if !last && !c.breaker.allow(t.p.Name()) {
				info.Failed = append(info.Failed, t.label()+" (circuit open)")
				continue
			}
			info.Provider, info.Model, info.Alias = t.p.Name(), t.model, ""
			if t.model != req.Model {
				info.Alias = req.Model
			}
			started, streamErr := c.streamTarget(ctx, &info, t, req, yield)
			if streamErr == nil {
				c.breaker.record(t.p.Name(), true)
				return
			}
			errs = append(errs, streamErr)
			// Once events were yielded the consumer has seen this provider's
			// output, so the stream cannot move to another one.
			if started || !failoverable(streamErr, retryAll) {
				c.breaker.record(t.p.Name(), !failoverable(streamErr, retryAll))
				break
			}
			c.breaker.record(t.p.Name(), false)
			if !last {
				info.Failed = append(info.Failed, t.label())
			}
		}
		info.Err = errors.Join(errs...)
		if len(errs) == 1 {
			info.Err = errs[0]
		}
		yield(nil, info.Err)
	}
}

// streamTarget streams from one target with the retry policy. It returns the
// whether events were yielded and the final error (nil when the stream ended
// or the consumer stopped).
func (c *client) streamTarget(ctx context.Context, info *CallInfo, t target, req ChatReq,
	yield func(*StreamEvent, error) bool) (bool, error) {
	r := c.portable(req, req.Model, req.Provider, t.p)
	r.Model = t.model
	started := false
	for attempt := 1; ; attempt++ {
		info.Attempts = attempt
		var streamErr error
		for ev, err := range t.p.(ChatProvider).ChatStream(ctx, r) {
			if err != nil {
				streamErr = err
				break
			}
			started = true
			if ev.Usage != nil {
				info.Usage = *ev.Usage
			}
			if !yield(ev, nil) {
				return started, nil
			}
		}
		if streamErr == nil {
			return started, nil
		}
		if started || attempt >= c.cfg.Retry.MaxAttempts || !shouldRetry(streamErr, retryAll) {
			return started, streamErr
		}
		if serr := sleep(ctx, backoff(c.cfg.Retry, attempt, streamErr)); serr != nil {
			return started, errors.Join(streamErr, serr)
		}
	}
}
