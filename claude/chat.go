package claude

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"iter"
	"maps"
	"strings"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/packages/param"
)

// redactedPrefix marks a Part.Signature that carries a redacted_thinking
// block: Claude returns encrypted reasoning it must get back unchanged.
const redactedPrefix = "redacted:"

// Chat implements llm.ChatProvider.
//
// API reference: https://platform.claude.com/docs/en/api/messages
func (p *Provider) Chat(ctx context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	body, err := p.body(req)
	if err != nil {
		return nil, err
	}
	msg, err := p.messages.New(ctx, param.Override[sdk.MessageNewParams](body), p.timed(p.RequestOptions(req.Model, req.Header))...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	return p.chatResp(msg), nil
}

// ChatStream implements llm.ChatProvider.
//
// API reference: https://platform.claude.com/docs/en/api/messages
func (p *Provider) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	return func(yield func(*llm.StreamEvent, error) bool) {
		body, err := p.body(req)
		if err != nil {
			yield(nil, err)
			return
		}
		stream := p.messages.NewStreaming(ctx, param.Override[sdk.MessageNewParams](body), p.RequestOptions(req.Model, req.Header)...)
		defer stream.Close()
		var id, model string
		var usage llm.Usage
		for stream.Next() {
			ev := stream.Current()
			out := p.streamEvent(&ev, &id, &model, &usage)
			for _, e := range out {
				if !yield(e, nil) {
					return
				}
			}
		}
		if err := stream.Err(); err != nil {
			yield(nil, p.wrapErr(req.Model, err))
		}
	}
}

// streamEvent translates one Messages stream event. usage carries the input
// side from message_start so message_delta can report the totals.
func (p *Provider) streamEvent(ev *sdk.MessageStreamEventUnion, id, model *string, usage *llm.Usage) []*llm.StreamEvent {
	switch ev.Type {
	case "message_start":
		*id, *model = ev.Message.ID, ev.Message.Model
		*usage = convertUsage(ev.Message.Usage.InputTokens, ev.Message.Usage.OutputTokens,
			ev.Message.Usage.CacheReadInputTokens, ev.Message.Usage.CacheCreationInputTokens,
			ev.Message.Usage.OutputTokensDetails.ThinkingTokens)
		return []*llm.StreamEvent{{ID: *id, Model: *model}}
	case "content_block_start":
		cb := ev.ContentBlock
		if cb.Type == "tool_use" {
			return []*llm.StreamEvent{{ToolCall: &llm.ToolCallDelta{Index: int(ev.Index), ID: cb.ID, Name: cb.Name}}}
		}
		if cb.Type == "redacted_thinking" {
			return []*llm.StreamEvent{{ReasoningSignature: redactedPrefix + cb.Data}}
		}
	case "content_block_delta":
		d := ev.Delta
		switch d.Type {
		case "text_delta":
			return []*llm.StreamEvent{{TextDelta: d.Text}}
		case "thinking_delta":
			return []*llm.StreamEvent{{ReasoningDelta: d.Thinking}}
		case "signature_delta":
			return []*llm.StreamEvent{{ReasoningSignature: d.Signature}}
		case "input_json_delta":
			return []*llm.StreamEvent{{ToolCall: &llm.ToolCallDelta{Index: int(ev.Index), ArgumentsDelta: d.PartialJSON}}}
		}
	case "message_delta":
		u := convertUsage(usage.InputTokens-usage.CachedInputTokens, ev.Usage.OutputTokens,
			usage.CachedInputTokens, 0, ev.Usage.OutputTokensDetails.ThinkingTokens)
		// message_delta repeats the cumulative input counts when it has them.
		if ev.Usage.InputTokens > 0 || ev.Usage.CacheReadInputTokens > 0 || ev.Usage.CacheCreationInputTokens > 0 {
			u = convertUsage(ev.Usage.InputTokens, ev.Usage.OutputTokens, ev.Usage.CacheReadInputTokens,
				ev.Usage.CacheCreationInputTokens, ev.Usage.OutputTokensDetails.ThinkingTokens)
		}
		raw := string(ev.Delta.StopReason)
		return []*llm.StreamEvent{{FinishReason: finishReason(raw), RawFinishReason: raw, Usage: &u}}
	}
	return nil
}

// body builds the Messages API request as JSON. It is sent through the SDK
// transport as-is, so every documented field can also be set with Extra.
func (p *Provider) body(req llm.ChatReq) (map[string]any, error) {
	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = p.cfg.DefaultMaxTokens
	}
	b := map[string]any{"model": req.Model, "max_tokens": maxTokens}

	system, msgs, err := p.toMessages(req.Messages)
	if err != nil {
		return nil, err
	}
	if req.Extra[citationsKey] == true {
		enableCitations(msgs)
	}
	b["messages"] = msgs

	if rf := req.ResponseFormat; rf != nil {
		switch rf.Type {
		case llm.FormatJSONSchema:
			schema, err := llm.SchemaMap(rf.Schema)
			if err != nil {
				return nil, llm.InvalidRequest("response schema: %v", err)
			}
			if schema == nil {
				return nil, llm.InvalidRequest("json_schema response format needs a Schema")
			}
			b["output_config"] = map[string]any{"format": map[string]any{"type": "json_schema", "schema": schema}}
		case llm.FormatJSONObject:
			instr, err := llm.SchemaInstruction(rf)
			if err != nil {
				return nil, llm.InvalidRequest("response format: %v", err)
			}
			system = append(system, map[string]any{"type": "text", "text": instr})
		case "text", "":
		default:
			return nil, llm.InvalidRequest("unknown response format %q", rf.Type)
		}
	}
	if len(system) > 0 {
		b["system"] = system
	}

	tools, err := toTools(req.Tools)
	if err != nil {
		return nil, err
	}
	if st, ok := req.Extra[serverToolsKey].([]ServerTool); ok {
		for _, t := range st {
			tools = append(tools, t.wire())
		}
	}
	if len(tools) > 0 {
		b["tools"] = tools
	}
	switch tc := req.ToolChoice; tc.Mode {
	case "":
	case llm.ToolModeAuto, llm.ToolModeNone:
		b["tool_choice"] = map[string]any{"type": string(tc.Mode)}
	case llm.ToolModeRequired:
		b["tool_choice"] = map[string]any{"type": "any"}
	case llm.ToolModeTool:
		b["tool_choice"] = map[string]any{"type": "tool", "name": tc.Name}
	default:
		return nil, llm.InvalidRequest("unknown tool choice mode %q", tc.Mode)
	}

	if req.Temperature != nil {
		b["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		b["top_p"] = *req.TopP
	}
	if len(req.Stop) > 0 {
		b["stop_sequences"] = req.Stop
	}
	if req.User != "" {
		b["metadata"] = map[string]any{"user_id": req.User}
	}
	if r := req.Reasoning; r != nil {
		thinking, effort := reasoningParams(*r)
		if thinking != nil {
			b["thinking"] = thinking
		}
		if effort != "" {
			oc, _ := b["output_config"].(map[string]any)
			if oc == nil {
				oc = map[string]any{}
			}
			oc["effort"] = effort
			b["output_config"] = oc
		}
	}
	maps.Copy(b, req.Extra)
	delete(b, serverToolsKey)
	delete(b, citationsKey)
	return b, nil
}

// reasoningParams maps llm.Reasoning. An explicit token budget uses the
// classic "enabled" thinking; an effort alone uses adaptive thinking, where
// the model decides how long to think, with output_config.effort as the
// steer. Effort "none" turns thinking off.
func reasoningParams(r llm.Reasoning) (thinking map[string]any, effort string) {
	display := map[string]any{}
	if r.Exclude {
		display["display"] = "omitted"
	}
	switch {
	case r.Effort == llm.EffortNone:
		return map[string]any{"type": "disabled"}, ""
	case r.BudgetTokens > 0:
		t := map[string]any{"type": "enabled", "budget_tokens": max(r.BudgetTokens, 1024)}
		maps.Copy(t, display)
		return t, ""
	}
	switch r.Effort {
	case "":
		return nil, ""
	case llm.EffortMinimal, llm.EffortLow:
		effort = "low"
	case llm.EffortMedium:
		effort = "medium"
	case llm.EffortHigh:
		effort = "high"
	case llm.EffortXHigh:
		effort = "xhigh"
	case llm.EffortMax:
		effort = "max"
	default:
		effort = string(r.Effort)
	}
	t := map[string]any{"type": "adaptive"}
	maps.Copy(t, display)
	return t, effort
}

func toTools(in []llm.Tool) ([]any, error) {
	var out []any
	for _, t := range in {
		schema, err := llm.SchemaMap(t.Parameters)
		if err != nil {
			return nil, llm.InvalidRequest("tool %q: %v", t.Name, err)
		}
		if schema == nil {
			schema = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		def := map[string]any{"name": t.Name, "input_schema": schema}
		if t.Description != "" {
			def["description"] = t.Description
		}
		if t.Strict {
			def["strict"] = true
		}
		out = append(out, def)
	}
	return out, nil
}

// toMessages returns the system texts and the conversation. Consecutive tool
// results are merged into one user message, as the API requires.
func (p *Provider) toMessages(in []llm.Message) (system []any, out []any, err error) {
	var results []any // pending tool_result blocks
	flush := func() {
		if len(results) > 0 {
			out = append(out, map[string]any{"role": "user", "content": results})
			results = nil
		}
	}
	for i, m := range in {
		if m.Role != llm.RoleTool {
			flush()
		}
		switch m.Role {
		case llm.RoleSystem:
			if t := m.Text(); t != "" {
				blk := map[string]any{"type": "text", "text": t}
				applyCache(blk, m.Extra)
				system = append(system, blk)
			}
		case llm.RoleUser:
			blocks, err := userBlocks(m.Parts)
			if err != nil {
				return nil, nil, llm.InvalidRequest("Messages[%d]: %v", i, err)
			}
			applyCacheLast(blocks, m.Extra)
			out = append(out, map[string]any{"role": "user", "content": blocks})
		case llm.RoleAssistant:
			blocks := assistantBlocks(m)
			if len(blocks) == 0 {
				continue
			}
			applyCacheLast(blocks, m.Extra)
			out = append(out, map[string]any{"role": "assistant", "content": blocks})
		case llm.RoleTool:
			res := map[string]any{"type": "tool_result", "tool_use_id": m.ToolCallID, "content": m.Text()}
			applyCache(res, m.Extra)
			results = append(results, res)
		default:
			return nil, nil, llm.InvalidRequest("Messages[%d]: unknown role %q", i, m.Role)
		}
	}
	flush()
	return system, out, nil
}

func userBlocks(parts []llm.Part) ([]any, error) {
	var blocks []any
	for _, part := range parts {
		switch part.Type {
		case llm.PartText:
			blocks = append(blocks, map[string]any{"type": "text", "text": part.Text})
		case llm.PartImage:
			var src map[string]any
			switch {
			case len(part.Data) > 0:
				mime := part.MIMEType
				if mime == "" {
					mime = "image/png"
				}
				src = map[string]any{"type": "base64", "media_type": mime, "data": base64.StdEncoding.EncodeToString(part.Data)}
			case part.FileID != "":
				src = map[string]any{"type": "file", "file_id": part.FileID}
			case part.URL != "":
				src = map[string]any{"type": "url", "url": part.URL}
			default:
				return nil, fmt.Errorf("image part needs Data, URL or FileID")
			}
			blocks = append(blocks, map[string]any{"type": "image", "source": src})
		case llm.PartFile:
			var src map[string]any
			switch {
			case part.FileID != "":
				src = map[string]any{"type": "file", "file_id": part.FileID}
			case len(part.Data) > 0 && strings.HasPrefix(part.MIMEType, "text/"):
				src = map[string]any{"type": "text", "media_type": "text/plain", "data": string(part.Data)}
			case len(part.Data) > 0:
				src = map[string]any{"type": "base64", "media_type": "application/pdf", "data": base64.StdEncoding.EncodeToString(part.Data)}
			case part.URL != "":
				src = map[string]any{"type": "url", "url": part.URL}
			default:
				return nil, fmt.Errorf("file part needs Data, URL or FileID")
			}
			block := map[string]any{"type": "document", "source": src}
			if part.Filename != "" {
				block["title"] = part.Filename
			}
			blocks = append(blocks, block)
		case llm.PartReasoning:
		default:
			return nil, fmt.Errorf("%s parts are not supported by Claude", part.Type)
		}
	}
	return blocks, nil
}

func assistantBlocks(m llm.Message) []any {
	if raw, ok := m.Extra[contentKey].([]json.RawMessage); ok && len(raw) > 0 {
		// The reply used server tools: send its blocks back exactly as received.
		blocks := make([]any, len(raw))
		for i, r := range raw {
			blocks[i] = r
		}
		return blocks
	}
	var blocks []any
	for _, part := range m.Parts {
		switch part.Type {
		case llm.PartReasoning:
			switch {
			case strings.HasPrefix(part.Signature, redactedPrefix):
				blocks = append(blocks, map[string]any{"type": "redacted_thinking", "data": strings.TrimPrefix(part.Signature, redactedPrefix)})
			case part.Signature != "": // unsigned thinking cannot be sent back
				blocks = append(blocks, map[string]any{"type": "thinking", "thinking": part.Text, "signature": part.Signature})
			}
		case llm.PartText:
			if part.Text != "" {
				blocks = append(blocks, map[string]any{"type": "text", "text": part.Text})
			}
		}
	}
	for _, tc := range m.ToolCalls {
		var input any = map[string]any{}
		if args := strings.TrimSpace(tc.Arguments); args != "" && json.Valid([]byte(args)) {
			input = json.RawMessage(args)
		}
		blocks = append(blocks, map[string]any{"type": "tool_use", "id": tc.ID, "name": tc.Name, "input": input})
	}
	return blocks
}

func (p *Provider) chatResp(m *sdk.Message) *llm.ChatResp {
	resp := &llm.ChatResp{
		ID:              m.ID,
		Model:           m.Model,
		Provider:        p.cfg.Name,
		Message:         llm.Message{Role: llm.RoleAssistant},
		RawFinishReason: string(m.StopReason),
		FinishReason:    finishReason(string(m.StopReason)),
		Usage: convertUsage(m.Usage.InputTokens, m.Usage.OutputTokens, m.Usage.CacheReadInputTokens,
			m.Usage.CacheCreationInputTokens, m.Usage.OutputTokensDetails.ThinkingTokens),
	}
	if raw := m.RawJSON(); raw != "" {
		resp.Raw = json.RawMessage(raw)
	}
	var raws []json.RawMessage
	serverBlocks := false
	for _, cb := range m.Content {
		raws = append(raws, json.RawMessage(cb.RawJSON()))
		switch cb.Type {
		case "thinking", "redacted_thinking", "text", "tool_use":
		default:
			serverBlocks = true
		}
		switch cb.Type {
		case "thinking":
			resp.Message.Parts = append(resp.Message.Parts, llm.Part{Type: llm.PartReasoning, Text: cb.Thinking, Signature: cb.Signature})
		case "redacted_thinking":
			resp.Message.Parts = append(resp.Message.Parts, llm.Part{Type: llm.PartReasoning, Signature: redactedPrefix + cb.Data})
		case "text":
			resp.Message.Parts = append(resp.Message.Parts, llm.Text(cb.Text))
		case "tool_use":
			resp.Message.ToolCalls = append(resp.Message.ToolCalls, llm.ToolCall{ID: cb.ID, Name: cb.Name, Arguments: string(cb.Input)})
		}
	}
	if serverBlocks {
		resp.Message.Extra = map[string]any{contentKey: raws}
	}
	return resp
}

// convertUsage folds the cache counters into the input total, which is what
// the other providers report; CachedInputTokens is the cache-read part.
func convertUsage(input, output, cacheRead, cacheWrite, thinking int64) llm.Usage {
	in := input + cacheRead + cacheWrite
	return llm.Usage{InputTokens: in, OutputTokens: output, CachedInputTokens: cacheRead,
		ReasoningTokens: thinking, TotalTokens: in + output}
}

func finishReason(s string) llm.FinishReason {
	switch s {
	case "end_turn", "stop_sequence":
		return llm.FinishStop
	case "pause_turn": // a long server-tool turn paused: send the reply back to continue
		return llm.FinishOther
	case "max_tokens", "model_context_window_exceeded":
		return llm.FinishLength
	case "tool_use":
		return llm.FinishToolCalls
	case "refusal":
		return llm.FinishContentFilter
	case "":
		return ""
	}
	return llm.FinishOther
}
