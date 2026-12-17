package deepseek

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"iter"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
)

// FIMReq is a fill-in-the-middle completion request: the model writes the
// text between Prompt and Suffix. It is a beta feature on BetaBaseURL.
type FIMReq struct {
	// Model is required.
	Model string
	// Prompt is the text before the gap. Required.
	Prompt string
	// Suffix is the text after the gap.
	Suffix string
	// MaxTokens caps the output; 0 leaves the default.
	MaxTokens int
	// Temperature and TopP are left to the default when nil; use [llm.Ptr].
	Temperature *float64
	TopP        *float64
	Stop        []string
	// Echo returns the prompt too; it cannot be combined with Suffix or Logprobs.
	Echo bool
	// Logprobs returns that many alternatives per token (0 to 20); 0 is off.
	Logprobs int
	// Extra is merged into the request body.
	Extra  map[string]any
	Header http.Header
}

// FIMResp is the reply of a fill-in-the-middle completion.
type FIMResp struct {
	ID    string
	Model string
	// Text is the generated middle part.
	Text         string
	FinishReason string
	Usage        llm.Usage
	// Raw is the vendor body (logprobs, system_fingerprint).
	Raw json.RawMessage
}

// FIMChunk is one streamed piece of a fill-in-the-middle completion.
type FIMChunk struct {
	TextDelta    string
	FinishReason string
	// Usage is set on the last chunk.
	Usage *llm.Usage
}

func (r FIMReq) body(stream bool) (map[string]any, error) {
	if r.Model == "" {
		return nil, llm.InvalidRequest("deepseek: FIMReq.Model is required")
	}
	if r.Prompt == "" {
		return nil, llm.InvalidRequest("deepseek: FIMReq.Prompt is required")
	}
	if r.Echo && (r.Suffix != "" || r.Logprobs > 0) {
		return nil, llm.InvalidRequest("deepseek: FIMReq.Echo cannot be combined with Suffix or Logprobs")
	}
	if r.Logprobs < 0 || r.Logprobs > 20 {
		return nil, llm.InvalidRequest("deepseek: FIMReq.Logprobs must be 0 to 20")
	}
	b := map[string]any{"model": r.Model, "prompt": r.Prompt}
	if r.Suffix != "" {
		b["suffix"] = r.Suffix
	}
	if r.MaxTokens > 0 {
		b["max_tokens"] = r.MaxTokens
	}
	if r.Temperature != nil {
		b["temperature"] = *r.Temperature
	}
	if r.TopP != nil {
		b["top_p"] = *r.TopP
	}
	if len(r.Stop) > 0 {
		b["stop"] = r.Stop
	}
	if r.Echo {
		b["echo"] = true
	}
	if r.Logprobs > 0 {
		b["logprobs"] = r.Logprobs
	}
	if stream {
		b["stream"] = true
		b["stream_options"] = map[string]any{"include_usage": true}
	}
	for k, v := range r.Extra {
		b[k] = v
	}
	return b, nil
}

type fimWire struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Choices []struct {
		Text         string `json:"text"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens          int64 `json:"prompt_tokens"`
		CompletionTokens      int64 `json:"completion_tokens"`
		TotalTokens           int64 `json:"total_tokens"`
		PromptCacheHitTokens  int64 `json:"prompt_cache_hit_tokens"`
		CompletionTokenDetail struct {
			ReasoningTokens int64 `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	} `json:"usage"`
}

func (w fimWire) usage() *llm.Usage {
	if w.Usage == nil {
		return nil
	}
	return &llm.Usage{
		InputTokens:       w.Usage.PromptTokens,
		OutputTokens:      w.Usage.CompletionTokens,
		TotalTokens:       w.Usage.TotalTokens,
		CachedInputTokens: w.Usage.PromptCacheHitTokens,
		ReasoningTokens:   w.Usage.CompletionTokenDetail.ReasoningTokens,
	}
}

// Complete runs a fill-in-the-middle completion. Retries are not applied:
// wrap the call yourself if you need them.
func (p *Provider) Complete(ctx context.Context, req FIMReq) (*FIMResp, error) {
	body, err := req.body(false)
	if err != nil {
		return nil, err
	}
	var raw json.RawMessage
	if err := p.doJSON(ctx, http.MethodPost, p.cfg.BetaBaseURL, "/completions", req.Model, req.Header, body, &raw); err != nil {
		return nil, err
	}
	var w fimWire
	if err := json.Unmarshal(raw, &w); err != nil {
		return nil, err
	}
	out := &FIMResp{ID: w.ID, Model: w.Model, Raw: raw}
	if len(w.Choices) > 0 {
		out.Text, out.FinishReason = w.Choices[0].Text, w.Choices[0].FinishReason
	}
	if u := w.usage(); u != nil {
		out.Usage = *u
	}
	return out, nil
}

// CompleteStream is [Provider.Complete] as a stream of text pieces.
func (p *Provider) CompleteStream(ctx context.Context, req FIMReq) iter.Seq2[*FIMChunk, error] {
	return func(yield func(*FIMChunk, error) bool) {
		body, err := req.body(true)
		if err != nil {
			yield(nil, err)
			return
		}
		resp, err := p.do(ctx, http.MethodPost, p.cfg.BetaBaseURL, "/completions", req.Model, req.Header, body)
		if err != nil {
			yield(nil, err)
			return
		}
		defer resp.Body.Close()
		sc := bufio.NewScanner(resp.Body)
		sc.Buffer(make([]byte, 0, 64<<10), 4<<20)
		for sc.Scan() {
			line := bytes.TrimSpace(sc.Bytes())
			data, ok := bytes.CutPrefix(line, []byte("data:"))
			if !ok {
				continue
			}
			data = bytes.TrimSpace(data)
			if string(data) == "[DONE]" {
				return
			}
			var w fimWire
			if err := json.Unmarshal(data, &w); err != nil {
				yield(nil, err)
				return
			}
			ch := &FIMChunk{Usage: w.usage()}
			if len(w.Choices) > 0 {
				ch.TextDelta, ch.FinishReason = w.Choices[0].Text, w.Choices[0].FinishReason
			}
			if !yield(ch, nil) {
				return
			}
		}
		if err := sc.Err(); err != nil && !strings.Contains(err.Error(), "context canceled") {
			yield(nil, err)
		}
	}
}
