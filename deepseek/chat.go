package deepseek

import (
	"context"
	"encoding/json"
	"iter"
	"maps"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openaicompat"
)

// Chat implements llm.ChatProvider.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/
func (p *Provider) Chat(ctx context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	target, req, err := p.route(req)
	if err != nil {
		return nil, err
	}
	resp, err := target.Chat(ctx, req)
	if err != nil {
		return nil, err
	}
	if resp.Usage.CachedInputTokens == 0 && len(resp.Raw) > 0 {
		var raw struct {
			Usage struct {
				PromptCacheHitTokens int64 `json:"prompt_cache_hit_tokens"`
			} `json:"usage"`
		}
		if json.Unmarshal(resp.Raw, &raw) == nil {
			resp.Usage.CachedInputTokens = raw.Usage.PromptCacheHitTokens
		}
	}
	// Web tool steps must be echoed back verbatim on the next turn: keep them on
	// the message so appending resp.Message to the history does it.
	if d, err := Details(resp); err == nil && len(d.ServerToolCalls) > 0 {
		if resp.Message.Extra == nil {
			resp.Message.Extra = map[string]any{}
		}
		resp.Message.Extra["server_tool_calls"] = d.ServerToolCalls
	}
	return resp, nil
}

// ChatStream implements llm.ChatProvider.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/
func (p *Provider) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	target, req, err := p.route(req)
	if err != nil {
		return func(yield func(*llm.StreamEvent, error) bool) { yield(nil, err) }
	}
	return target.ChatStream(ctx, req)
}

// route picks the endpoint root and adapts the request. Beta features (chat
// prefix completion, strict tools) live under BetaBaseURL. DeepSeek names the
// end-user id "user_id", so ChatReq.User is sent under that name.
func (p *Provider) route(req llm.ChatReq) (*openaicompat.Provider, llm.ChatReq, error) {
	target := p.inner
	if usesBeta(req) {
		target = p.beta
	}
	extra := maps.Clone(req.Extra)
	if extra == nil {
		extra = map[string]any{}
	}
	req.Extra = extra
	if req.User != "" {
		if _, set := extra["user_id"]; !set {
			extra["user_id"] = req.User
		}
		req.User = ""
	}
	if extra["logprobs"] != nil && (extra["safety_check"] != nil || extra["title"] != nil || extra[webToolsKey] != nil) {
		return nil, req, llm.InvalidRequest("deepseek: Logprobs cannot be combined with SafetyHigh, Title, WebSearch or ReadURL")
	}
	if web, ok := extra[webToolsKey].([]string); ok {
		delete(extra, webToolsKey)
		if extra["safety_check"] != nil || extra["title"] != nil {
			return nil, req, llm.InvalidRequest("deepseek: web search and link reading cannot be combined with SafetyHigh or Title")
		}
		if err := mergeTools(&req, web); err != nil {
			return nil, req, err
		}
	}
	return target, req, nil
}

func usesBeta(req llm.ChatReq) bool {
	for _, t := range req.Tools {
		if t.Strict {
			return true
		}
	}
	if n := len(req.Messages); n > 0 {
		if v, _ := req.Messages[n-1].Extra["prefix"].(bool); v {
			return true
		}
	}
	return false
}
