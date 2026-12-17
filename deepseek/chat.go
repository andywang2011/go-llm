package deepseek

import (
	"context"
	"encoding/json"
	"iter"

	llm "github.com/andywang2011/go-llm"
)

// Chat implements llm.ChatProvider.
func (p *Provider) Chat(ctx context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	resp, err := p.inner.Chat(ctx, req)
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
	return resp, nil
}

// ChatStream implements llm.ChatProvider.
func (p *Provider) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	return p.inner.ChatStream(ctx, req)
}
