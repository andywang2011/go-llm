package doubao

import (
	"context"
	"iter"

	llm "github.com/andywang2011/go-llm"
)

// Chat implements llm.ChatProvider. Ark-specific request fields that
// llm.ChatReq does not model go through ChatReq.Extra, for example
// {"service_tier": "flex"}, {"prompt_cache_key": "..."},
// {"parallel_tool_calls": false}, {"logprobs": true} or
// {"web_search_options": {}}; cache hits are reported in
// llm.Usage.CachedInputTokens. The model is a model name such as
// doubao-seed-2-1-lite-260915 or an inference endpoint id (ep-...).
//
// API reference: https://www.volcengine.com/docs/82379/1298454,
// https://doubao.apifox.cn/265892759e0 (text),
// https://doubao.apifox.cn/265897481e0 (vision)
func (p *Provider) Chat(ctx context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	return p.inner.Chat(ctx, req)
}

// ChatStream implements llm.ChatProvider.
func (p *Provider) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	return p.inner.ChatStream(ctx, req)
}
