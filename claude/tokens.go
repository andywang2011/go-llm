package claude

import (
	"context"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/packages/param"
)

// CountTokens implements llm.CountTokensProvider with the token counting
// endpoint: messages (images and PDFs included), the system prompt and the
// tool schemas are counted exactly as a Chat call would send them.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/token-counting
func (p *Provider) CountTokens(ctx context.Context, req llm.CountTokensReq) (*llm.CountTokensResp, error) {
	system, msgs, err := p.toMessages(req.Messages)
	if err != nil {
		return nil, err
	}
	body := map[string]any{"model": req.Model, "messages": msgs}
	if len(system) > 0 {
		blocks := make([]any, len(system))
		for i, s := range system {
			blocks[i] = map[string]any{"type": "text", "text": s}
		}
		body["system"] = blocks
	}
	tools, err := toTools(req.Tools)
	if err != nil {
		return nil, err
	}
	if len(tools) > 0 {
		body["tools"] = tools
	}
	for k, v := range req.Extra {
		body[k] = v
	}
	r, err := p.messages.CountTokens(ctx, param.Override[sdk.MessageCountTokensParams](body), p.timed(p.RequestOptions(req.Model, req.Header))...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	return &llm.CountTokensResp{Model: req.Model, Provider: p.cfg.Name, InputTokens: r.InputTokens}, nil
}
