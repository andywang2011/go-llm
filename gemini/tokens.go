package gemini

import (
	"context"
	"encoding/json"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

var _ llm.CountTokensProvider = (*Provider)(nil)

// CountTokens implements llm.CountTokensProvider with the models.countTokens
// endpoint. Messages, images and PDFs are counted exactly. The Gemini
// Developer API does not take a system instruction or tools here, so the
// system prompt and the tool declarations are counted as plain text in front
// of the messages: the result is close to, not exactly, what generation uses.
//
// API reference: https://ai.google.dev/api/tokens
func (p *Provider) CountTokens(ctx context.Context, req llm.CountTokensReq) (*llm.CountTokensResp, error) {
	contents, system, err := p.toContents(req.Messages)
	if err != nil {
		return nil, err
	}
	var lead []*genai.Content
	if system != "" {
		lead = append(lead, &genai.Content{Role: "user", Parts: []*genai.Part{{Text: system}}})
	}
	tools, err := toTools(req.Tools)
	if err != nil {
		return nil, err
	}
	if len(tools) > 0 {
		b, err := json.Marshal(tools)
		if err != nil {
			return nil, llm.InvalidRequest("tools: %v", err)
		}
		lead = append(lead, &genai.Content{Role: "user", Parts: []*genai.Part{{Text: string(b)}}})
	}
	cfg := &genai.CountTokensConfig{HTTPOptions: p.httpOptions(req.Model, req.Header, true, req.Extra)}
	r, err := p.client.Models.CountTokens(ctx, req.Model, append(lead, contents...), cfg)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	return &llm.CountTokensResp{Model: req.Model, Provider: p.cfg.Name, InputTokens: int64(r.TotalTokens)}, nil
}
