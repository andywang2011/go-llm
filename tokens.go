package llm

import (
	"context"
	"net/http"
)

// CountTokensReq asks how many input tokens a conversation would use,
// without generating anything: for budgeting, truncation and cost checks.
type CountTokensReq struct {
	// Model is the chat model or alias whose tokenizer counts. Required.
	Model    string
	Provider string
	// Messages is the conversation, as in [ChatReq.Messages]. Required.
	Messages []Message
	// Tools are counted too, since their schemas are part of the prompt.
	Tools  []Tool
	Extra  map[string]any
	Header http.Header
}

// CountTokensResp is the token count.
type CountTokensResp struct {
	Model    string
	Provider string
	// InputTokens is the vendor's count for the whole prompt.
	InputTokens int64
}

// CountTokens implements [Client].
func (c *client) CountTokens(ctx context.Context, req CountTokensReq) (*CountTokensResp, error) {
	if req.Model == "" && req.Provider == "" {
		return nil, InvalidRequest("Model is required")
	}
	if len(req.Messages) == 0 {
		return nil, InvalidRequest("Messages is empty")
	}
	return invoke(ctx, c, OpCountTokens, req.Model, req.Provider, CapCountTokens, retryAll,
		func(p Provider, model string) (*CountTokensResp, error) {
			r := req
			r.Model = model
			resp, err := p.(CountTokensProvider).CountTokens(ctx, r)
			if err != nil {
				return nil, err
			}
			if resp.Provider == "" {
				resp.Provider = p.Name()
			}
			return resp, nil
		},
		nil)
}
