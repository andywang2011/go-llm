package qwen

import (
	"context"
	"encoding/json"
	"net/http"
	"net/url"

	llm "github.com/andywang2011/go-llm"
)

// getJSON GETs url and decodes the reply into out.
func (p *Provider) getJSON(ctx context.Context, url, model string, out any) error {
	raw, err := p.call(ctx, http.MethodGet, url, model, nil, nil)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return &llm.Error{Provider: p.Name(), Model: model, Message: "malformed response: " + err.Error()}
	}
	return nil
}

// compat sends one request to the OpenAI-compatible root and returns the raw
// JSON reply.
func (p *Provider) compat(ctx context.Context, method, path, model string, header http.Header, body any) (json.RawMessage, error) {
	raw, err := p.call(ctx, method, p.cfg.BaseURL+path, model, header, body)
	return json.RawMessage(raw), err
}

// Responses creates a response with the OpenAI-compatible Responses API
// (POST /responses): previous_response_id chains turns on the server, and the
// web_search, code_interpreter and web_extractor tools run server-side. body is
// the documented request; the raw reply is returned because its output items
// vary by tool. Streaming is not supported here.
//
// API reference: https://platform.qianwenai.com/docs/openapi-openai-responses.json
func (p *Provider) Responses(ctx context.Context, body map[string]any) (json.RawMessage, error) {
	model, _ := body["model"].(string)
	if model == "" {
		return nil, llm.InvalidRequest("qwen: the Responses request needs a model")
	}
	return p.compat(ctx, http.MethodPost, "/responses", model, nil, body)
}

// GetResponse retrieves a stored response.
//
// API reference: https://platform.qianwenai.com/docs/openapi-openai-responses.json
func (p *Provider) GetResponse(ctx context.Context, id string) (json.RawMessage, error) {
	return p.compat(ctx, http.MethodGet, "/responses/"+url.PathEscape(id), "", nil, nil)
}

// CreateConversation starts a server-side conversation (POST /conversations);
// items seed it with up to 20 messages.
//
// API reference: https://platform.qianwenai.com/docs/openapi-conversations.json
func (p *Provider) CreateConversation(ctx context.Context, items []map[string]any, metadata map[string]string) (json.RawMessage, error) {
	body := map[string]any{}
	if len(items) > 0 {
		body["items"] = items
	}
	if len(metadata) > 0 {
		body["metadata"] = metadata
	}
	return p.compat(ctx, http.MethodPost, "/conversations", "", nil, body)
}

// GetConversation retrieves a conversation.
//
// API reference: https://platform.qianwenai.com/docs/openapi-conversations.json
func (p *Provider) GetConversation(ctx context.Context, id string) (json.RawMessage, error) {
	return p.compat(ctx, http.MethodGet, "/conversations/"+url.PathEscape(id), "", nil, nil)
}

// DeleteConversation deletes a conversation.
//
// API reference: https://platform.qianwenai.com/docs/openapi-conversations.json
func (p *Provider) DeleteConversation(ctx context.Context, id string) error {
	_, err := p.compat(ctx, http.MethodDelete, "/conversations/"+url.PathEscape(id), "", nil, nil)
	return err
}

// AddConversationItems appends up to 20 items to a conversation.
//
// API reference: https://platform.qianwenai.com/docs/openapi-conversations.json
func (p *Provider) AddConversationItems(ctx context.Context, id string, items []map[string]any) (json.RawMessage, error) {
	return p.compat(ctx, http.MethodPost, "/conversations/"+url.PathEscape(id)+"/items", "", nil, map[string]any{"items": items})
}

// ListConversationItems lists a conversation's items, newest first.
//
// API reference: https://platform.qianwenai.com/docs/openapi-conversations.json
func (p *Provider) ListConversationItems(ctx context.Context, id string) (json.RawMessage, error) {
	return p.compat(ctx, http.MethodGet, "/conversations/"+url.PathEscape(id)+"/items", "", nil, nil)
}

// compatJSON sends one request to the OpenAI-compatible root and decodes the
// reply into out.
func (p *Provider) compatJSON(ctx context.Context, method, path, model string, header http.Header, body, out any) error {
	raw, err := p.call(ctx, method, p.cfg.BaseURL+path, model, header, body)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return &llm.Error{Provider: p.Name(), Model: model, Message: "malformed response: " + err.Error()}
	}
	return nil
}
