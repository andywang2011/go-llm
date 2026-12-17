package deepseek

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"net/http"
)

// The Messages (Anthropic style) and Responses (OpenAI style) endpoints are
// wire protocols of their own, with content blocks, items and event streams
// that llm.ChatReq does not map. They are exposed as raw calls: you send the
// request body (a map, a struct or json.RawMessage) and get the JSON back, so
// every documented field works and the library only adds the base URL, the
// credentials and error mapping. For ordinary chat use llm.Client.Chat.
//
// Responses are not retried.

// messagesRoot is the Anthropic-compatible API root.
func (p *Provider) messagesRoot() string { return p.cfg.BaseURL + "/anthropic" }

// Messages calls POST /anthropic/v1/messages. Files referenced as image or
// document sources need the header "anthropic-beta: files-api-2025-04-14".
// The model is read from the body only for header routing; pass it as
// body["model"].
func (p *Provider) Messages(ctx context.Context, body any, header http.Header) (json.RawMessage, error) {
	return p.rawJSON(ctx, p.messagesRoot(), "/v1/messages", body, header)
}

// MessagesStream is Messages with stream enabled. Events carry the names of
// the Anthropic stream (message_start, content_block_delta, ..., message_stop).
func (p *Provider) MessagesStream(ctx context.Context, body any, header http.Header) iter.Seq2[*SSEEvent, error] {
	return p.rawStream(ctx, p.messagesRoot(), "/v1/messages", body, header)
}

// Responses calls POST /responses.
func (p *Provider) Responses(ctx context.Context, body any, header http.Header) (json.RawMessage, error) {
	return p.rawJSON(ctx, p.cfg.BaseURL, "/responses", body, header)
}

// ResponsesStream is Responses with stream enabled. Events are the semantic
// events (response.created, response.output_text.delta, ...,
// response.completed).
func (p *Provider) ResponsesStream(ctx context.Context, body any, header http.Header) iter.Seq2[*SSEEvent, error] {
	return p.rawStream(ctx, p.cfg.BaseURL, "/responses", body, header)
}

func (p *Provider) rawJSON(ctx context.Context, root, path string, body any, header http.Header) (json.RawMessage, error) {
	m, model, err := rawBody(body, false)
	if err != nil {
		return nil, err
	}
	var out json.RawMessage
	if err := p.doJSON(ctx, http.MethodPost, root, path, model, header, m, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func (p *Provider) rawStream(ctx context.Context, root, path string, body any, header http.Header) iter.Seq2[*SSEEvent, error] {
	return func(yield func(*SSEEvent, error) bool) {
		m, model, err := rawBody(body, true)
		if err != nil {
			yield(nil, err)
			return
		}
		resp, err := p.do(ctx, http.MethodPost, root, path, model, header, m)
		if err != nil {
			yield(nil, err)
			return
		}
		for ev, err := range readSSE(resp.Body) {
			if !yield(ev, err) {
				return
			}
		}
	}
}

// rawBody decodes body into a map so stream can be set, and returns the model.
func rawBody(body any, stream bool) (map[string]any, string, error) {
	b, err := json.Marshal(body)
	if err != nil {
		return nil, "", fmt.Errorf("deepseek: encode request: %w", err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil || m == nil {
		return nil, "", fmt.Errorf("deepseek: request body must be a JSON object")
	}
	if stream {
		m["stream"] = true
	}
	model, _ := m["model"].(string)
	return m, model, nil
}
