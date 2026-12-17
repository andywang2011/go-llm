package deepseek

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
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
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/create-message/
func (p *Provider) Messages(ctx context.Context, body any, header http.Header) (json.RawMessage, error) {
	return p.rawJSON(ctx, p.messagesRoot(), "/v1/messages", body, header)
}

// MessagesStream is Messages with stream enabled. Events carry the names of
// the Anthropic stream (message_start, content_block_delta, ..., message_stop).
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/create-message/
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
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/create-response/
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
			if err == nil {
				err = p.streamError(model, ev)
			}
			if !yield(ev, err) || err != nil {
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

// streamError turns an "error" event, or a nameless frame with a top-level
// "error" object (a start timeout), into *llm.Error.
func (p *Provider) streamError(model string, ev *SSEEvent) error {
	if ev.Event != "error" && ev.Event != "" {
		return nil
	}
	var e struct {
		Error *struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Code    any    `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal(ev.Data, &e) != nil || e.Error == nil {
		return nil
	}
	code := ""
	if e.Error.Code != nil {
		code = fmt.Sprint(e.Error.Code)
	}
	return &llm.Error{Provider: p.Name(), Model: model, Code: code, Type: e.Error.Type, Message: e.Error.Message}
}

// OutputText returns the answer text of a Responses reply: the output_text
// parts of its message items.
func OutputText(raw json.RawMessage) string {
	var r struct {
		Output []struct {
			Type    string `json:"type"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"output"`
	}
	if json.Unmarshal(raw, &r) != nil {
		return ""
	}
	var b strings.Builder
	for _, it := range r.Output {
		if it.Type != "message" {
			continue
		}
		for _, c := range it.Content {
			if c.Type == "output_text" {
				b.WriteString(c.Text)
			}
		}
	}
	return b.String()
}

// MessageText returns the text blocks of a Messages reply.
func MessageText(raw json.RawMessage) string {
	var r struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	if json.Unmarshal(raw, &r) != nil {
		return ""
	}
	var b strings.Builder
	for _, c := range r.Content {
		if c.Type == "text" {
			b.WriteString(c.Text)
		}
	}
	return b.String()
}
