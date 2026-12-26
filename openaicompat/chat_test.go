package openaicompat_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openaicompat"
)

func TestChatRequestTranslation(t *testing.T) {
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/chat/completions": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, completion("hi"))
		},
	})
	t.Setenv("OPENAI_BASE_URL", "http://127.0.0.1:1") // must be ignored
	t.Setenv("OPENAI_ORG_ID", "org-from-env")
	p := newProvider(t, s, func(c *openaicompat.Config) {
		c.HeaderFunc = llm.HigressHeaders("")
		c.Headers = http.Header{"X-Static": {"1"}}
	})
	c := newClient(t, p)
	temp := 0.2
	_, err := c.Chat(context.Background(), llm.ChatReq{
		Model: "gpt-test",
		Messages: []llm.Message{
			llm.System("be brief"),
			llm.UserParts(llm.Text("summarise"), llm.PDF([]byte("%PDF-1"), "a.pdf"), llm.ImageURL("https://x/y.png")),
			{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c1", Name: "lookup", Arguments: `{"q":1}`}}},
			llm.ToolResult(llm.ToolCall{ID: "c1", Name: "lookup"}, `{"ok":true}`),
		},
		Tools:          []llm.Tool{{Name: "lookup", Description: "find", Parameters: map[string]any{"type": "object"}}},
		ToolChoice:     llm.ToolChoiceTool("lookup"),
		ResponseFormat: llm.JSONSchema("out", map[string]any{"type": "object"}),
		MaxTokens:      100,
		Temperature:    &temp,
		Stop:           []string{"END"},
		Reasoning:      &llm.Reasoning{Effort: "low"},
		Extra:          map[string]any{"service_tier": "flex"},
		Header:         http.Header{"X-Call": {"2"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	r := s.last(t)
	if r.Header.Get("Authorization") != "Bearer sk-test" || r.Header.Get("X-Higress-Llm-Model") != "gpt-test" ||
		r.Header.Get("X-Static") != "1" || r.Header.Get("X-Call") != "2" || r.Header.Get("OpenAI-Organization") != "" {
		t.Fatalf("headers %v", r.Header)
	}
	body := r.json(t)
	for k, want := range map[string]any{
		"model": "gpt-test", "max_completion_tokens": float64(100), "temperature": 0.2,
		"reasoning_effort": "low", "service_tier": "flex",
	} {
		if body[k] != want {
			t.Errorf("%s = %v, want %v", k, body[k], want)
		}
	}
	msgs := body["messages"].([]any)
	if len(msgs) != 4 {
		t.Fatalf("messages %v", msgs)
	}
	user := msgs[1].(map[string]any)["content"].([]any)
	file := user[1].(map[string]any)["file"].(map[string]any)
	if !strings.HasPrefix(file["file_data"].(string), "data:application/pdf;base64,") || file["filename"] != "a.pdf" {
		t.Fatalf("file part %v", file)
	}
	if msgs[3].(map[string]any)["tool_call_id"] != "c1" {
		t.Fatalf("tool message %v", msgs[3])
	}
	if tc := body["tool_choice"].(map[string]any); tc["function"].(map[string]any)["name"] != "lookup" {
		t.Fatalf("tool_choice %v", tc)
	}
	rf := body["response_format"].(map[string]any)
	if rf["type"] != "json_schema" || rf["json_schema"].(map[string]any)["strict"] != true {
		t.Fatalf("response_format %v", rf)
	}
}

func TestChatResponseCompatibleDialect(t *testing.T) {
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/chat/completions": func(w http.ResponseWriter, _ *http.Request) {
			c := completion("answer")
			msg := c["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
			msg["reasoning_content"] = "thinking..."
			msg["tool_calls"] = []any{map[string]any{"id": "t1", "type": "function",
				"function": map[string]any{"name": "f", "arguments": `{"a":1}`}}}
			c["choices"].([]any)[0].(map[string]any)["finish_reason"] = "tool_calls"
			writeJSON(w, 200, c)
		},
	})
	p := newProvider(t, s, func(c *openaicompat.Config) {
		c.Name = "compat"
		c.Dialect = openaicompat.Compatible()
		c.Dialect.Reasoning = func(r llm.Reasoning) map[string]any { return map[string]any{"enable_thinking": true} }
	})
	resp, err := newClient(t, p).Chat(context.Background(), llm.ChatReq{Model: "m", MaxTokens: 9,
		Reasoning: &llm.Reasoning{Effort: "high"}, Messages: []llm.Message{llm.User("q")}})
	if err != nil {
		t.Fatal(err)
	}
	body := s.last(t).json(t)
	if body["max_tokens"] != float64(9) || body["enable_thinking"] != true || body["reasoning_effort"] != nil {
		t.Fatalf("body %v", body)
	}
	if resp.Text() != "answer" || resp.Reasoning() != "thinking..." || resp.FinishReason != llm.FinishToolCalls ||
		resp.ToolCalls()[0].Name != "f" || resp.Provider != "compat" || len(resp.Raw) == 0 {
		t.Fatalf("resp %+v", resp)
	}
	if resp.Usage != (llm.Usage{InputTokens: 10, OutputTokens: 5, CachedInputTokens: 4, TotalTokens: 15}) {
		t.Fatalf("usage %+v", resp.Usage)
	}
}

func TestChatStream(t *testing.T) {
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/chat/completions": func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			chunks := []string{
				`{"id":"s1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"hmm"}}]}`,
				`{"id":"s1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Hel"}}]}`,
				`{"id":"s1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"lo"}}]}`,
				`{"id":"s1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\""}},{"index":1,"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}]}}]}`,
				`{"id":"s1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":":1}"}}]},"finish_reason":"tool_calls"}]}`,
				`{"id":"s1","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`,
			}
			for _, c := range chunks {
				fmt.Fprintf(w, "data: %s\n\n", c)
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
		},
	})
	p := newProvider(t, s, func(c *openaicompat.Config) { c.Dialect = openaicompat.Compatible() })
	resp, err := llm.CollectStream(newClient(t, p).ChatStream(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("q")}}))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "Hello" || resp.Reasoning() != "hmm" || resp.Usage.TotalTokens != 5 || resp.FinishReason != llm.FinishToolCalls {
		t.Fatalf("resp %+v", resp)
	}
	if tc := resp.ToolCalls(); len(tc) != 2 || tc[0].Arguments != `{"a":1}` || tc[1].Name != "g" {
		t.Fatalf("tool calls %+v", tc)
	}
	if s.last(t).json(t)["stream_options"].(map[string]any)["include_usage"] != true {
		t.Fatal("include_usage not requested")
	}
}

func TestChatErrors(t *testing.T) {
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
			if strings.Contains(r.Header.Get("X-Case"), "429") {
				w.Header().Set("Retry-After", "7")
				w.Header().Set("X-Request-Id", "req-9")
				writeJSON(w, 429, map[string]any{"error": map[string]any{"message": "slow", "type": "requests", "code": "rate_limit_exceeded"}})
				return
			}
			writeJSON(w, 400, map[string]any{"error": map[string]any{"message": "too long", "code": "context_length_exceeded"}})
		},
	})
	c := newClient(t, newProvider(t, s, nil))
	_, err := c.Chat(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("q")}, Header: http.Header{"X-Case": {"429"}}})
	var e *llm.Error
	if !errors.As(err, &e) || !errors.Is(err, llm.ErrRateLimited) || e.RetryAfter != 7*time.Second || e.RequestID != "req-9" || e.Message != "slow" {
		t.Fatalf("err %#v", err)
	}
	_, err = c.Chat(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("q")}})
	if !errors.Is(err, llm.ErrContextTooLong) {
		t.Fatalf("err %v", err)
	}
	// A stream fails the same way, before any event.
	_, err = llm.CollectStream(c.ChatStream(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("q")}}))
	if !errors.Is(err, llm.ErrContextTooLong) {
		t.Fatalf("stream err %v", err)
	}
}

func TestChatRejectsFileURL(t *testing.T) {
	c := newClient(t, newProvider(t, newServer(t, nil), nil))
	_, err := c.Chat(context.Background(), llm.ChatReq{Model: "m",
		Messages: []llm.Message{llm.UserParts(llm.FileURL("https://x/a.pdf", "application/pdf"))}})
	if !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("err %v", err)
	}
}

func TestConfig(t *testing.T) {
	if _, err := openaicompat.New(openaicompat.Config{}); err == nil {
		t.Fatal("missing key must fail")
	}
	if _, err := openaicompat.New(openaicompat.Config{APIKey: "k"}); err == nil {
		t.Fatal("missing base URL must fail")
	}
	if _, err := openaicompat.New(openaicompat.Config{APIKey: "k", BaseURL: "ftp://x"}); err == nil {
		t.Fatal("bad base URL must fail")
	}
	p, err := openaicompat.New(openaicompat.Config{APIKey: "sk-secret", BaseURL: "https://x.example/v1"})
	if err != nil || p.Name() != "openaicompat" {
		t.Fatal(err)
	}
	if s := fmt.Sprintf("%v %#v", p, openaicompat.Config{APIKey: "sk-secret"}); strings.Contains(s, "sk-secret") {
		t.Fatalf("key leaked: %s", s)
	}
}

func TestThoughtSignatures(t *testing.T) {
	const call = `"id":"c1","type":"function","extra_content":{"google":{"thought_signature":"SIG=="}},"function":{"name":"f","arguments":"{}"}`
	const second = `"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}`
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
			var req struct{ Stream bool }
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.Stream {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintf(w, "data: {\"id\":\"s\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,%s},{\"index\":1,%s}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n", call, second)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprintf(w, `{"id":"r","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[{%s},{%s}]}}]}`, call, second)
		},
	})
	req := llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("q")}}
	for _, on := range []bool{true, false} {
		c := newClient(t, newProvider(t, s, func(c *openaicompat.Config) {
			c.Dialect = openaicompat.Compatible()
			c.Dialect.ThoughtSignatures = on
		}))
		want := ""
		if on {
			want = "SIG=="
		}
		plain, err := c.Chat(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		streamed, err := llm.CollectStream(c.ChatStream(context.Background(), req))
		if err != nil {
			t.Fatal(err)
		}
		for name, resp := range map[string]*llm.ChatResp{"chat": plain, "stream": streamed} {
			if tc := resp.ToolCalls(); len(tc) != 2 || tc[0].Signature != want || tc[1].Signature != "" {
				t.Fatalf("%s, on=%v: tool calls %+v", name, on, tc)
			}
		}

		// A signature is only sent back where the dialect allows it.
		signed := llm.Message{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{
			{ID: "c1", Name: "f", Arguments: "{}", Signature: "SIG=="}, {ID: "c2", Name: "g", Arguments: "{}"}}}
		if _, err := c.Chat(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{
			llm.User("q"), signed, llm.ToolResult(signed.ToolCalls[0], "ok"), llm.ToolResult(signed.ToolCalls[1], "ok")}}); err != nil {
			t.Fatal(err)
		}
		calls := s.last(t).json(t)["messages"].([]any)[1].(map[string]any)["tool_calls"].([]any)
		sent, _ := json.Marshal(calls[0].(map[string]any)["extra_content"])
		if on && string(sent) != `{"google":{"thought_signature":"SIG=="}}` || !on && string(sent) != "null" {
			t.Fatalf("on=%v: sent %s", on, sent)
		}
		if calls[1].(map[string]any)["extra_content"] != nil {
			t.Fatalf("invented a signature: %v", calls[1])
		}
	}
}
