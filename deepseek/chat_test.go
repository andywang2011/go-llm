package deepseek_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
)

type fake struct {
	*httptest.Server
	mu     sync.Mutex
	bodies []map[string]any
	paths  []string
}

func newFake(t *testing.T, h http.HandlerFunc) *fake {
	t.Helper()
	f := &fake{}
	f.Server = httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		r.Body = io.NopCloser(bytes.NewReader(raw)) // handlers may read it again
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		f.mu.Lock()
		f.bodies = append(f.bodies, body)
		f.paths = append(f.paths, r.URL.Path)
		f.mu.Unlock()
		h(w, r)
	}))
	t.Cleanup(f.Close)
	return f
}

func (f *fake) body(i int) map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.bodies[i]
}

func newClient(t *testing.T, f *fake) llm.Client {
	t.Helper()
	p, err := deepseek.New(deepseek.Config{APIKey: "ds-key", BaseURL: f.URL, HTTPClient: f.Client()})
	if err != nil {
		t.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}, Retry: llm.RetryConfig{MaxAttempts: 1}})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func completion(msg map[string]any, finish string) map[string]any {
	return map[string]any{"id": "c1", "object": "chat.completion", "created": 1, "model": "deepseek-v4-flash",
		"choices": []any{map[string]any{"index": 0, "finish_reason": finish, "message": msg}},
		"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
			"prompt_cache_hit_tokens": 64, "prompt_cache_miss_tokens": 36}}
}

func TestToolLoopEchoesReasoning(t *testing.T) {
	turn := 0
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		turn++
		w.Header().Set("Content-Type", "application/json")
		if turn == 1 {
			_ = json.NewEncoder(w).Encode(completion(map[string]any{"role": "assistant", "content": "",
				"reasoning_content": "I need the weather.",
				"tool_calls": []any{map[string]any{"id": "call_1", "type": "function",
					"function": map[string]any{"name": "weather", "arguments": `{"city":"Paris"}`}}}}, "tool_calls"))
			return
		}
		_ = json.NewEncoder(w).Encode(completion(map[string]any{"role": "assistant", "content": "Sunny."}, "stop"))
	})
	c := newClient(t, f)
	ctx := context.Background()
	req := llm.ChatReq{
		Model:     "deepseek-v4-flash",
		Messages:  []llm.Message{llm.User("Weather in Paris?")},
		Tools:     []llm.Tool{{Name: "weather", Parameters: map[string]any{"type": "object"}}},
		Reasoning: &llm.Reasoning{Effort: "medium"},
		MaxTokens: 512,
	}
	resp, err := c.Chat(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Reasoning() != "I need the weather." || len(resp.ToolCalls()) != 1 || resp.Usage.CachedInputTokens != 64 {
		t.Fatalf("resp %+v", resp)
	}
	b := f.body(0)
	if f.paths[0] != "/chat/completions" || b["max_tokens"] != float64(512) || b["reasoning_effort"] != "high" ||
		b["thinking"].(map[string]any)["type"] != "enabled" {
		t.Fatalf("first request %s %v", f.paths[0], b)
	}

	req.Messages = append(req.Messages, resp.Message, llm.ToolResult(resp.ToolCalls()[0], `{"sky":"sunny"}`))
	resp, err = c.Chat(ctx, req)
	if err != nil || resp.Text() != "Sunny." {
		t.Fatalf("second turn %v %+v", err, resp)
	}
	assistant := f.body(1)["messages"].([]any)[1].(map[string]any)
	if assistant["reasoning_content"] != "I need the weather." || assistant["tool_calls"] == nil {
		t.Fatalf("assistant turn not echoed: %v", assistant)
	}
}

func TestThinkingOffAndStream(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, chunk := range []string{
			`{"id":"s","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"hm"}}]}`,
			`{"id":"s","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Hi"}}]}`,
			`{"id":"s","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}`,
		} {
			fmt.Fprintf(w, "data: %s\n\n", chunk)
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	})
	c := newClient(t, f)
	resp, err := llm.CollectStream(c.ChatStream(context.Background(), llm.ChatReq{
		Model: "deepseek-v4-flash", Messages: []llm.Message{llm.User("hi")}, Reasoning: &llm.Reasoning{Effort: "none"}}))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "Hi" || resp.Reasoning() != "hm" || resp.Usage.TotalTokens != 4 {
		t.Fatalf("resp %+v", resp)
	}
	b := f.body(0)
	if b["thinking"].(map[string]any)["type"] != "disabled" || b["reasoning_effort"] != nil {
		t.Fatalf("body %v", b)
	}
}

func TestUnsupportedCapabilities(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) { http.NotFound(w, nil) })
	c := newClient(t, f)
	for _, cp := range []llm.Capability{llm.CapEmbed, llm.CapImage, llm.CapBatch} {
		if c.Supports("deepseek-v4-flash", cp) {
			t.Fatalf("%s must be unsupported", cp)
		}
	}
	for _, cp := range []llm.Capability{llm.CapChat, llm.CapFile, llm.CapSpeech, llm.CapTranscribe} {
		if !c.Supports("deepseek-v4-flash", cp) {
			t.Fatalf("%s must be supported", cp)
		}
	}
	_, err := c.Embed(context.Background(), llm.EmbedReq{Model: "deepseek-v4-flash", Inputs: []string{"x"}})
	if !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("err %v", err)
	}
	if len(f.paths) != 0 {
		t.Fatal("unsupported call reached the network")
	}
}

func TestConfig(t *testing.T) {
	if _, err := deepseek.New(deepseek.Config{}); err == nil {
		t.Fatal("missing key must fail")
	}
	p, err := deepseek.New(deepseek.Config{APIKey: "ds-secret"})
	if err != nil {
		t.Fatal(err)
	}
	if s := fmt.Sprintf("%v %#v", p, deepseek.Config{APIKey: "ds-secret"}); strings.Contains(s, "ds-secret") {
		t.Fatal(s)
	}
	if p.Name() != "deepseek" || p.Compat() == nil {
		t.Fatal("name or compat")
	}
}

func TestJSONSchemaFallsBackToJSONMode(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(completion(map[string]any{"role": "assistant", "content": `{"city":"Paris"}`}, "stop"))
	})
	c := newClient(t, f)
	type answer struct {
		City string `json:"city"`
	}
	got, _, err := llm.ChatJSON[answer](context.Background(), c, llm.ChatReq{Model: "deepseek-v4-flash",
		Messages: []llm.Message{llm.System("Be terse."), llm.User("Capital of France?")}})
	if err != nil || got.City != "Paris" {
		t.Fatalf("%v %+v", err, got)
	}
	b := f.body(0)
	msgs := b["messages"].([]any)
	first := msgs[0].(map[string]any)
	if b["response_format"].(map[string]any)["type"] != "json_object" || first["role"] != "system" ||
		!strings.Contains(first["content"].(string), `"city"`) || len(msgs) != 3 {
		t.Fatalf("body %v", b)
	}
}
