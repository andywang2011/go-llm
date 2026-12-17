package deepseek_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
)

func newProvider(t *testing.T, f *fake) *deepseek.Provider {
	t.Helper()
	p, err := deepseek.New(deepseek.Config{APIKey: "ds-key", BaseURL: f.URL, HTTPClient: f.Client()})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func okChat(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(completion(map[string]any{"role": "assistant", "content": "ok"}, "stop"))
}

func TestChatOptionsWireFormat(t *testing.T) {
	f := newFake(t, okChat)
	c := newClient(t, f)
	off := false
	req := llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{llm.User("hi")}, User: "u-1",
		Tools:     []llm.Tool{{Name: "lookup", Description: "d", Parameters: map[string]any{"type": "object"}}},
		Reasoning: &llm.Reasoning{Effort: "xhigh"}}
	deepseek.ChatOptions{Thinking: &off, SafetyHigh: true, Title: true}.Apply(&req)
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	b := f.body(0)
	if f.paths[0] != "/chat/completions" {
		t.Fatalf("path %s", f.paths[0])
	}
	if b["thinking"].(map[string]any)["type"] != "disabled" || b["logprobs"] != nil ||
		b["safety_check"].(map[string]any)["level"] != "high" || b["title"].(map[string]any)["enabled"] != true ||
		b["user_id"] != "u-1" || b["user"] != nil || b["go-llm.deepseek.web_tools"] != nil {
		t.Fatalf("body %v", b)
	}
	// web tools cannot be combined with safety_check or title: own request
	req2 := llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{llm.User("hi")},
		Tools: []llm.Tool{{Name: "lookup", Description: "d", Parameters: map[string]any{"type": "object"}}}}
	deepseek.ChatOptions{WebSearch: true, ReadURL: true}.Apply(&req2)
	if _, err := c.Chat(context.Background(), req2); err != nil {
		t.Fatal(err)
	}
	b = f.body(1)
	tools := b["tools"].([]any)
	if len(tools) != 3 || tools[0].(map[string]any)["function"].(map[string]any)["name"] != "lookup" ||
		tools[1].(map[string]any)["type"] != "deepseek_web_search" || tools[2].(map[string]any)["type"] != "deepseek_read_url" {
		t.Fatalf("tools %v", tools)
	}
	if req.Extra["thinking"] == nil || len(req2.Tools) != 1 {
		t.Fatalf("caller request must keep its tools: %v", req.Tools)
	}
}

func TestXHighMapsToHigh(t *testing.T) {
	f := newFake(t, okChat)
	_, err := newClient(t, f).Chat(context.Background(), llm.ChatReq{Model: "m",
		Messages: []llm.Message{llm.User("x")}, Reasoning: &llm.Reasoning{Effort: "xhigh"}})
	if err != nil || f.body(0)["reasoning_effort"] != "high" {
		t.Fatalf("%v %v", err, f.body(0))
	}
}

func TestPrefixAndStrictUseBeta(t *testing.T) {
	f := newFake(t, okChat)
	c := newClient(t, f)
	ctx := context.Background()
	_, err := c.Chat(ctx, llm.ChatReq{Model: "m", Messages: []llm.Message{
		llm.User("Write Go"), deepseek.PrefixWithReasoning("```go\n", "Start with a code block.")}})
	if err != nil {
		t.Fatal(err)
	}
	last := f.body(0)["messages"].([]any)[1].(map[string]any)
	if f.paths[0] != "/beta/chat/completions" || last["prefix"] != true || last["reasoning_content"] != "Start with a code block." ||
		last["content"] != "```go\n" {
		t.Fatalf("prefix request %s %v", f.paths[0], last)
	}
	_, err = c.Chat(ctx, llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("x")},
		Tools: []llm.Tool{{Name: "t", Strict: true, Parameters: map[string]any{"type": "object"}}}})
	if err != nil || f.paths[1] != "/beta/chat/completions" {
		t.Fatalf("strict tools path %v %v", err, f.paths)
	}
	_, err = c.Chat(ctx, llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("x")}})
	if err != nil || f.paths[2] != "/chat/completions" {
		t.Fatalf("plain path %v %v", err, f.paths)
	}
}

func TestDetails(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c","object":"chat.completion","created":1,"model":"m","system_fingerprint":"fp",
"choices":[{"index":0,"finish_reason":"stop","logprobs":{"content":[{"token":"ok","logprob":-0.1,"bytes":[111,107],"top_logprobs":[{"token":"ok","logprob":-0.1,"bytes":[111,107]}]}]},
"message":{"role":"assistant","content":"ok","title":"A title","annotations":[{"type":"url_citation"}],"server_tool_calls":[{"id":"s1"}]}}],
"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_cache_hit_tokens":4,"prompt_cache_miss_tokens":6,
"completion_tokens_details":{"safety_tokens":1},"server_tool_use":{"tool_search":2}}}`))
	})
	resp, err := newClient(t, f).Chat(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("x")}})
	if err != nil {
		t.Fatal(err)
	}
	d, err := deepseek.Details(resp)
	if err != nil {
		t.Fatal(err)
	}
	if d.Title != "A title" || d.SystemFingerprint != "fp" || len(d.Annotations) != 1 || len(d.ServerToolCalls) != 1 ||
		d.CacheHitTokens != 4 || d.CacheMissTokens != 6 || d.SafetyTokens != 1 || d.ServerToolUse.ToolSearch != 2 ||
		d.Logprobs == nil || d.Logprobs.Content[0].Token != "ok" || len(d.Logprobs.Content[0].TopLogprobs) != 1 {
		t.Fatalf("details %+v", d)
	}
	if _, err := deepseek.Details(&llm.ChatResp{}); err == nil {
		t.Fatal("empty raw must fail")
	}
}

func TestFIM(t *testing.T) {
	var f *fake
	f = newFake(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer ds-key" {
			t.Errorf("auth %q", r.Header.Get("Authorization"))
		}
		if r.Header.Get("Accept") == "text/event-stream" || streamAsked(f) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"id\":\"f\",\"choices\":[{\"text\":\"a +\",\"finish_reason\":null}]}\n\n")
			fmt.Fprint(w, "data: {\"id\":\"f\",\"choices\":[{\"text\":\" b\",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"f","object":"text_completion","model":"m","choices":[{"index":0,"text":"a + b","finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8,"prompt_cache_hit_tokens":2}}`))
	})
	p := newProvider(t, f)
	ctx := context.Background()
	resp, err := p.Complete(ctx, deepseek.FIMReq{Model: "m", Prompt: "def add(a, b):\n    return ", Suffix: "\n", MaxTokens: 32,
		Temperature: llm.Ptr(0.0), Stop: []string{"\n\n"}})
	if err != nil || resp.Text != "a + b" || resp.Usage.CachedInputTokens != 2 || resp.Usage.TotalTokens != 8 {
		t.Fatalf("%v %+v", err, resp)
	}
	b := f.body(0)
	if f.paths[0] != "/beta/completions" || b["suffix"] != "\n" || b["max_tokens"] != float64(32) || b["temperature"] != float64(0) ||
		b["stream"] != nil {
		t.Fatalf("request %s %v", f.paths[0], b)
	}
	var text string
	var last *deepseek.FIMChunk
	for ch, err := range p.CompleteStream(ctx, deepseek.FIMReq{Model: "m", Prompt: "x"}) {
		if err != nil {
			t.Fatal(err)
		}
		text += ch.TextDelta
		last = ch
	}
	if text != "a + b" || last.FinishReason != "stop" || last.Usage == nil || last.Usage.TotalTokens != 8 {
		t.Fatalf("stream %q %+v", text, last)
	}
	for _, bad := range []deepseek.FIMReq{{Prompt: "x"}, {Model: "m"}, {Model: "m", Prompt: "x", Echo: true, Suffix: "y"}, {Model: "m", Prompt: "x", Logprobs: 21}} {
		if _, err := p.Complete(ctx, bad); !errors.Is(err, llm.ErrInvalidRequest) {
			t.Fatalf("%+v: %v", bad, err)
		}
	}
}

func streamAsked(f *fake) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.bodies[len(f.bodies)-1]["stream"] == true
}

func TestModelsAndBalance(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/models":
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"deepseek-flash","object":"model","owned_by":"deepseek","context_window":1048576,"max_output_tokens":393216,"input_modalities":["text","image"],"effort":{"supported_levels":["low","high","max"],"default_level":"high"}}]}`))
		case "/user/balance":
			_, _ = w.Write([]byte(`{"is_available":true,"balance_infos":[{"currency":"CNY","total_balance":"110.00","granted_balance":"10.00","topped_up_balance":"100.00"}]}`))
		default:
			w.WriteHeader(402)
			_, _ = w.Write([]byte(`{"error":{"message":"Insufficient Balance","type":"unknown_error","code":"invalid_request_error"}}`))
		}
	})
	p := newProvider(t, f)
	ctx := context.Background()
	ms, err := p.Models(ctx)
	if err != nil || len(ms) != 1 || ms[0].MaxOutputTokens != 393216 || ms[0].Effort.DefaultLevel != "high" || len(ms[0].InputModalities) != 2 {
		t.Fatalf("%v %+v", err, ms)
	}
	bal, err := p.Balance(ctx)
	if err != nil || !bal.IsAvailable || bal.BalanceInfos[0].TotalBalance != "110.00" {
		t.Fatalf("%v %+v", err, bal)
	}
	f2 := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(402)
		_, _ = w.Write([]byte(`{"error":{"message":"Insufficient Balance"}}`))
	})
	_, err = newProvider(t, f2).Balance(ctx)
	var le *llm.Error
	if !errors.As(err, &le) || le.StatusCode != 402 || le.Message != "Insufficient Balance" {
		t.Fatalf("error %v", err)
	}
}

func TestLogprobsExcludesOtherExtensions(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) { t.Error("request must not be sent") })
	c := newClient(t, f)
	req := llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{llm.User("x")}}
	deepseek.ChatOptions{Logprobs: true, Title: true}.Apply(&req)
	if _, err := c.Chat(context.Background(), req); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("got %v", err)
	}
}

func TestLogprobsWireFormat(t *testing.T) {
	f := newFake(t, okChat)
	req := llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{llm.User("hi")}}
	deepseek.ChatOptions{Logprobs: true, TopLogprobs: 3}.Apply(&req)
	if _, err := newClient(t, f).Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if b := f.body(0); b["logprobs"] != true || b["top_logprobs"] != float64(3) {
		t.Fatalf("body %v", b)
	}
}
