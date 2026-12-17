package gemini_test

import (
	"context"
	"encoding/base64"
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
	"github.com/andywang2011/go-llm/gemini"
)

type recorded struct {
	Method, Path, Query string
	Header              http.Header
	Body                map[string]any
}

// fakeGemini routes on "METHOD path-suffix" and records requests.
type fakeGemini struct {
	*httptest.Server
	mu   sync.Mutex
	reqs []recorded
}

func newFake(t *testing.T, routes map[string]func(w http.ResponseWriter, r *http.Request)) *fakeGemini {
	t.Helper()
	f := &fakeGemini{}
	f.Server = httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		f.mu.Lock()
		f.reqs = append(f.reqs, recorded{r.Method, r.URL.Path, r.URL.RawQuery, r.Header.Clone(), body})
		f.mu.Unlock()
		for key, h := range routes {
			method, suffix, _ := strings.Cut(key, " ")
			if r.Method == method && strings.HasSuffix(r.URL.Path, suffix) {
				h(w, r)
				return
			}
		}
		http.Error(w, `{"error":{"code":404,"message":"no route","status":"NOT_FOUND"}}`, 404)
	}))
	t.Cleanup(f.Close)
	return f
}

func (f *fakeGemini) last(t *testing.T) recorded {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.reqs) == 0 {
		t.Fatal("no request")
	}
	return f.reqs[len(f.reqs)-1]
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func newClient(t *testing.T, f *fakeGemini, mutate func(*gemini.Config)) (llm.Client, *gemini.Provider) {
	t.Helper()
	cfg := gemini.Config{APIKey: "g-key", BaseURL: f.URL, HTTPClient: f.Client()}
	if mutate != nil {
		mutate(&cfg)
	}
	p, err := gemini.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}, Retry: llm.RetryConfig{MaxAttempts: 1}})
	if err != nil {
		t.Fatal(err)
	}
	return c, p
}

func candidate(parts ...map[string]any) map[string]any {
	return map[string]any{
		"responseId":   "resp-1",
		"modelVersion": "gemini-test-001",
		"candidates": []any{map[string]any{
			"content":      map[string]any{"role": "model", "parts": parts},
			"finishReason": "STOP",
		}},
		"usageMetadata": map[string]any{"promptTokenCount": 7, "candidatesTokenCount": 3,
			"thoughtsTokenCount": 2, "totalTokenCount": 12, "cachedContentTokenCount": 1},
	}
}

func TestChatTranslation(t *testing.T) {
	sig := base64.StdEncoding.EncodeToString([]byte("sig-bytes"))
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :generateContent": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, candidate(
				map[string]any{"text": "plan", "thought": true},
				map[string]any{"text": "answer"},
				map[string]any{"functionCall": map[string]any{"name": "lookup", "args": map[string]any{"q": "x"}}, "thoughtSignature": sig},
			))
		},
	})
	t.Setenv("GEMINI_API_KEY", "env-key")
	t.Setenv("GOOGLE_GEMINI_BASE_URL", "https://127.0.0.1:1/")
	c, _ := newClient(t, f, func(cfg *gemini.Config) { cfg.HeaderFunc = llm.HigressHeaders("gemini") })
	temp := 0.5
	resp, err := c.Chat(context.Background(), llm.ChatReq{
		Model: "gemini-test",
		Messages: []llm.Message{
			llm.System("rule one"),
			llm.System("rule two"),
			llm.UserParts(llm.Text("read this"), llm.PDF([]byte("%PDF"), "a.pdf")),
			{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c1", Name: "lookup", Arguments: `{"q":"y"}`, Signature: sig}}},
			llm.ToolResult(llm.ToolCall{ID: "c1", Name: "lookup"}, `{"hits":2}`),
		},
		Tools:          []llm.Tool{{Name: "lookup", Parameters: map[string]any{"type": "object"}}},
		ToolChoice:     llm.ToolChoiceRequired,
		ResponseFormat: llm.JSONSchema("out", map[string]any{"type": "object"}),
		MaxTokens:      64,
		Temperature:    &temp,
		Reasoning:      &llm.Reasoning{BudgetTokens: 128},
		Extra:          map[string]any{"cachedContent": "cachedContents/x"},
	})
	if err != nil {
		t.Fatal(err)
	}
	r := f.last(t)
	if !strings.HasSuffix(r.Path, "/v1beta/models/gemini-test:generateContent") {
		t.Fatalf("path %s", r.Path)
	}
	if r.Header.Get("X-Goog-Api-Key") != "g-key" || r.Header.Get("X-Higress-Llm-Model") != "gemini-test" || r.Header.Get("X-Higress-Llm-Provider") != "gemini" {
		t.Fatalf("headers %v", r.Header)
	}
	sys := r.Body["systemInstruction"].(map[string]any)["parts"].([]any)[0].(map[string]any)["text"]
	if sys != "rule one\n\nrule two" {
		t.Fatalf("system %v", sys)
	}
	contents := r.Body["contents"].([]any)
	if len(contents) != 3 {
		t.Fatalf("contents %v", contents)
	}
	pdf := contents[0].(map[string]any)["parts"].([]any)[1].(map[string]any)["inlineData"].(map[string]any)
	if pdf["mimeType"] != "application/pdf" {
		t.Fatalf("pdf part %v", pdf)
	}
	call := contents[1].(map[string]any)["parts"].([]any)[0].(map[string]any)
	if call["thoughtSignature"] != sig || call["functionCall"].(map[string]any)["name"] != "lookup" {
		t.Fatalf("call part %v", call)
	}
	fr := contents[2].(map[string]any)["parts"].([]any)[0].(map[string]any)["functionResponse"].(map[string]any)
	if fr["name"] != "lookup" || fr["response"].(map[string]any)["hits"] != float64(2) {
		t.Fatalf("function response %v", fr)
	}
	gc := r.Body["generationConfig"].(map[string]any)
	if gc["maxOutputTokens"] != float64(64) || gc["responseMimeType"] != "application/json" ||
		gc["thinkingConfig"].(map[string]any)["thinkingBudget"] != float64(128) {
		t.Fatalf("generationConfig %v", gc)
	}
	if r.Body["toolConfig"].(map[string]any)["functionCallingConfig"].(map[string]any)["mode"] != "ANY" {
		t.Fatalf("toolConfig %v", r.Body["toolConfig"])
	}
	if r.Body["cachedContent"] != "cachedContents/x" {
		t.Fatalf("extra body not merged: %v", r.Body)
	}

	if resp.Text() != "answer" || resp.Reasoning() != "plan" || resp.Model != "gemini-test-001" || resp.ID != "resp-1" {
		t.Fatalf("resp %+v", resp)
	}
	tc := resp.ToolCalls()
	if len(tc) != 1 || tc[0].Signature != sig || tc[0].Arguments != `{"q":"x"}` || tc[0].ID == "" || resp.FinishReason != llm.FinishToolCalls {
		t.Fatalf("tool calls %+v", tc)
	}
	if resp.Usage != (llm.Usage{InputTokens: 7, OutputTokens: 5, ReasoningTokens: 2, CachedInputTokens: 1, TotalTokens: 12}) {
		t.Fatalf("usage %+v", resp.Usage)
	}
}

func TestChatStream(t *testing.T) {
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :streamGenerateContent": func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, c := range []map[string]any{
				{"candidates": []any{map[string]any{"content": map[string]any{"role": "model", "parts": []any{map[string]any{"text": "hm", "thought": true}}}}}},
				{"candidates": []any{map[string]any{"content": map[string]any{"role": "model", "parts": []any{map[string]any{"text": "Hel"}}}}}},
				candidate(map[string]any{"text": "lo"}),
			} {
				b, _ := json.Marshal(c)
				fmt.Fprintf(w, "data: %s\r\n\r\n", b)
			}
		},
	})
	c, _ := newClient(t, f, nil)
	resp, err := llm.CollectStream(c.ChatStream(context.Background(), llm.ChatReq{Model: "gemini-test", Messages: []llm.Message{llm.User("q")}}))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "Hello" || resp.Reasoning() != "hm" || resp.FinishReason != llm.FinishStop || resp.Usage.TotalTokens != 12 {
		t.Fatalf("resp %+v", resp)
	}
	if q := f.last(t).Query; !strings.Contains(q, "alt=sse") {
		t.Fatalf("query %q", q)
	}
}

func TestErrors(t *testing.T) {
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :generateContent": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 429, map[string]any{"error": map[string]any{"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
		},
	})
	c, _ := newClient(t, f, nil)
	_, err := c.Chat(context.Background(), llm.ChatReq{Model: "gemini-test", Messages: []llm.Message{llm.User("q")}})
	var e *llm.Error
	if !errors.As(err, &e) || !errors.Is(err, llm.ErrRateLimited) || e.Message != "quota" || e.Provider != "gemini" {
		t.Fatalf("err %#v", err)
	}
}

func TestToolResultNeedsName(t *testing.T) {
	f := newFake(t, nil)
	c, _ := newClient(t, f, nil)
	_, err := c.Chat(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{
		llm.User("q"), {Role: llm.RoleTool, ToolCallID: "x", Parts: []llm.Part{llm.Text("{}")}}}})
	if !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("err %v", err)
	}
}

func TestConfigRedaction(t *testing.T) {
	if _, err := gemini.New(gemini.Config{}); err == nil {
		t.Fatal("missing key must fail")
	}
	s := fmt.Sprintf("%v %#v", gemini.Config{APIKey: "secret-key"}, gemini.Config{APIKey: "secret-key"})
	if strings.Contains(s, "secret-key") {
		t.Fatal(s)
	}
}
