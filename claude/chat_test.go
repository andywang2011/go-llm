package claude_test

import (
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
	"github.com/andywang2011/go-llm/claude"
)

type recorded struct {
	Method, Path string
	Header       http.Header
	Body         map[string]any
}

type fake struct {
	*httptest.Server
	mu   sync.Mutex
	reqs []recorded
}

func newFake(t *testing.T, h http.HandlerFunc) *fake {
	t.Helper()
	f := &fake{}
	f.Server = httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		f.mu.Lock()
		f.reqs = append(f.reqs, recorded{r.Method, r.URL.Path, r.Header.Clone(), body})
		f.mu.Unlock()
		h(w, r)
	}))
	t.Cleanup(f.Close)
	return f
}

func (f *fake) req(i int) recorded {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.reqs[i]
}

func newProvider(t *testing.T, f *fake) *claude.Provider {
	t.Helper()
	p, err := claude.New(claude.Config{APIKey: "sk-ant-test", BaseURL: f.URL, HTTPClient: f.Client()})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func newClient(t *testing.T, f *fake) llm.Client {
	t.Helper()
	c, err := llm.New(llm.Config{Providers: []llm.Provider{newProvider(t, f)}, Retry: llm.RetryConfig{MaxAttempts: 1}})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func message(content []any, stop string) map[string]any {
	return map[string]any{"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
		"content": content, "stop_reason": stop, "stop_sequence": nil,
		"usage": map[string]any{"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 60,
			"cache_creation_input_tokens": 10, "output_tokens_details": map[string]any{"thinking_tokens": 7}}}
}

func TestToolLoopWireFormat(t *testing.T) {
	turn := 0
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		turn++
		if turn == 1 {
			writeJSON(w, 200, message([]any{
				map[string]any{"type": "thinking", "thinking": "I need the weather.", "signature": "sig-1"},
				map[string]any{"type": "text", "text": "Checking."},
				map[string]any{"type": "tool_use", "id": "toolu_1", "name": "weather", "input": map[string]any{"city": "Paris"}},
				map[string]any{"type": "tool_use", "id": "toolu_2", "name": "weather", "input": map[string]any{"city": "Rome"}},
			}, "tool_use"))
			return
		}
		writeJSON(w, 200, message([]any{map[string]any{"type": "text", "text": "Both are sunny."}}, "end_turn"))
	})
	c := newClient(t, f)
	ctx := context.Background()
	req := llm.ChatReq{
		Model:     "claude-sonnet-4-5",
		Messages:  []llm.Message{llm.System("Be brief."), llm.User("Weather in Paris and Rome?")},
		Tools:     []llm.Tool{{Name: "weather", Description: "Get weather", Parameters: map[string]any{"type": "object"}, Strict: true}},
		Reasoning: &llm.Reasoning{BudgetTokens: 2000},
		Stop:      []string{"END"},
		User:      "u-7",
	}
	resp, err := c.Chat(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Reasoning() != "I need the weather." || resp.Text() != "Checking." || len(resp.ToolCalls()) != 2 ||
		resp.FinishReason != llm.FinishToolCalls || resp.ToolCalls()[0].Arguments != `{"city":"Paris"}` {
		t.Fatalf("resp %+v", resp)
	}
	if u := resp.Usage; u.InputTokens != 170 || u.CachedInputTokens != 60 || u.OutputTokens != 20 || u.ReasoningTokens != 7 || u.TotalTokens != 190 {
		t.Fatalf("usage %+v", u)
	}
	r := f.req(0)
	b := r.Body
	if r.Path != "/v1/messages" || r.Header.Get("X-Api-Key") != "sk-ant-test" || r.Header.Get("Anthropic-Version") == "" {
		t.Fatalf("headers %s %v", r.Path, r.Header)
	}
	sys := b["system"].([]any)[0].(map[string]any)
	th := b["thinking"].(map[string]any)
	tool := b["tools"].([]any)[0].(map[string]any)
	if b["max_tokens"] != float64(4096) || sys["text"] != "Be brief." || th["type"] != "enabled" || th["budget_tokens"] != float64(2000) ||
		tool["strict"] != true || tool["input_schema"].(map[string]any)["type"] != "object" ||
		b["stop_sequences"].([]any)[0] != "END" || b["metadata"].(map[string]any)["user_id"] != "u-7" {
		t.Fatalf("body %v", b)
	}

	req.Messages = append(req.Messages, resp.Message,
		llm.ToolResult(resp.ToolCalls()[0], `{"sky":"sunny"}`), llm.ToolResult(resp.ToolCalls()[1], `{"sky":"clear"}`))
	resp, err = c.Chat(ctx, req)
	if err != nil || resp.Text() != "Both are sunny." || resp.FinishReason != llm.FinishStop {
		t.Fatalf("second turn %v %+v", err, resp)
	}
	msgs := f.req(1).Body["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("results must merge into one user message: %v", msgs)
	}
	assistant := msgs[1].(map[string]any)["content"].([]any)
	if assistant[0].(map[string]any)["type"] != "thinking" || assistant[0].(map[string]any)["signature"] != "sig-1" ||
		assistant[2].(map[string]any)["type"] != "tool_use" || assistant[2].(map[string]any)["input"].(map[string]any)["city"] != "Paris" {
		t.Fatalf("assistant turn %v", assistant)
	}
	results := msgs[2].(map[string]any)["content"].([]any)
	if len(results) != 2 || results[0].(map[string]any)["tool_use_id"] != "toolu_1" || results[1].(map[string]any)["type"] != "tool_result" {
		t.Fatalf("tool results %v", results)
	}
}

func TestPartsAndStructuredOutput(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, 200, message([]any{map[string]any{"type": "text", "text": `{"title":"T"}`}}, "end_turn"))
	})
	c := newClient(t, f)
	type doc struct {
		Title string `json:"title"`
	}
	out, _, err := llm.ChatJSON[doc](context.Background(), c, llm.ChatReq{Model: "claude-sonnet-4-5", Messages: []llm.Message{
		llm.UserParts(llm.Text("Parse"), llm.PDF([]byte("%PDF"), "a.pdf"), llm.ImageURL("https://x/y.png"),
			llm.ImageData([]byte("png"), "image/png"), llm.FileRefPart(&llm.File{ID: "file_01", MIMEType: "application/pdf"}))}})
	if err != nil || out.Title != "T" {
		t.Fatalf("%v %+v", err, out)
	}
	b := f.req(0).Body
	content := b["messages"].([]any)[0].(map[string]any)["content"].([]any)
	kinds := []string{}
	for _, p := range content {
		kinds = append(kinds, p.(map[string]any)["type"].(string))
	}
	pdf := content[1].(map[string]any)["source"].(map[string]any)
	img := content[2].(map[string]any)["source"].(map[string]any)
	file := content[4].(map[string]any)["source"].(map[string]any)
	if strings.Join(kinds, ",") != "text,document,image,image,document" || pdf["type"] != "base64" || pdf["media_type"] != "application/pdf" ||
		img["type"] != "url" || content[3].(map[string]any)["source"].(map[string]any)["type"] != "base64" || file["type"] != "file" || file["file_id"] != "file_01" {
		t.Fatalf("content %v", content)
	}
	format := b["output_config"].(map[string]any)["format"].(map[string]any)
	if format["type"] != "json_schema" || format["schema"].(map[string]any)["type"] != "object" {
		t.Fatalf("output_config %v", b["output_config"])
	}
	// json_object has no native mode: the instruction goes into the system prompt
	_, err = c.Chat(context.Background(), llm.ChatReq{Model: "claude-sonnet-4-5", Messages: []llm.Message{llm.User("x")},
		ResponseFormat: llm.JSONObject(), Reasoning: &llm.Reasoning{Effort: "high"}})
	if err != nil {
		t.Fatal(err)
	}
	b = f.req(1).Body
	if b["system"] == nil || b["output_config"].(map[string]any)["effort"] != "high" || b["thinking"].(map[string]any)["type"] != "adaptive" {
		t.Fatalf("json_object body %v", b)
	}
	if _, err := c.Chat(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{
		llm.UserParts(llm.Part{Type: llm.PartAudio, Data: []byte("x")})}}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("audio part: %v", err)
	}
}

func TestStream(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		ev := func(name, data string) { fmt.Fprintf(w, "event: %s\ndata: %s\n\n", name, data) }
		ev("message_start", `{"type":"message_start","message":{"id":"msg_s","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[],"stop_reason":null,"usage":{"input_tokens":25,"output_tokens":1,"cache_read_input_tokens":5}}}`)
		ev("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`)
		ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}`)
		ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-9"}}`)
		ev("content_block_stop", `{"type":"content_block_stop","index":0}`)
		ev("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`)
		ev("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hel"}}`)
		ev("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"lo"}}`)
		ev("content_block_stop", `{"type":"content_block_stop","index":1}`)
		ev("content_block_start", `{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_9","name":"weather","input":{}}}`)
		ev("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}`)
		ev("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"Rome\"}"}}`)
		ev("content_block_stop", `{"type":"content_block_stop","index":2}`)
		ev("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":15}}`)
		ev("message_stop", `{"type":"message_stop"}`)
	})
	resp, err := llm.CollectStream(newClient(t, f).ChatStream(context.Background(), llm.ChatReq{
		Model: "claude-sonnet-4-5", Messages: []llm.Message{llm.User("hi")}}))
	if err != nil {
		t.Fatal(err)
	}
	if resp.ID != "msg_s" || resp.Text() != "Hello" || resp.Reasoning() != "hmm" || resp.FinishReason != llm.FinishToolCalls {
		t.Fatalf("resp %+v", resp)
	}
	calls := resp.ToolCalls()
	if len(calls) != 1 || calls[0].ID != "toolu_9" || calls[0].Arguments != `{"city":"Rome"}` {
		t.Fatalf("calls %+v", calls)
	}
	if u := resp.Usage; u.InputTokens != 30 || u.CachedInputTokens != 5 || u.OutputTokens != 15 || u.TotalTokens != 45 {
		t.Fatalf("usage %+v", u)
	}
	var sig string
	for _, p := range resp.Message.Parts {
		if p.Type == llm.PartReasoning {
			sig = p.Signature
		}
	}
	if sig != "sig-9" || f.req(0).Body["stream"] != true {
		t.Fatalf("signature %q stream %v", sig, f.req(0).Body["stream"])
	}
}

func TestErrors(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.Header.Get("X-Case") {
		case "long":
			w.WriteHeader(400)
			_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 250000 tokens > 200000 maximum"}}`))
		case "rate":
			w.Header().Set("Retry-After", "7")
			w.WriteHeader(429)
			_, _ = w.Write([]byte(`{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`))
		default:
			w.WriteHeader(529)
			_, _ = w.Write([]byte(`{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`))
		}
	})
	c := newClient(t, f)
	call := func(kind string) error {
		_, err := c.Chat(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("x")}, Header: http.Header{"X-Case": {kind}}})
		return err
	}
	if err := call("long"); !errors.Is(err, llm.ErrContextTooLong) || !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("long: %v", err)
	}
	var le *llm.Error
	if err := call("rate"); !errors.Is(err, llm.ErrRateLimited) || !errors.As(err, &le) || le.RetryAfter.Seconds() != 7 || le.Message != "slow down" {
		t.Fatalf("rate: %v", err)
	}
	if err := call("busy"); !errors.Is(err, llm.ErrServer) || !errors.As(err, &le) || le.Type != "overloaded_error" {
		t.Fatalf("busy: %v", err)
	}
}

func TestConfig(t *testing.T) {
	if _, err := claude.New(claude.Config{}); err == nil {
		t.Fatal("missing credentials must fail")
	}
	cfg := claude.Config{APIKey: "sk-ant-secret", AuthToken: "tok-secret"}
	for _, s := range []string{cfg.String(), fmt.Sprintf("%#v", cfg)} {
		if strings.Contains(s, "secret") {
			t.Fatalf("credentials leaked: %s", s)
		}
	}
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, 200, message([]any{map[string]any{"type": "text", "text": "ok"}}, "end_turn"))
	})
	p, err := claude.New(claude.Config{AuthToken: "tok", BaseURL: f.URL, HTTPClient: f.Client(), DefaultMaxTokens: 777,
		HeaderFunc: func(model string) http.Header { return http.Header{"X-Model-Route": {model}} }})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Chat(context.Background(), llm.ChatReq{Model: "claude-x", Messages: []llm.Message{llm.User("x")}}); err != nil {
		t.Fatal(err)
	}
	r := f.req(0)
	if r.Header.Get("Authorization") != "Bearer tok" || r.Header.Get("X-Model-Route") != "claude-x" || r.Body["max_tokens"] != float64(777) {
		t.Fatalf("request %v %v", r.Header, r.Body)
	}
}
