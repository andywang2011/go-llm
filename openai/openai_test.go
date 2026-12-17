package openai_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

func TestOpenAIDialectAndHeaders(t *testing.T) {
	var body map[string]any
	var hdr http.Header
	var path string
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &body)
		hdr, path = r.Header.Clone(), r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","created":1,"model":"gpt-4o-mini","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	defer srv.Close()
	p, err := openai.New(openai.Config{APIKey: "sk-test", BaseURL: srv.URL + "/v1", Organization: "org-1", Project: "proj-1", HTTPClient: srv.Client()})
	if err != nil {
		t.Fatal(err)
	}
	if p.Name() != "openai" {
		t.Fatalf("name %q", p.Name())
	}
	resp, err := p.Chat(context.Background(), llm.ChatReq{Model: "gpt-4o-mini", MaxTokens: 50, Messages: []llm.Message{llm.User("x")}})
	if err != nil || resp.Text() != "hi" {
		t.Fatalf("%v %+v", err, resp)
	}
	if path != "/v1/chat/completions" || hdr.Get("Authorization") != "Bearer sk-test" ||
		hdr.Get("Openai-Organization") != "org-1" || hdr.Get("Openai-Project") != "proj-1" ||
		body["max_completion_tokens"] != float64(50) || body["max_tokens"] != nil {
		t.Fatalf("%s %v %v", path, hdr, body)
	}
}

func TestConfig(t *testing.T) {
	if _, err := openai.New(openai.Config{}); err == nil {
		t.Fatal("missing key must fail")
	}
	if _, err := openai.New(openai.Config{APIKey: "k", BaseURL: "ftp://x"}); err == nil {
		t.Fatal("bad base URL must fail")
	}
	cfg := openai.Config{APIKey: "sk-secret"}
	if s := fmt.Sprintf("%v %#v", cfg, cfg); strings.Contains(s, "sk-secret") {
		t.Fatalf("key leaked: %s", s)
	}
	if openai.ConfigDefault().BaseURL != "https://api.openai.com/v1" {
		t.Fatal("default base URL")
	}
}
