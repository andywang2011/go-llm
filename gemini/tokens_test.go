package gemini_test

import (
	"context"
	"net/http"
	"strings"
	"testing"

	llm "github.com/andywang2011/go-llm"
)

func TestCountTokens(t *testing.T) {
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :countTokens": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"totalTokens": 57})
		},
	})
	c, _ := newClient(t, f, nil)
	resp, err := c.CountTokens(context.Background(), llm.CountTokensReq{Model: "gemini-2.5-flash",
		Messages: []llm.Message{llm.System("Be brief."), llm.User("Why is the sky blue?")},
		Tools:    []llm.Tool{{Name: "lookup", Description: "d", Parameters: map[string]any{"type": "object"}}}})
	if err != nil || resp.InputTokens != 57 || resp.Provider != "gemini" {
		t.Fatalf("%v %+v", err, resp)
	}
	r := f.last(t)
	if !strings.HasSuffix(r.Path, "/models/gemini-2.5-flash:countTokens") || r.Body["contents"] == nil {
		t.Fatalf("request %s %v", r.Path, r.Body)
	}
	if !c.Supports("gemini-2.5-flash", llm.CapCountTokens) {
		t.Fatal("gemini must support CountTokens")
	}
}
