package gemini_test

import (
	"context"
	"net/http"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
)

func TestEmbed(t *testing.T) {
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :batchEmbedContents": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"embeddings": []any{
				map[string]any{"values": []float64{1, 0}}, map[string]any{"values": []float64{0, 1}}}})
		},
	})
	c, _ := newClient(t, f, nil)
	resp, err := c.Embed(context.Background(), llm.EmbedReq{Model: "gemini-embedding-001", Inputs: []string{"a", "b"},
		TaskType: "RETRIEVAL_DOCUMENT", Dimensions: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Vectors) != 2 || resp.Vectors[1][1] != 1 {
		t.Fatalf("resp %+v", resp)
	}
}

func TestEmbedSplitsLargeRequests(t *testing.T) {
	var f *fakeGemini
	f = newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :batchEmbedContents": func(w http.ResponseWriter, _ *http.Request) {
			// The fake has already read and recorded the body.
			requests, _ := f.last(t).Body["requests"].([]any)
			out := make([]any, len(requests))
			for i := range out {
				out[i] = map[string]any{"values": []float64{1}}
			}
			writeJSON(w, 200, map[string]any{"embeddings": out})
		},
	})
	c, _ := newClient(t, f, func(cfg *gemini.Config) { cfg.MaxEmbedInputs = 3 })
	resp, err := c.Embed(context.Background(), llm.EmbedReq{Model: "gemini-embedding-001", Inputs: []string{"a", "b", "c", "d"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Vectors) != 4 {
		t.Fatalf("vectors %d", len(resp.Vectors))
	}
	f.mu.Lock()
	calls := len(f.reqs)
	f.mu.Unlock()
	if calls != 2 {
		t.Fatalf("calls %d", calls)
	}
}
