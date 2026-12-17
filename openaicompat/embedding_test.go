package openaicompat_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openaicompat"
)

func TestEmbedOrdersByIndex(t *testing.T) {
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/embeddings": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"object": "list", "model": "text-embedding-3-small",
				"data": []any{
					map[string]any{"object": "embedding", "index": 1, "embedding": []float64{0, 1}},
					map[string]any{"object": "embedding", "index": 0, "embedding": []float64{1, 0}},
				},
				"usage": map[string]any{"prompt_tokens": 4, "total_tokens": 4}})
		},
	})
	resp, err := newClient(t, newProvider(t, s, nil)).Embed(context.Background(),
		llm.EmbedReq{Model: "text-embedding-3-small", Inputs: []string{"a", "b"}, Dimensions: 2})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Vectors[0][0] != 1 || resp.Vectors[1][1] != 1 || resp.Usage.InputTokens != 4 {
		t.Fatalf("resp %+v", resp)
	}
	body := s.last(t).json(t)
	if body["dimensions"] != float64(2) || body["encoding_format"] != "float" {
		t.Fatalf("body %v", body)
	}
}

// echoEmbeddings answers each input "n" with the vector [n].
func echoEmbeddings(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Input []string `json:"input"`
	}
	raw, _ := io.ReadAll(r.Body)
	_ = json.Unmarshal(raw, &body)
	data := make([]any, len(body.Input))
	for i, in := range body.Input {
		n, _ := strconv.Atoi(in)
		data[i] = map[string]any{"object": "embedding", "index": i, "embedding": []float64{float64(n)}}
	}
	writeJSON(w, 200, map[string]any{"object": "list", "model": "m", "data": data,
		"usage": map[string]any{"prompt_tokens": len(body.Input), "total_tokens": len(body.Input)}})
}

func TestEmbedSplitsLargeRequests(t *testing.T) {
	s := newServer(t, map[string]http.HandlerFunc{"POST /v1/embeddings": echoEmbeddings})
	p := newProvider(t, s, func(c *openaicompat.Config) { c.MaxEmbedInputs = 2 })
	inputs := []string{"0", "1", "2", "3", "4"}
	resp, err := newClient(t, p).Embed(context.Background(), llm.EmbedReq{Model: "m", Inputs: inputs})
	if err != nil {
		t.Fatal(err)
	}
	if len(s.all()) != 3 || len(resp.Vectors) != 5 || resp.Usage.InputTokens != 5 {
		t.Fatalf("calls %d resp %+v", len(s.all()), resp)
	}
	for i, v := range resp.Vectors {
		if v[0] != float32(i) {
			t.Fatalf("vector %d = %v", i, v)
		}
	}
}
