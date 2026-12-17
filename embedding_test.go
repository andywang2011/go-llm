package llm_test

import (
	"context"
	"errors"
	"testing"

	llm "github.com/andywang2011/go-llm"
)

func TestEmbedInChunks(t *testing.T) {
	var sizes []int
	fn := func(_ context.Context, r llm.EmbedReq) (*llm.EmbedResp, error) {
		sizes = append(sizes, len(r.Inputs))
		out := &llm.EmbedResp{Model: r.Model, Provider: "p", Usage: llm.Usage{InputTokens: int64(len(r.Inputs))}}
		for range r.Inputs {
			out.Vectors = append(out.Vectors, []float32{float32(len(sizes))})
		}
		return out, nil
	}
	resp, err := llm.EmbedInChunks(context.Background(), llm.EmbedReq{Model: "m", Inputs: make([]string, 7)}, 3, fn)
	if err != nil {
		t.Fatal(err)
	}
	if len(sizes) != 3 || sizes[2] != 1 || len(resp.Vectors) != 7 || resp.Vectors[6][0] != 3 || resp.Usage.InputTokens != 7 {
		t.Fatalf("sizes %v resp %+v", sizes, resp)
	}

	short := func(_ context.Context, r llm.EmbedReq) (*llm.EmbedResp, error) {
		return &llm.EmbedResp{Vectors: [][]float32{{1}}}, nil
	}
	if _, err := llm.EmbedInChunks(context.Background(), llm.EmbedReq{Inputs: make([]string, 4)}, 2, short); err == nil {
		t.Fatal("a short chunk must fail")
	}
	boom := errors.New("boom")
	fail := func(context.Context, llm.EmbedReq) (*llm.EmbedResp, error) { return nil, boom }
	if _, err := llm.EmbedInChunks(context.Background(), llm.EmbedReq{Inputs: make([]string, 4)}, 2, fail); !errors.Is(err, boom) {
		t.Fatalf("err %v", err)
	}
}
