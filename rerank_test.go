package llm_test

import (
	"context"
	"errors"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/llmtest"
)

func TestRerankAndCountTokens(t *testing.T) {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake")}})
	ctx := context.Background()
	docs := []string{"cats sleep a lot", "refund policy for orders", "how to request a refund for an order"}
	resp, err := c.Rerank(ctx, llm.RerankReq{Model: "rr", Query: "refund order", Documents: docs, TopN: 2, ReturnDocuments: true})
	if err != nil || resp.Provider != "fake" || len(resp.Results) != 2 {
		t.Fatalf("%v %+v", err, resp)
	}
	if resp.Results[0].Document != docs[resp.Results[0].Index] || resp.Results[0].Score < resp.Results[1].Score {
		t.Fatalf("order %+v", resp.Results)
	}
	if resp.Results[0].Index == 0 {
		t.Fatalf("the unrelated document must not win: %+v", resp.Results)
	}
	n, err := c.CountTokens(ctx, llm.CountTokensReq{Model: "m", Messages: []llm.Message{llm.User("12345678")}})
	if err != nil || n.InputTokens != 6 || n.Provider != "fake" {
		t.Fatalf("%v %+v", err, n)
	}
	if !c.Supports("x", llm.CapRerank) || !c.Supports("x", llm.CapCountTokens) {
		t.Fatal("fake supports both")
	}
	for _, err := range []error{
		func() error { _, err := c.Rerank(ctx, llm.RerankReq{Model: "rr", Documents: docs}); return err }(),
		func() error { _, err := c.Rerank(ctx, llm.RerankReq{Model: "rr", Query: "q"}); return err }(),
		func() error { _, err := c.Rerank(ctx, llm.RerankReq{Query: "q", Documents: docs}); return err }(),
		func() error {
			_, err := c.Rerank(ctx, llm.RerankReq{Model: "rr", Query: "q", Documents: docs, TopN: -1})
			return err
		}(),
		func() error { _, err := c.CountTokens(ctx, llm.CountTokensReq{Model: "m"}); return err }(),
		func() error {
			_, err := c.CountTokens(ctx, llm.CountTokensReq{Messages: []llm.Message{llm.User("x")}})
			return err
		}(),
	} {
		if !errors.Is(err, llm.ErrInvalidRequest) {
			t.Fatalf("want invalid request, got %v", err)
		}
	}
	empty, _ := llm.New(llm.Config{Providers: []llm.Provider{noCaps{}}, Default: "noCaps"})
	if _, err := empty.Rerank(ctx, llm.RerankReq{Model: "x", Query: "q", Documents: docs}); !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("rerank on a chat-less provider: %v", err)
	}
}

type noCaps struct{}

func (noCaps) Name() string { return "noCaps" }
