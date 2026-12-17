// Two-stage retrieval: embeddings find candidates fast, a rerank model puts
// the best ones first. Rerank scores are only comparable inside one response.
//
//	DASHSCOPE_API_KEY=... go run ./32-rerank-search
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"slices"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/qwen"
)

var docs = []string{
	"Refunds are issued to the original payment method within 5 business days.",
	"Our office is closed on public holidays.",
	"To request a refund, open the order page and choose Return an item.",
	"Gift cards cannot be exchanged for cash.",
	"Shipping to the EU takes 3 to 6 days.",
	"Refund requests after 30 days need approval from support.",
	"The mobile app supports dark mode.",
	"Orders can be cancelled before they ship.",
}

func main() {
	p, err := qwen.New(qwen.Config{APIKey: os.Getenv("DASHSCOPE_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}, Default: "qwen"})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	query := "How do I get my money back for an order?"

	// Stage 1: cheap vector search over everything, keep a generous shortlist.
	vecs, err := c.Embed(ctx, llm.EmbedReq{Model: "text-embedding-v4", Inputs: append([]string{query}, docs...)})
	if err != nil {
		log.Fatal(err)
	}
	type hit struct {
		idx   int
		score float64
	}
	var hits []hit
	for i := range docs {
		hits = append(hits, hit{i, llm.CosineSimilarity(vecs.Vectors[0], vecs.Vectors[i+1])})
	}
	slices.SortFunc(hits, func(a, b hit) int {
		if a.score > b.score {
			return -1
		}
		return 1
	})
	var shortlist []string
	for _, h := range hits[:5] {
		shortlist = append(shortlist, docs[h.idx])
	}

	// Stage 2: the rerank model reads the query and each document together.
	resp, err := c.Rerank(ctx, llm.RerankReq{
		Model: "qwen3-rerank", Query: query, Documents: shortlist, TopN: 3, ReturnDocuments: true,
		Instruct: "Given a customer question, retrieve help articles that answer it.",
	})
	if err != nil {
		log.Fatal(err)
	}
	for i, r := range resp.Results {
		fmt.Printf("%d. %.2f  %s\n", i+1, r.Score, r.Document)
	}
	fmt.Println("rerank tokens:", resp.Usage.TotalTokens)
}
