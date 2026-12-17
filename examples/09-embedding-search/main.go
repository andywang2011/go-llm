// Semantic search: embed documents in chunks, embed the query, rank by
// cosine similarity. In production store the vectors in a vector database.
//
//	OPENAI_API_KEY=... go run ./09-embedding-search "how do refunds work"
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"sort"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

var docs = []string{
	"Refunds are issued to the original payment method within 5 business days.",
	"Our office is closed on public holidays.",
	"Orders over $50 ship free within the continental US.",
	"Damaged items can be returned for a full refund within 30 days.",
	"Gift cards cannot be exchanged for cash.",
}

func main() {
	query := "how do refunds work"
	if len(os.Args) > 1 {
		query = os.Args[1]
	}
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	const model = "text-embedding-3-small"

	// Vendors cap inputs per call (OpenAI 2048, Gemini 100, Qwen 10): chunk.
	var vectors [][]float32
	for _, part := range llm.Chunk(docs, 10) {
		resp, err := c.Embed(ctx, llm.EmbedReq{Model: model, Inputs: part, Dimensions: 512})
		if err != nil {
			log.Fatal(err)
		}
		vectors = append(vectors, resp.Vectors...)
	}
	q, err := c.Embed(ctx, llm.EmbedReq{Model: model, Inputs: []string{query}, Dimensions: 512})
	if err != nil {
		log.Fatal(err)
	}

	type hit struct {
		doc   string
		score float64
	}
	hits := make([]hit, len(docs))
	for i, v := range vectors {
		hits[i] = hit{docs[i], llm.CosineSimilarity(q.Vectors[0], v)}
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].score > hits[j].score })
	for _, h := range hits[:3] {
		fmt.Printf("%.3f  %s\n", h.score, h.doc)
	}
}
