// Parse many PDFs with a batch job at about half the price of live calls.
// The flow is split the way a service runs it: "submit" creates the batch
// and prints its reference (store it with your task row), "poll" checks it
// from a cron job and writes each result when done.
//
//	OPENAI_API_KEY=... go run ./10-batch-pdf-parse submit a.pdf b.pdf
//	OPENAI_API_KEY=... go run ./10-batch-pdf-parse poll batch_abc123
//
// The same code runs on Qwen (qwen-plus, DashScope batch) or Gemini by
// registering that provider and changing the model.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

const model = "gpt-4o-mini"

type Invoice struct {
	Vendor string  `json:"vendor"`
	Date   string  `json:"date"`
	Total  float64 `json:"total"`
}

var schema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"vendor": map[string]any{"type": "string"},
		"date":   map[string]any{"type": "string", "description": "YYYY-MM-DD"},
		"total":  map[string]any{"type": "number"},
	},
	"required":             []string{"vendor", "date", "total"},
	"additionalProperties": false,
}

func main() {
	if len(os.Args) < 3 {
		log.Fatal("usage: submit <pdf>... | poll <batch-id>")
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
	switch os.Args[1] {
	case "submit":
		submit(ctx, c, os.Args[2:])
	case "poll":
		poll(ctx, c, os.Args[2])
	}
}

func submit(ctx context.Context, c llm.Client, paths []string) {
	items := make([]llm.BatchItem, 0, len(paths))
	for _, path := range paths {
		pdf, err := os.ReadFile(path)
		if err != nil {
			log.Fatal(err)
		}
		items = append(items, llm.BatchItem{
			CustomID: filepath.Base(path), // your own key: a row id works well
			Chat: llm.ChatReq{
				Messages: []llm.Message{
					llm.System("Extract invoice fields."),
					llm.UserParts(llm.PDF(pdf, filepath.Base(path)), llm.Text("Return the vendor, date and total.")),
				},
				ResponseFormat: llm.JSONSchema("invoice", schema),
			},
		})
	}
	b, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: model, Items: items, Metadata: map[string]string{"job": "invoice-parse"}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("submitted %s (%d items, status %s)\n", b.ID, b.Total, b.Status)
}

func poll(ctx context.Context, c llm.Client, id string) {
	ref := llm.BatchRef{Model: model, ID: id}
	b, err := c.GetBatch(ctx, ref)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s: %s, %d/%d done, %d failed\n", b.ID, b.Status, b.Completed, b.Total, b.Failed)
	if !b.Status.Done() {
		return // try again on the next cron tick
	}
	for r, err := range c.BatchResults(ctx, ref) {
		if err != nil {
			log.Fatal(err) // reading the result file failed; safe to retry the poll
		}
		if r.Err != nil {
			fmt.Printf("%s: failed: %v\n", r.CustomID, r.Err)
			continue
		}
		var inv Invoice
		if err := r.Resp.DecodeJSON(&inv); err != nil {
			fmt.Printf("%s: bad JSON: %v\n", r.CustomID, err)
			continue
		}
		out, _ := json.Marshal(inv)
		fmt.Printf("%s: %s\n", r.CustomID, out)
	}
}
