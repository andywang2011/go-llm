// Batch version of 23-pdf-to-json: many documents, two requests each (a
// JSON metadata request with a fixed schema and a Markdown report), at batch
// prices. Results come back by CustomID ("<doc>:meta", "<doc>:report") and
// are merged per document. Works the same on OpenAI and Qwen (change the
// provider and model); Gemini batches are inline and smaller.
//
//	OPENAI_API_KEY=... go run ./24-batch-pdf-to-json submit a.pdf b.pdf   # prints the batch id
//	OPENAI_API_KEY=... go run ./24-batch-pdf-to-json poll batch_123
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

const model = "gpt-4o-mini"

type Meta struct {
	Title    string   `json:"title" desc:"at most 15 words"`
	Summary  string   `json:"summary" desc:"at most 80 words"`
	Tags     []string `json:"tags" desc:"1 to 5 tags from the allowed list"`
	Language string   `json:"language" enum:"en,zh,ja,other"`
}

// Document is what the application stores per PDF.
type Document struct {
	Meta     *Meta    `json:"meta,omitempty"`
	Report   string   `json:"report,omitempty"`
	Failures []string `json:"failures,omitempty"`
}

var allowedTags = []string{"Retail", "Consumer insight", "Digital marketing", "Finance", "Technology"}

func main() {
	if len(os.Args) < 3 {
		log.Fatal("usage: submit <pdf>... | poll <batch-id>")
	}
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	must(err)
	ctx := context.Background()
	if os.Args[1] == "submit" {
		submit(ctx, c, os.Args[2:])
		return
	}
	poll(ctx, c, os.Args[2])
}

func submit(ctx context.Context, c llm.Client, paths []string) {
	schema, err := llm.SchemaFor[Meta]()
	must(err)
	must(llm.SchemaSetEnum(schema, "tags", allowedTags))
	meta := llm.JSONSchema("meta", schema)

	var items []llm.BatchItem
	for _, path := range paths {
		pdf, err := os.ReadFile(path)
		must(err)
		id := strings.TrimSuffix(filepath.Base(path), ".pdf")
		doc := llm.PDF(pdf, filepath.Base(path))
		items = append(items,
			llm.BatchItem{CustomID: id + ":meta", Chat: llm.ChatReq{
				Messages: []llm.Message{
					llm.System("Read the document and fill in every field. Allowed tags: " + strings.Join(allowedTags, ", ")),
					llm.UserParts(doc),
				},
				ResponseFormat: meta,
				MaxTokens:      1000,
			}},
			llm.BatchItem{CustomID: id + ":report", Chat: llm.ChatReq{
				Messages: []llm.Message{
					llm.System("Turn the document into a detailed Markdown report. Output Markdown only."),
					llm.UserParts(doc),
				},
				MaxTokens: 16000,
			}},
		)
	}
	// Large jobs: split with llm.Chunk(items, n) and submit several batches.
	b, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: model, Items: items, Metadata: map[string]string{"job": "pdf-to-json"}})
	must(err)
	fmt.Printf("batch %s: %d requests for %d documents\n", b.ID, b.Total, len(paths))
}

func poll(ctx context.Context, c llm.Client, id string) {
	ref := llm.BatchRef{Model: model, ID: id}
	b, err := c.GetBatch(ctx, ref)
	must(err)
	if !b.Status.Done() {
		fmt.Printf("%s: %s (%d/%d)\n", b.ID, b.Status, b.Completed, b.Total)
		return
	}
	docs := map[string]*Document{}
	for r, err := range c.BatchResults(ctx, ref) {
		must(err)
		name, kind, _ := strings.Cut(r.CustomID, ":")
		d := docs[name]
		if d == nil {
			d = &Document{}
			docs[name] = d
		}
		if r.Err != nil {
			d.Failures = append(d.Failures, kind+": "+r.Err.Message)
			continue
		}
		switch kind {
		case "meta":
			var m Meta
			if err := r.Resp.DecodeJSON(&m); err != nil {
				d.Failures = append(d.Failures, "meta: "+err.Error())
				continue
			}
			d.Meta = &m
		case "report":
			d.Report = llm.StripCodeFence(r.Resp.Text())
		}
	}
	for name, d := range docs {
		out, _ := json.MarshalIndent(d, "", "  ")
		fmt.Printf("== %s\n%.600s\n", name, out)
	}
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
