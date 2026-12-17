// Structured output, three ways:
//
//  1. From a Go struct: llm.ChatJSON[T] builds the JSON Schema from T
//     (json, desc and enum tags) and decodes the answer into T. Start here.
//
//  2. A hand-written schema with llm.JSONSchema, when the schema comes from
//     configuration or another system.
//
//  3. JSON mode (llm.JSONObject) with the shape described in the prompt, for
//     models without JSON Schema support.
//
//     OPENAI_API_KEY=... go run ./06-structured-output
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

// Article is the answer shape. The model sees the json names, the desc text
// and the enum values; every field is required, a pointer may be null.
type Article struct {
	Title    string   `json:"title" desc:"at most 12 words"`
	Summary  string   `json:"summary" desc:"at most 60 words"`
	Tags     []string `json:"tags" desc:"3 to 5 lowercase keywords"`
	Language string   `json:"language" enum:"en,zh,ja"`
	Author   *string  `json:"author" desc:"null when the text does not name one"`
}

const text = "Tokyo's new waterfront museum opened this week, featuring interactive exhibits on ocean science. " +
	"Curator Aiko Tanaka says the goal is to make marine research tangible for children."

func main() {
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	must(err)
	ctx := context.Background()
	msgs := []llm.Message{llm.System("Extract article metadata."), llm.User(text)}

	// 1. Go struct -> schema -> typed result.
	a, resp, err := llm.ChatJSON[Article](ctx, c, llm.ChatReq{Model: "gpt-4o-mini", Messages: msgs})
	if err != nil {
		if resp != nil {
			log.Printf("raw answer: %s", resp.Text()) // keep the text for debugging
		}
		log.Fatal(err)
	}
	fmt.Printf("1. %+v author=%v\n", *a, deref(a.Author))

	// 2. Hand-written schema (same result type).
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"title":   map[string]any{"type": "string"},
			"summary": map[string]any{"type": "string"},
			"tags":    map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
		},
		"required":             []string{"title", "summary", "tags"},
		"additionalProperties": false,
	}
	resp, err = c.Chat(ctx, llm.ChatReq{Model: "gpt-4o-mini", Messages: msgs, ResponseFormat: llm.JSONSchema("article", schema)})
	must(err)
	var b Article
	must(resp.DecodeJSON(&b))
	fmt.Printf("2. %s | %v\n", b.Title, b.Tags)

	// 3. JSON mode: valid JSON guaranteed, shape only as good as the prompt.
	resp, err = c.Chat(ctx, llm.ChatReq{
		Model: "gpt-4o-mini",
		Messages: []llm.Message{
			llm.System(`Extract metadata. Reply with JSON: {"title": string, "tags": [string]}`),
			llm.User(text),
		},
		ResponseFormat: llm.JSONObject(),
	})
	must(err)
	var m map[string]any
	must(resp.DecodeJSON(&m))
	fmt.Printf("3. %v\n", m)
}

func deref(s *string) string {
	if s == nil {
		return "<null>"
	}
	return *s
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
