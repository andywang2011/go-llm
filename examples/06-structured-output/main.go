// Structured output: ask for JSON that matches a schema and decode it into a
// Go struct. DecodeJSON tolerates a Markdown code fence around the JSON.
//
//	DASHSCOPE_API_KEY=... go run ./06-structured-output
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/qwen"
)

type Article struct {
	Title    string   `json:"title"`
	Summary  string   `json:"summary"`
	Tags     []string `json:"tags"`
	Language string   `json:"language"`
}

var articleSchema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"title":    map[string]any{"type": "string"},
		"summary":  map[string]any{"type": "string", "description": "at most 60 words"},
		"tags":     map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "maxItems": 5},
		"language": map[string]any{"type": "string", "enum": []string{"en", "zh", "ja"}},
	},
	"required":             []string{"title", "summary", "tags", "language"},
	"additionalProperties": false,
}

func main() {
	p, err := qwen.New(qwen.Config{APIKey: os.Getenv("DASHSCOPE_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	if err != nil {
		log.Fatal(err)
	}

	resp, err := c.Chat(context.Background(), llm.ChatReq{
		Model: "qwen-plus",
		Messages: []llm.Message{
			llm.System("Extract metadata from the article. Reply with JSON only."),
			llm.User("Tokyo's new waterfront museum opened this week, featuring interactive exhibits on ocean science..."),
		},
		ResponseFormat: llm.JSONSchema("article", articleSchema),
		// Vendors without json_schema support accept llm.JSONObject() plus the
		// schema described in the system prompt.
	})
	if err != nil {
		log.Fatal(err)
	}
	var a Article
	if err := resp.DecodeJSON(&a); err != nil {
		log.Fatalf("model returned invalid JSON: %v\n%s", err, resp.Text())
	}
	fmt.Printf("%+v\n", a)
}
