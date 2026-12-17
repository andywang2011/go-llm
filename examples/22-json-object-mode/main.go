// JSON mode for models that have no JSON Schema support (DeepSeek, many
// Qwen models, local models). Two ways:
//
//  1. Let the provider do it: send a JSON Schema as usual. Providers whose
//     dialect is JSONObjectOnly (deepseek; qwen with Config.JSONObjectOnly)
//     switch to JSON mode and put the schema in a system message.
//
//  2. Do it yourself: llm.JSONObject() plus an example of the shape in the
//     prompt, then validate what came back.
//
//     DEEPSEEK_API_KEY=... DASHSCOPE_API_KEY=... go run ./22-json-object-mode
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"slices"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
	"github.com/andywang2011/go-llm/qwen"
)

type Review struct {
	Sentiment string   `json:"sentiment" enum:"positive,neutral,negative"`
	Score     int      `json:"score" desc:"1 (worst) to 5 (best)"`
	Topics    []string `json:"topics" desc:"what the review talks about, e.g. price, delivery"`
}

var reviews = []string{
	"Arrived two days late but the jacket is warm and well made.",
	"Terrible support, nobody answered my emails for a week.",
}

func main() {
	ds, err := deepseek.New(deepseek.Config{APIKey: os.Getenv("DEEPSEEK_API_KEY")})
	must(err)
	// qwen-turbo has JSON mode only: let the provider fall back.
	qw, err := qwen.New(qwen.Config{APIKey: os.Getenv("DASHSCOPE_API_KEY"), JSONObjectOnly: true})
	must(err)
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{ds, qw},
		Routes:    []llm.Route{{Pattern: "deepseek-*", Provider: "deepseek"}, {Pattern: "qwen*", Provider: "qwen"}},
	})
	must(err)
	ctx := context.Background()

	// 1. Same code as for JSON Schema vendors; the provider adapts.
	for _, model := range []string{"deepseek-v4-flash", "qwen-turbo"} {
		for _, text := range reviews {
			r, _, err := llm.ChatJSON[Review](ctx, c, llm.ChatReq{
				Model:     model,
				Messages:  []llm.Message{llm.System("Classify the customer review."), llm.User(text)},
				Reasoning: &llm.Reasoning{Effort: llm.EffortNone}, // structured output works best without thinking
			})
			if err != nil {
				log.Printf("%s: %v", model, err)
				continue
			}
			fmt.Printf("%-18s %-8s %d %v\n", model, r.Sentiment, r.Score, r.Topics)
		}
	}

	// 2. Manual JSON mode: an example object in the prompt, then validation.
	resp, err := c.Chat(ctx, llm.ChatReq{
		Model: "deepseek-v4-flash",
		Messages: []llm.Message{
			llm.System("Classify the customer review. Reply in JSON exactly like this example:\n" +
				`{"sentiment": "negative", "score": 2, "topics": ["support"]}`),
			llm.User(reviews[1]),
		},
		ResponseFormat: llm.JSONObject(),
		Reasoning:      &llm.Reasoning{Effort: llm.EffortNone},
	})
	must(err)
	var r Review
	must(resp.DecodeJSON(&r))
	must(validate(r))
	fmt.Printf("manual: %+v\n", r)
}

// validate checks what JSON mode cannot guarantee.
func validate(r Review) error {
	if !slices.Contains([]string{"positive", "neutral", "negative"}, r.Sentiment) {
		return fmt.Errorf("bad sentiment %q", r.Sentiment)
	}
	if r.Score < 1 || r.Score > 5 {
		return errors.New("score out of range")
	}
	return nil
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
