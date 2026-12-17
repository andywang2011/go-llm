// DeepSeek beyond plain chat: per-request options, log probabilities, web
// search, chat prefix completion, strict tools, fill-in-the-middle, the model
// list and the account balance.
//
//	DEEPSEEK_API_KEY=... go run ./29-deepseek-full
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
)

func main() {
	p, err := deepseek.New(deepseek.Config{APIKey: os.Getenv("DEEPSEEK_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()

	// 1. Account and models: no model call involved.
	bal, err := p.Balance(ctx)
	if err != nil {
		log.Fatal(err)
	}
	for _, b := range bal.BalanceInfos {
		fmt.Println("balance:", b.Currency, b.TotalBalance, "available:", bal.IsAvailable)
	}
	models, err := p.Models(ctx)
	if err != nil {
		log.Fatal(err)
	}
	for _, m := range models {
		fmt.Println("model:", m.ID, "context:", m.ContextWindow, "max output:", m.MaxOutputTokens, "effort:", m.Effort.SupportedLevels)
	}

	// 2. DeepSeek-only options: log probabilities, a title, risk control, a
	// stable end-user id for cache isolation. Details reads the extra fields.
	req := llm.ChatReq{
		Model:       "deepseek-flash",
		Messages:    []llm.Message{llm.User("Name one prime number below 10.")},
		Temperature: llm.Ptr(0.0),
		MaxTokens:   64,
	}
	off := false
	deepseek.ChatOptions{Thinking: &off, Logprobs: true, TopLogprobs: 2, Title: true, SafetyHigh: true, UserID: "user-42"}.Apply(&req)
	resp, err := c.Chat(ctx, req)
	if err != nil {
		log.Fatal(err)
	}
	d, err := deepseek.Details(resp)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("answer:", resp.Text(), "| title:", d.Title)
	if d.Logprobs != nil && len(d.Logprobs.Content) > 0 {
		first := d.Logprobs.Content[0]
		fmt.Printf("first token %q logprob %.3f, %d alternatives\n", first.Token, first.Logprob, len(first.TopLogprobs))
	}

	// 3. Web search and link reading run on the DeepSeek side. Citations come
	// back in Details.Annotations.
	req = llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{llm.User("What changed in the latest Go release?")}}
	deepseek.ChatOptions{WebSearch: true, ReadURL: true}.Apply(&req)
	resp, err = c.Chat(ctx, req)
	if err != nil {
		log.Fatal(err)
	}
	d, _ = deepseek.Details(resp)
	fmt.Println("search answer:", resp.Text(), "| citations:", len(d.Annotations), "| searches:", d.ServerToolUse.ToolSearch)

	// 4. Chat prefix completion (beta): the answer must start with the prefix,
	// here an opening code fence, so no prose comes before the code.
	resp, err = c.Chat(ctx, llm.ChatReq{
		Model: "deepseek-flash",
		Messages: []llm.Message{
			llm.User("Write a Go function that reverses a string."),
			deepseek.Prefix("```go\n"),
		},
		Stop:      []string{"```"},
		Reasoning: &llm.Reasoning{Effort: llm.EffortNone},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("code:\n```go\n" + resp.Text() + "```")

	// 5. Strict tools (beta): arguments always match the schema. The provider
	// switches to the beta endpoint on its own.
	resp, err = c.Chat(ctx, llm.ChatReq{
		Model:      "deepseek-flash",
		Messages:   []llm.Message{llm.User("Book a table for 4 at 19:30.")},
		Reasoning:  &llm.Reasoning{Effort: llm.EffortNone},
		ToolChoice: llm.ToolChoice{Mode: "required"},
		Tools: []llm.Tool{{
			Name: "book_table", Description: "Book a restaurant table", Strict: true,
			Parameters: map[string]any{"type": "object", "additionalProperties": false,
				"properties": map[string]any{"guests": map[string]any{"type": "integer"}, "time": map[string]any{"type": "string"}},
				"required":   []string{"guests", "time"}},
		}},
	})
	if err != nil {
		log.Fatal(err)
	}
	for _, tc := range resp.ToolCalls() {
		fmt.Println("tool call:", tc.Name, tc.Arguments)
	}

	// 6. Fill in the middle (beta): complete the gap between prompt and suffix.
	fim, err := p.Complete(ctx, deepseek.FIMReq{
		Model:       "deepseek-flash",
		Prompt:      "func add(a, b int) int {\n\t",
		Suffix:      "\n}\n",
		MaxTokens:   32,
		Temperature: llm.Ptr(0.0),
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("fim:", fim.Text)
}
