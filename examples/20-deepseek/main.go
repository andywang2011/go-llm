// DeepSeek: fast answers with thinking off, deep answers with thinking on,
// and a tool loop in thinking mode (the provider sends the reasoning of
// earlier turns back, as DeepSeek requires).
//
//	DEEPSEEK_API_KEY=... go run ./20-deepseek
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

	// 1. Thinking off: cheapest and fastest.
	resp, err := c.Chat(ctx, llm.ChatReq{
		Model:     "deepseek-v4-flash",
		Messages:  []llm.Message{llm.User("Translate to French: good morning")},
		Reasoning: &llm.Reasoning{Effort: llm.EffortNone},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("fast:", resp.Text(), "cached input tokens:", resp.Usage.CachedInputTokens)

	// 2. Thinking on, streamed: reasoning and answer arrive separately.
	fmt.Print("thinking: ")
	var acc llm.StreamAccumulator
	for ev, err := range c.ChatStream(ctx, llm.ChatReq{
		Model:     "deepseek-v4-pro",
		Messages:  []llm.Message{llm.User("Is 1001 a prime number? Answer yes or no with one reason.")},
		Reasoning: &llm.Reasoning{Effort: llm.EffortHigh},
	}) {
		if err != nil {
			log.Fatal(err)
		}
		fmt.Print(ev.ReasoningDelta)
		acc.Add(ev)
	}
	fmt.Println("\nanswer:", acc.Resp().Text())

	// 3. Tool loop in thinking mode.
	req := llm.ChatReq{
		Model:     "deepseek-v4-flash",
		Reasoning: &llm.Reasoning{Effort: llm.EffortLow},
		Messages:  []llm.Message{llm.User("What is 17.5% VAT on 240 EUR? Use the calculator.")},
		Tools: []llm.Tool{{
			Name:        "multiply",
			Description: "Multiply two numbers",
			Parameters: map[string]any{"type": "object",
				"properties": map[string]any{"a": map[string]any{"type": "number"}, "b": map[string]any{"type": "number"}},
				"required":   []string{"a", "b"}},
		}},
	}
	for range 5 {
		resp, err := c.Chat(ctx, req)
		if err != nil {
			log.Fatal(err)
		}
		if len(resp.ToolCalls()) == 0 {
			fmt.Println("tools:", resp.Text())
			return
		}
		req.Messages = append(req.Messages, resp.Message) // carries reasoning_content back
		for _, call := range resp.ToolCalls() {
			var a struct{ A, B float64 }
			_ = call.Decode(&a)
			req.Messages = append(req.Messages, llm.ToolResult(call, fmt.Sprint(a.A*a.B)))
		}
	}
}
