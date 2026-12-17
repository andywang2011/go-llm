// Count tokens before calling: keep a chat history inside a budget by
// dropping the oldest turns, without generating anything.
//
//	ANTHROPIC_API_KEY=... go run ./34-count-tokens
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/claude"
)

const (
	model  = "claude-sonnet-4-5"
	budget = 1500
)

// fit drops the oldest user and assistant turns until the history fits.
func fit(ctx context.Context, c llm.Client, history []llm.Message) ([]llm.Message, int64, error) {
	for {
		n, err := c.CountTokens(ctx, llm.CountTokensReq{Model: model, Messages: history})
		if err != nil {
			return nil, 0, err
		}
		if n.InputTokens <= budget || len(history) <= 1 {
			return history, n.InputTokens, nil
		}
		history = history[2:] // one user turn and its answer
	}
}

func main() {
	p, err := claude.New(claude.Config{APIKey: os.Getenv("ANTHROPIC_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}, Default: "claude"})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()

	var history []llm.Message
	for i := range 40 {
		history = append(history,
			llm.User(fmt.Sprintf("Question %d: %s", i, strings.Repeat("tell me about rivers and mountains ", 8))),
			llm.Assistant(fmt.Sprintf("Answer %d: %s", i, strings.Repeat("rivers carve valleys and mountains rise slowly ", 8))))
	}
	history = append(history, llm.User("Summarize our conversation in one line."))

	kept, tokens, err := fit(ctx, c, history)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("kept %d of %d messages, %d tokens\n", len(kept), len(history), tokens)
	resp, err := c.Chat(ctx, llm.ChatReq{Model: model, MaxTokens: 200, Messages: kept})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Text())
}
