// Quickstart: one provider, one question.
//
//	OPENAI_API_KEY=sk-... go run ./01-quickstart
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

func main() {
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()

	resp, err := c.Chat(context.Background(), llm.ChatReq{
		Model: "gpt-4o-mini",
		Messages: []llm.Message{
			llm.System("You are concise."),
			llm.User("Explain batch APIs in one sentence."),
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Text())
	fmt.Printf("tokens: in=%d out=%d\n", resp.Usage.InputTokens, resp.Usage.OutputTokens)
}
