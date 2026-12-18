// Failover by configuration, for an application that talks to vendors
// directly. Behind an AI gateway that already fails over, leave Fallbacks out
// and let the gateway do it (see docs/DESIGN.md).
//
// Failover by configuration. The application asks for the logical model
// "smart"; which vendor serves it, and who takes over when that vendor is
// down, is configuration. Switching vendors is an edit of Aliases or
// Fallbacks, not of application code. It works for batches too: the batch is
// created at the first vendor that accepts it, and Batch.Ref() records which
// one, so polling and result reading keep going to that vendor.
//
//	OPENAI_API_KEY=... ANTHROPIC_API_KEY=... go run ./35-failover
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/claude"
	"github.com/andywang2011/go-llm/openai"
)

func main() {
	oa, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	cl, err := claude.New(claude.Config{APIKey: os.Getenv("ANTHROPIC_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{oa, cl},
		Routes: []llm.Route{
			{Pattern: "gpt-*", Provider: "openai"},
			{Pattern: "claude-*", Provider: "claude"},
		},
		// Application code only knows these names. To move "smart" off OpenAI
		// for good, point the alias at a Claude model.
		Aliases: map[string]string{"smart": "gpt-5", "bulk": "gpt-5-mini"},
		// When the primary cannot serve a call (outage, overload, rate limit,
		// exhausted quota, bad key), try these in order.
		Fallbacks: map[string][]string{
			"smart": {"claude-sonnet-5-5"},
			"bulk":  {"claude-haiku-5-5"},
		},
		// After 5 straight failures OpenAI is skipped for 30s, so requests go
		// to the fallback at once instead of retrying a dead vendor.
		Breaker: llm.BreakerConfig{Threshold: 5, Cooldown: 30 * time.Second},
		Observer: llm.ObserverFunc(func(_ context.Context, i llm.CallInfo) {
			if len(i.Failed) > 0 {
				log.Printf("failed over from %v to %s/%s", i.Failed, i.Provider, i.Model)
			}
		}),
	})
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()

	ctx := context.Background()
	resp, err := c.Chat(ctx, llm.ChatReq{Model: "smart", Messages: []llm.Message{llm.User("Say hello.")}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Provider, resp.Model, resp.Text())

	// Batch: keep Batch.Ref() (it names the vendor that accepted the work).
	b, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: "bulk", Items: []llm.BatchItem{
		{CustomID: "1", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("Say hello.")}}},
	}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("batch accepted by", b.Provider, b.Model)
	if _, err := c.WaitBatch(ctx, b.Ref(), time.Minute); err != nil {
		log.Fatal(err)
	}
}
