// Metrics, logs and billing in one place: the Observer sees every finished
// call (op, provider, resolved model, attempts, latency, token usage, error)
// but never prompt or completion text.
//
//	OPENAI_API_KEY=... go run ./15-observer-usage
package main

import (
	"context"
	"log"
	"log/slog"
	"os"
	"sync"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

// Ledger sums usage per model, for example to bill a tenant.
type Ledger struct {
	mu    sync.Mutex
	usage map[string]llm.Usage
}

func (l *Ledger) OnCall(_ context.Context, info llm.CallInfo) {
	slog.Info("llm call",
		"op", info.Op, "provider", info.Provider, "model", info.Model, "alias", info.Alias,
		"attempts", info.Attempts, "ms", info.Duration.Milliseconds(),
		"in", info.Usage.InputTokens, "out", info.Usage.OutputTokens, "err", info.Err)
	l.mu.Lock()
	defer l.mu.Unlock()
	l.usage[info.Model] = l.usage[info.Model].Add(info.Usage)
	// A tenant id or request id can travel in ctx and be read here.
}

func main() {
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	ledger := &Ledger{usage: map[string]llm.Usage{}}
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{p},
		Aliases:   map[string]string{"cheap": "gpt-4o-mini"},
		Observer:  ledger,
	})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	for _, q := range []string{"one", "two", "three"} {
		if _, err := c.Chat(ctx, llm.ChatReq{Model: "cheap", Messages: []llm.Message{llm.User(q)}}); err != nil {
			log.Print(err)
		}
	}
	// Streams are observed when they end, with the final usage.
	_, _ = llm.CollectStream(c.ChatStream(ctx, llm.ChatReq{Model: "cheap", Messages: []llm.Message{llm.User("four")}}))
	for model, u := range ledger.usage {
		slog.Info("total", "model", model, "in", u.InputTokens, "out", u.OutputTokens, "cached", u.CachedInputTokens)
	}
}
