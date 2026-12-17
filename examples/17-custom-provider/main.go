// Add a vendor without changing go-llm: implement llm.Provider plus the
// capability interfaces it supports. Two common cases:
//
//   - an OpenAI-compatible vendor: reuse the openai provider with a dialect
//     (no new code, see newCompatible);
//
//   - a vendor with its own protocol: write a small provider (EchoProvider
//     stands in for an HTTP client here).
//
//     go run ./17-custom-provider
package main

import (
	"context"
	"fmt"
	"iter"
	"log"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openaicompat"
)

// newCompatible registers an OpenAI-compatible vendor (Moonshot, Zhipu,
// vLLM, Ollama ...): only the name, base URL, key and dialect differ.
func newCompatible(name, baseURL, key string) (*openaicompat.Provider, error) {
	d := openaicompat.Compatible()
	// Adjust when the vendor names fields differently, for example its
	// thinking switch (see deepseek.Dialect for a complete case):
	d.Reasoning = func(r llm.Reasoning) map[string]any {
		return map[string]any{"enable_thinking": r.Effort != "none"}
	}
	return openaicompat.New(openaicompat.Config{Name: name, BaseURL: baseURL, APIKey: key, Dialect: d})
}

// EchoProvider is a minimal custom provider with chat and streaming.
type EchoProvider struct{}

var _ llm.ChatProvider = EchoProvider{}

func (EchoProvider) Name() string { return "echo" }

func (EchoProvider) Chat(_ context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	last := req.Messages[len(req.Messages)-1].Text()
	text := strings.ToUpper(last)
	return &llm.ChatResp{
		Model:        req.Model,
		Message:      llm.Assistant(text),
		FinishReason: llm.FinishStop,
		Usage:        llm.Usage{InputTokens: int64(len(strings.Fields(last))), OutputTokens: int64(len(strings.Fields(text)))},
	}, nil
}

func (p EchoProvider) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	return func(yield func(*llm.StreamEvent, error) bool) {
		resp, err := p.Chat(ctx, req)
		if err != nil {
			yield(nil, err)
			return
		}
		for _, w := range strings.SplitAfter(resp.Text(), " ") {
			if !yield(&llm.StreamEvent{TextDelta: w}, nil) {
				return
			}
		}
		yield(&llm.StreamEvent{FinishReason: llm.FinishStop, Usage: &resp.Usage}, nil)
	}
}

func main() {
	moonshot, err := newCompatible("moonshot", "https://api.moonshot.ai/v1", "sk-placeholder")
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{moonshot, EchoProvider{}},
		Routes:    []llm.Route{{Pattern: "kimi-*", Provider: "moonshot"}, {Pattern: "echo-*", Provider: "echo"}},
	})
	if err != nil {
		log.Fatal(err)
	}
	resp, err := c.Chat(context.Background(), llm.ChatReq{Model: "echo-1", Messages: []llm.Message{llm.User("hello custom provider")}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Text())
	fmt.Println("echo embeds?", c.Supports("echo-1", llm.CapEmbed)) // false: calls return llm.ErrUnsupported
}
