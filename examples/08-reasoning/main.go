// Thinking models: one Reasoning setting is mapped to each vendor's
// parameter (reasoning_effort, thinkingConfig, enable_thinking). Reasoning
// text, when the vendor returns it, is separate from the answer.
//
//	OPENAI_API_KEY=... GEMINI_API_KEY=... DASHSCOPE_API_KEY=... go run ./08-reasoning
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
	"github.com/andywang2011/go-llm/openai"
	"github.com/andywang2011/go-llm/qwen"
)

func main() {
	oa, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	must(err)
	gm, err := gemini.New(gemini.Config{APIKey: os.Getenv("GEMINI_API_KEY")})
	must(err)
	qw, err := qwen.New(qwen.Config{APIKey: os.Getenv("DASHSCOPE_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{oa, gm, qw},
		Routes: []llm.Route{
			{Pattern: "gemini-*", Provider: "gemini"},
			{Pattern: "qwen*", Provider: "qwen"},
		},
	})
	must(err)

	question := []llm.Message{llm.User("A bat and a ball cost $1.10. The bat costs $1 more than the ball. Ball price?")}
	cases := []struct {
		model     string
		reasoning llm.Reasoning
	}{
		{"o4-mini", llm.Reasoning{Effort: llm.EffortLow}},       // reasoning_effort
		{"gemini-2.5-flash", llm.Reasoning{BudgetTokens: 1024}}, // thinkingBudget + thought summaries
		{"qwen-plus", llm.Reasoning{BudgetTokens: 1024}},        // enable_thinking + thinking_budget
	}
	for _, tc := range cases {
		r := tc.reasoning
		// Qwen returns thinking only when streaming, so stream for all.
		resp, err := llm.CollectStream(c.ChatStream(context.Background(), llm.ChatReq{
			Model: tc.model, Messages: question, Reasoning: &r,
		}))
		if err != nil {
			log.Printf("%s: %v", tc.model, err)
			continue
		}
		fmt.Printf("== %s (reasoning tokens %d)\n", tc.model, resp.Usage.ReasoningTokens)
		if th := resp.Reasoning(); th != "" {
			fmt.Printf("thinking: %.200s...\n", th)
		}
		fmt.Println("answer:", resp.Text())
	}
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
