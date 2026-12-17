// One struct, every vendor: the same llm.ChatJSON call returns the same Go
// type from OpenAI (JSON Schema, strict), Gemini (responseJsonSchema), Qwen
// (JSON Schema on qwen-plus / qwen-max) and DeepSeek (JSON mode with the
// schema in the prompt, done by the provider).
//
//	OPENAI_API_KEY=... GEMINI_API_KEY=... DASHSCOPE_API_KEY=... DEEPSEEK_API_KEY=... go run ./25-json-every-vendor
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
	"github.com/andywang2011/go-llm/gemini"
	"github.com/andywang2011/go-llm/openai"
	"github.com/andywang2011/go-llm/qwen"
)

type Event struct {
	Name      string   `json:"name"`
	Date      string   `json:"date" desc:"YYYY-MM-DD"`
	City      string   `json:"city"`
	Attendees []string `json:"attendees"`
	Online    bool     `json:"online"`
}

const text = "Reminder: the Q3 planning offsite is on 2026-09-14 in Lisbon. Maria, Kenji and Ahmed will attend in person."

func main() {
	oa, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	must(err)
	gm, err := gemini.New(gemini.Config{APIKey: os.Getenv("GEMINI_API_KEY")})
	must(err)
	qw, err := qwen.New(qwen.Config{APIKey: os.Getenv("DASHSCOPE_API_KEY")})
	must(err)
	ds, err := deepseek.New(deepseek.Config{APIKey: os.Getenv("DEEPSEEK_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{oa, gm, qw, ds},
		Routes: []llm.Route{
			{Pattern: "gemini-*", Provider: "gemini"},
			{Pattern: "qwen*", Provider: "qwen"},
			{Pattern: "deepseek-*", Provider: "deepseek"},
		},
		Default: "openai",
	})
	must(err)

	for _, model := range []string{"gpt-4o-mini", "gemini-2.5-flash", "qwen-plus", "deepseek-v4-flash"} {
		start := time.Now()
		ev, resp, err := llm.ChatJSON[Event](context.Background(), c, llm.ChatReq{
			Model:     model,
			Messages:  []llm.Message{llm.System("Extract the event."), llm.User(text)},
			Reasoning: &llm.Reasoning{Effort: llm.EffortNone},
		})
		if err != nil {
			log.Printf("%s: %v", model, err)
			continue
		}
		fmt.Printf("%-18s %4dms %d tokens  %+v\n", model, time.Since(start).Milliseconds(), resp.Usage.TotalTokens, *ev)
	}
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
