// Several vendors behind one client. Business code names a model (or an
// alias); routes pick the provider.
//
//	OPENAI_API_KEY=... GEMINI_API_KEY=... DASHSCOPE_API_KEY=... DEEPSEEK_API_KEY=... go run ./02-multi-provider
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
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
	ds, err := deepseek.New(deepseek.Config{APIKey: os.Getenv("DEEPSEEK_API_KEY")})
	must(err)
	providers := []llm.Provider{oa, gm, qw, ds}
	routes := []llm.Route{
		{Pattern: "gpt-*", Provider: "openai"},
		{Pattern: "o*", Provider: "openai"},
		{Pattern: "gemini-*", Provider: "gemini"},
		{Pattern: "qwen*", Provider: "qwen"},
		{Pattern: "wan*", Provider: "qwen"},
		{Pattern: "text-embedding-v*", Provider: "qwen"},
		{Pattern: "deepseek-*", Provider: "deepseek"},
	}

	c, err := llm.New(llm.Config{
		Providers: providers,
		Routes:    routes,
		Default:   "openai",
		// Logical names used by business code; change the mapping, not the code.
		Aliases: map[string]string{
			"summary":   "qwen-plus",
			"pdf-parse": "qwen-long",
			"seo":       "gpt-4o-mini",
			"creative":  "gemini-2.5-flash",
			"reasoner":  "deepseek-v4-pro",
		},
	})
	must(err)
	defer c.Close()

	for _, model := range []string{"summary", "seo", "creative", "reasoner"} {
		provider, resolved, _ := c.Resolve(model)
		resp, err := c.Chat(context.Background(), llm.ChatReq{
			Model:    model,
			Messages: []llm.Message{llm.User("Say hello in five words.")},
		})
		if err != nil {
			log.Printf("%s (%s on %s): %v", model, resolved, provider, err)
			continue
		}
		fmt.Printf("%-8s %-18s %-7s %s\n", model, resolved, provider, resp.Text())
	}
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
