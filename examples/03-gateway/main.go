// All traffic through an AI gateway (Higress shown): one base URL and key,
// the gateway routes on the X-Higress-LLM-Model header that HigressHeaders
// adds to every request, batch and file calls included. Native protocols
// (Gemini image models) go through the same gateway with a provider header.
//
//	LLM_GATEWAY_URL=https://ai-gateway.example.com LLM_GATEWAY_KEY=... go run ./03-gateway
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
	"github.com/andywang2011/go-llm/openaicompat"
)

func main() {
	base, key := os.Getenv("LLM_GATEWAY_URL"), os.Getenv("LLM_GATEWAY_KEY")

	// OpenAI-compatible entry: every vendor the gateway knows, by model name.
	gw, err := openaicompat.New(openaicompat.Config{
		Name:       "gateway",
		BaseURL:    base + "/v1",
		APIKey:     key,
		HeaderFunc: llm.HigressHeaders(""),
		Dialect:    openaicompat.Compatible(),
	})
	if err != nil {
		log.Fatal(err)
	}
	// Gemini-native entry for features the compatible protocol lacks (image output).
	gwGemini, err := gemini.New(gemini.Config{
		Name:       "gateway-gemini",
		BaseURL:    base,
		APIKey:     key,
		HeaderFunc: llm.HigressHeaders("gemini"),
	})
	if err != nil {
		log.Fatal(err)
	}

	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{gw, gwGemini},
		Routes:    []llm.Route{{Pattern: "gemini-*-image*", Provider: "gateway-gemini"}},
		Default:   "gateway",
	})
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()

	ctx := context.Background()
	for _, model := range []string{"gpt-4o-mini", "qwen-plus", "gemini-2.5-flash"} {
		resp, err := c.Chat(ctx, llm.ChatReq{Model: model, Messages: []llm.Message{llm.User("ping")}})
		if err != nil {
			log.Printf("%s: %v", model, err)
			continue
		}
		fmt.Println(model, "->", resp.Text())
	}
	img, err := c.GenerateImage(ctx, llm.ImageReq{Model: "gemini-2.5-flash-image", Prompt: "a paper crane"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("image bytes:", len(img.Images[0].Data))
}
