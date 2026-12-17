// Escape hatches for features the unified API does not cover:
//
//  1. Extra: vendor fields merged into the request body.
//
//  2. SDK(): the official SDK client, already configured (base URL, key,
//     HTTP client), for whole APIs go-llm does not wrap.
//
//  3. ChatResp.Raw: the vendor's original response.
//
//     OPENAI_API_KEY=... GEMINI_API_KEY=... go run ./16-native-sdk
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"

	sdk "github.com/openai/openai-go/v4"
	"google.golang.org/genai"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
	"github.com/andywang2011/go-llm/openai"
)

func main() {
	oa, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	must(err)
	gm, err := gemini.New(gemini.Config{APIKey: os.Getenv("GEMINI_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{oa, gm},
		Routes:    []llm.Route{{Pattern: "gemini-*", Provider: "gemini"}},
		Default:   "openai",
	})
	must(err)
	ctx := context.Background()

	// 1. Extra fields: OpenAI predicted outputs / service tier, Gemini cached content, ...
	resp, err := c.Chat(ctx, llm.ChatReq{
		Model:    "gpt-4o-mini",
		Messages: []llm.Message{llm.User("hi")},
		Extra:    map[string]any{"service_tier": "flex", "store": false},
	})
	must(err)
	fmt.Println(resp.Text())

	// 3. Raw response, for fields go-llm does not map.
	var raw struct {
		SystemFingerprint string `json:"system_fingerprint"`
	}
	if err := json.Unmarshal(resp.Raw, &raw); err == nil {
		fmt.Println("system fingerprint:", raw.SystemFingerprint)
	}

	// 2a. OpenAI SDK services: list stored files with the openai-go API.
	page, err := oa.SDK().Files.List(ctx, sdk.FileListParams{}, oa.RequestOptions("", nil)...)
	must(err)
	for _, f := range page.Data {
		fmt.Println("file:", f.ID, f.Filename)
	}

	// 2b. Gemini: count tokens with the genai client.
	n, err := gm.SDK().Models.CountTokens(ctx, "gemini-2.5-flash",
		genai.Text("How many tokens is this?"), &genai.CountTokensConfig{HTTPOptions: gm.HTTPOptions("gemini-2.5-flash", nil)})
	must(err)
	fmt.Println("tokens:", n.TotalTokens)
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
