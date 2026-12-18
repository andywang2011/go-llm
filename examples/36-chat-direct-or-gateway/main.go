// A plain chat call that runs unchanged in two deployments, chosen by
// configuration only:
//
//   - direct:  each vendor with its own key and its own default address.
//   - gateway: one company AI gateway address and key; the gateway reads the
//     X-Higress-LLM-Provider header (openai, deepseek, ...) to pick the vendor
//     and holds the real vendor keys. Every request also carries the model
//     name, so the gateway can route and bill by it.
//
// The business code below the "business code" line does not know which
// deployment it runs in. It asks for a model by name; Routes decide which
// provider object serves it.
//
//	direct:  OPENAI_API_KEY=... DEEPSEEK_API_KEY=... go run ./36-chat-direct-or-gateway
//	gateway: LLM_MODE=gateway LLM_GATEWAY_URL=https://llm.example.com LLM_GATEWAY_KEY=... go run ./36-chat-direct-or-gateway
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
	"github.com/andywang2011/go-llm/openai"
)

// newClient builds the client for the deployment named by LLM_MODE.
func newClient() (llm.Client, error) {
	var (
		oa  llm.Provider
		ds  llm.Provider
		err error
	)
	if os.Getenv("LLM_MODE") == "gateway" {
		base, key := os.Getenv("LLM_GATEWAY_URL")+"/v1", os.Getenv("LLM_GATEWAY_KEY")
		// The same gateway address and key for every vendor; only the
		// provider header differs. The module of each vendor is still used,
		// so vendor-specific request details keep working over the gateway.
		oa, err = openai.New(openai.Config{
			BaseURL: base, APIKey: key, HeaderFunc: llm.HigressHeaders("openai"),
		})
		if err != nil {
			return nil, err
		}
		ds, err = deepseek.New(deepseek.Config{
			BaseURL: base, APIKey: key, HeaderFunc: llm.HigressHeaders("deepseek"),
		})
	} else {
		oa, err = openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
		if err != nil {
			return nil, err
		}
		ds, err = deepseek.New(deepseek.Config{APIKey: os.Getenv("DEEPSEEK_API_KEY")})
	}
	if err != nil {
		return nil, err
	}
	return llm.New(llm.Config{
		Providers: []llm.Provider{oa, ds},
		Routes: []llm.Route{
			{Pattern: "gpt-*", Provider: "openai"},
			{Pattern: "deepseek-*", Provider: "deepseek"},
		},
	})
}

func main() {
	c, err := newClient()
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()

	// ---- business code: identical in both deployments ----
	for _, model := range []string{"gpt-4o-mini", "deepseek-chat"} {
		resp, err := c.Chat(context.Background(), llm.ChatReq{
			Model: model,
			Messages: []llm.Message{
				llm.System("You are concise."),
				llm.User("Explain what an AI gateway does in one sentence."),
			},
		})
		if err != nil {
			log.Printf("%s: %v", model, err)
			continue
		}
		fmt.Printf("[%s via %s] %s\n", resp.Model, resp.Provider, resp.Text())
	}
}
