// A fixed-shape answer: the model must return JSON that matches a schema
// built from a Go struct, and the result arrives as that struct. The same code
// runs direct to the vendors or through the company gateway (see
// 36-chat-direct-or-gateway for the two deployments).
//
// llm.ChatJSON[T] does three things: builds the JSON Schema from T (the json,
// desc and enum tags), asks the vendor for schema-constrained output in the
// vendor's own way, and decodes the reply into T. A reply that does not match
// returns an error together with the raw text.
//
//	direct:  OPENAI_API_KEY=... go run ./37-json-schema-direct-or-gateway
//	gateway: LLM_MODE=gateway LLM_GATEWAY_URL=https://llm.example.com LLM_GATEWAY_KEY=... go run ./37-json-schema-direct-or-gateway
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

// Ticket is the fixed answer shape. Every field is required; a pointer field
// may be null. The model sees the json names, the desc text and the enum
// values.
type Ticket struct {
	Category string   `json:"category" enum:"billing,bug,feature,other"`
	Priority string   `json:"priority" enum:"low,medium,high"`
	Summary  string   `json:"summary" desc:"one sentence, at most 20 words"`
	Tags     []string `json:"tags" desc:"1 to 4 lowercase keywords"`
	Customer *string  `json:"customer" desc:"the customer's name, null when not stated"`
}

func newClient() (llm.Client, error) {
	cfg := openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")}
	if os.Getenv("LLM_MODE") == "gateway" {
		cfg = openai.Config{
			BaseURL:    os.Getenv("LLM_GATEWAY_URL") + "/v1",
			APIKey:     os.Getenv("LLM_GATEWAY_KEY"),
			HeaderFunc: llm.HigressHeaders("openai"),
		}
	}
	p, err := openai.New(cfg)
	if err != nil {
		return nil, err
	}
	return llm.New(llm.Config{Providers: []llm.Provider{p}})
}

func main() {
	c, err := newClient()
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()

	// ---- business code: identical in both deployments ----
	t, resp, err := llm.ChatJSON[Ticket](context.Background(), c, llm.ChatReq{
		Model: "gpt-4o-mini",
		Messages: []llm.Message{
			llm.System("Classify the support message."),
			llm.User("Hi, this is Maria Lopez. I was charged twice for my March invoice and need a refund today."),
		},
	})
	if err != nil {
		if resp != nil {
			log.Printf("raw answer: %s", resp.Text()) // the text that failed to decode
		}
		log.Fatal(err)
	}
	customer := "<null>"
	if t.Customer != nil {
		customer = *t.Customer
	}
	fmt.Printf("category=%s priority=%s tags=%v customer=%s\nsummary: %s\n", t.Category, t.Priority, t.Tags, customer, t.Summary)
}
