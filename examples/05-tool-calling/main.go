// A complete tool-calling loop: the model asks for tools, the program runs
// them and sends results back until the model answers. The same code works
// for OpenAI, Gemini and Qwen; swap the model name.
//
//	OPENAI_API_KEY=... go run ./05-tool-calling
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

var tools = []llm.Tool{
	{
		Name:        "get_order",
		Description: "Look up an order by id",
		Parameters: map[string]any{
			"type":       "object",
			"properties": map[string]any{"order_id": map[string]any{"type": "string"}},
			"required":   []string{"order_id"},
		},
	},
	{
		Name:        "refund",
		Description: "Refund an order; amount in cents",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"order_id": map[string]any{"type": "string"},
				"amount":   map[string]any{"type": "integer"},
			},
			"required": []string{"order_id", "amount"},
		},
	},
}

// run executes one tool call and returns its JSON result.
func run(call llm.ToolCall) string {
	switch call.Name {
	case "get_order":
		var a struct {
			OrderID string `json:"order_id"`
		}
		if err := call.Decode(&a); err != nil {
			return `{"error":"bad arguments"}`
		}
		b, _ := json.Marshal(map[string]any{"order_id": a.OrderID, "status": "delivered", "total": 4599})
		return string(b)
	case "refund":
		var a struct {
			OrderID string `json:"order_id"`
			Amount  int    `json:"amount"`
		}
		_ = call.Decode(&a)
		return fmt.Sprintf(`{"refunded":%d,"order_id":%q}`, a.Amount, a.OrderID)
	}
	return `{"error":"unknown tool"}`
}

func main() {
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()

	req := llm.ChatReq{
		Model: "gpt-4o-mini",
		Tools: tools,
		Messages: []llm.Message{
			llm.System("You are a support agent. Use tools; never invent order data."),
			llm.User("Order A-1001 arrived broken, please refund it in full."),
		},
	}
	for turn := 0; turn < 8; turn++ {
		resp, err := c.Chat(ctx, req)
		if err != nil {
			log.Fatal(err)
		}
		if len(resp.ToolCalls()) == 0 {
			fmt.Println("assistant:", resp.Text())
			return
		}
		// Append the assistant turn unchanged: some vendors (Gemini) sign it.
		req.Messages = append(req.Messages, resp.Message)
		for _, call := range resp.ToolCalls() {
			result := run(call)
			fmt.Printf("tool %s(%s) -> %s\n", call.Name, call.Arguments, result)
			req.Messages = append(req.Messages, llm.ToolResult(call, result))
		}
	}
	log.Fatal("too many tool turns")
}
