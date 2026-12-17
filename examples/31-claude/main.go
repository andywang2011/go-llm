// Claude: adaptive and budgeted thinking with a tool loop (the signed
// thinking blocks go back unchanged), a PDF parsed into a native JSON Schema
// answer, token counting before the call, and a half-price batch.
//
//	ANTHROPIC_API_KEY=... go run ./31-claude report.pdf
package main

import (
	"bytes"
	"context"
	"fmt"
	"log"
	"os"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/claude"
)

type Report struct {
	Title    string   `json:"title" desc:"Document title"`
	Summary  string   `json:"summary" desc:"Three sentence summary"`
	Topics   []string `json:"topics"`
	Language string   `json:"language" enum:"en,zh,ja,other"`
}

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: 31-claude report.pdf")
	}
	pdf, err := os.ReadFile(os.Args[1])
	if err != nil {
		log.Fatal(err)
	}
	p, err := claude.New(claude.Config{APIKey: os.Getenv("ANTHROPIC_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
		Routes: []llm.Route{{Pattern: "claude-*", Provider: "claude"}}})
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()
	ctx := context.Background()
	const model = "claude-sonnet-4-5"

	// 1. Thinking with a tool loop. Append resp.Message unchanged: it carries
	// the signed thinking blocks Claude needs to see on the next turn.
	req := llm.ChatReq{
		Model:     model,
		MaxTokens: 4000,
		Reasoning: &llm.Reasoning{BudgetTokens: 2000},
		Messages:  []llm.Message{llm.User("What is 17.5% VAT on 240 EUR? Use the calculator.")},
		Tools: []llm.Tool{{Name: "multiply", Description: "Multiply two numbers",
			Parameters: map[string]any{"type": "object",
				"properties": map[string]any{"a": map[string]any{"type": "number"}, "b": map[string]any{"type": "number"}},
				"required":   []string{"a", "b"}}}},
	}
	for range 5 {
		resp, err := c.Chat(ctx, req)
		if err != nil {
			log.Fatal(err)
		}
		req.Messages = append(req.Messages, resp.Message)
		if len(resp.ToolCalls()) == 0 {
			fmt.Println("answer:", resp.Text(), "| reasoning tokens:", resp.Usage.ReasoningTokens)
			break
		}
		for _, call := range resp.ToolCalls() {
			req.Messages = append(req.Messages, llm.ToolResult(call, `{"result": 42}`))
		}
	}

	// 2. PDF to a fixed shape. Claude enforces the schema natively.
	chat := llm.ChatReq{Model: model, MaxTokens: 2000, Messages: []llm.Message{
		llm.UserParts(llm.PDF(pdf, os.Args[1]), llm.Text("Extract the document metadata."))}}
	n, err := c.CountTokens(ctx, llm.CountTokensReq{Model: model, Messages: chat.Messages})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("the PDF prompt costs", n.InputTokens, "input tokens")
	report, resp, err := llm.ChatJSON[Report](ctx, c, chat)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s (%s): %s %v | cached input: %d\n", report.Title, report.Language, report.Summary, report.Topics, resp.Usage.CachedInputTokens)

	// 3. Upload once, ask many times.
	file, err := c.UploadFile(ctx, llm.FileUploadReq{Model: model, Reader: bytes.NewReader(pdf), Filename: os.Args[1], MIMEType: "application/pdf"})
	if err != nil {
		log.Fatal(err)
	}
	defer c.DeleteFile(ctx, llm.FileRef{Model: model, ID: file.ID})
	for _, q := range []string{"Who is the intended reader?", "List any numbers that look wrong."} {
		resp, err := c.Chat(ctx, llm.ChatReq{Model: model, MaxTokens: 500, Messages: []llm.Message{
			llm.UserParts(llm.FileRefPart(file), llm.Text(q))}})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(q, "->", resp.Text())
	}

	// 4. A batch is half price and finishes within 24 hours. Results come in
	// any order: match them by CustomID.
	batch, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: model, Items: []llm.BatchItem{
		{CustomID: "q1", Chat: llm.ChatReq{MaxTokens: 200, Messages: []llm.Message{llm.User("Name a prime above 100.")}}},
		{CustomID: "q2", Chat: llm.ChatReq{MaxTokens: 200, Messages: []llm.Message{llm.User("Name a river in Asia.")}}},
	}})
	if err != nil {
		log.Fatal(err)
	}
	done, err := c.WaitBatch(ctx, batch.Ref(), 30*time.Second)
	if err != nil {
		log.Fatal(err)
	}
	for r, err := range c.BatchResults(ctx, done.Ref()) {
		if err != nil {
			log.Fatal(err)
		}
		if r.Err != nil {
			fmt.Println(r.CustomID, "failed:", r.Err)
			continue
		}
		fmt.Println(r.CustomID, "=", r.Resp.Text())
	}
}
