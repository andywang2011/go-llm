// Unit-test code that calls a model with llmtest.Fake: no network, no keys,
// scripted replies and recorded requests.
//
//	go test ./18-testing-with-fake
package main

import (
	"context"
	"fmt"

	llm "github.com/andywang2011/go-llm"
)

// Summarizer is application code under test: it depends on llm.Client only.
type Summarizer struct {
	LLM   llm.Client
	Model string
}

// Summary is the structured result the model must return.
type Summary struct {
	Headline string   `json:"headline"`
	Bullets  []string `json:"bullets"`
}

// Summarize asks for a JSON summary and decodes it.
func (s *Summarizer) Summarize(ctx context.Context, text string) (*Summary, error) {
	resp, err := s.LLM.Chat(ctx, llm.ChatReq{
		Model: s.Model,
		Messages: []llm.Message{
			llm.System(`Summarize. Reply as JSON: {"headline": string, "bullets": [string]}`),
			llm.User(text),
		},
		ResponseFormat: llm.JSONObject(),
	})
	if err != nil {
		return nil, fmt.Errorf("summarize: %w", err)
	}
	var out Summary
	if err := resp.DecodeJSON(&out); err != nil {
		return nil, fmt.Errorf("summarize: %w", err)
	}
	return &out, nil
}

func main() {}
