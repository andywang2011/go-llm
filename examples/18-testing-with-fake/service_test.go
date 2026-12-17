package main

import (
	"context"
	"errors"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/llmtest"
)

func newSummarizer(t *testing.T, fake *llmtest.Fake) *Summarizer {
	t.Helper()
	c, err := llm.New(llm.Config{Providers: []llm.Provider{fake}, Retry: llm.RetryConfig{MaxAttempts: 1}})
	if err != nil {
		t.Fatal(err)
	}
	return &Summarizer{LLM: c, Model: "any-model"}
}

func TestSummarize(t *testing.T) {
	fake := llmtest.New("fake").ReplyText(`{"headline":"Rates held","bullets":["no change","next review in March"]}`)
	s := newSummarizer(t, fake)

	got, err := s.Summarize(context.Background(), "The central bank kept rates unchanged...")
	if err != nil {
		t.Fatal(err)
	}
	if got.Headline != "Rates held" || len(got.Bullets) != 2 {
		t.Fatalf("got %+v", got)
	}
	// Assert on what was sent.
	req := fake.ChatRequests()[0]
	if req.ResponseFormat == nil || req.Messages[1].Text() != "The central bank kept rates unchanged..." {
		t.Fatalf("request %+v", req)
	}
}

func TestSummarizeVendorError(t *testing.T) {
	fake := llmtest.New("fake").Fail(&llm.Error{Provider: "fake", StatusCode: 429, Message: "slow down"})
	_, err := newSummarizer(t, fake).Summarize(context.Background(), "x")
	if !errors.Is(err, llm.ErrRateLimited) {
		t.Fatalf("err %v", err)
	}
}

func TestSummarizeBadJSON(t *testing.T) {
	fake := llmtest.New("fake").ReplyText("Sorry, I cannot help.")
	if _, err := newSummarizer(t, fake).Summarize(context.Background(), "x"); err == nil {
		t.Fatal("want a decode error")
	}
}

func TestSummarizeDynamic(t *testing.T) {
	fake := llmtest.New("fake")
	// ChatFunc computes replies from the request instead of a queue.
	fake.ChatFunc = func(_ context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
		return &llm.ChatResp{Message: llm.Assistant(`{"headline":"` + req.Model + `","bullets":[]}`)}, nil
	}
	got, err := newSummarizer(t, fake).Summarize(context.Background(), "x")
	if err != nil || got.Headline != "any-model" {
		t.Fatalf("%v %+v", err, got)
	}
}
