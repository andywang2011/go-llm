// Errors and retries. Client retries 408/409/429/5xx and network errors with
// backoff (honouring Retry-After); everything else returns at once. Every
// vendor error is an *llm.Error that matches the sentinel errors.
//
//	OPENAI_API_KEY=... go run ./14-errors-retry
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

func main() {
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY"), Timeout: 60 * time.Second})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{p},
		Retry: llm.RetryConfig{
			MaxAttempts: 4,                // 1 = no retries
			BaseDelay:   time.Second,      // 1s, 2s, 4s (with jitter)
			MaxDelay:    30 * time.Second, // also caps a server Retry-After
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	// The context bounds the whole call, retries included.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	_, err = c.Chat(ctx, llm.ChatReq{Model: "gpt-4o-mini", Messages: []llm.Message{llm.User("hello")}})
	handle(err)

	// Validation errors never reach the network.
	_, err = c.Chat(ctx, llm.ChatReq{Model: "gpt-4o-mini"})
	handle(err)
}

func handle(err error) {
	switch {
	case err == nil:
		fmt.Println("ok")
	case errors.Is(err, llm.ErrInvalidRequest):
		fmt.Println("fix the request:", err)
	case errors.Is(err, llm.ErrAuth):
		fmt.Println("check the API key:", err)
	case errors.Is(err, llm.ErrRateLimited):
		fmt.Println("still rate limited after retries; queue it for later:", err)
	case errors.Is(err, llm.ErrContextTooLong):
		fmt.Println("shorten or split the input:", err)
	case errors.Is(err, llm.ErrContentFiltered):
		fmt.Println("blocked by the vendor's safety filter:", err)
	case errors.Is(err, llm.ErrUnsupported):
		fmt.Println("this provider cannot do that; route to another model:", err)
	case errors.Is(err, context.DeadlineExceeded):
		fmt.Println("timed out:", err)
	default:
		fmt.Println("other error:", err)
	}
	var e *llm.Error
	if errors.As(err, &e) {
		// Log these fields; RequestID is what vendor support asks for.
		fmt.Printf("  provider=%s model=%s status=%d code=%s request_id=%s\n",
			e.Provider, e.Model, e.StatusCode, e.Code, e.RequestID)
	}
}
