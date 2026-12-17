package llm_test

import (
	"context"
	"iter"
	"sync/atomic"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/llmtest"
)

// flaky fails its first n chat calls with err, then answers "ok".
type flaky struct {
	name  string
	n     int32
	err   error
	calls atomic.Int32
}

func (f *flaky) Name() string { return f.name }

func (f *flaky) Chat(_ context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	if f.calls.Add(1) <= f.n {
		return nil, f.err
	}
	return &llm.ChatResp{Model: req.Model, Message: llm.Assistant("ok"), Usage: llm.Usage{TotalTokens: 3}}, nil
}

func (f *flaky) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	return func(yield func(*llm.StreamEvent, error) bool) {
		resp, err := f.Chat(ctx, req)
		if err != nil {
			yield(nil, err)
			return
		}
		yield(&llm.StreamEvent{TextDelta: resp.Text(), Usage: &resp.Usage}, nil)
	}
}

func fastRetry() llm.RetryConfig {
	return llm.RetryConfig{MaxAttempts: 3, BaseDelay: time.Millisecond, MaxDelay: 2 * time.Millisecond}
}

func newClient(t *testing.T, cfg llm.Config) llm.Client {
	t.Helper()
	c, err := llm.New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c
}

func hi(model string) llm.ChatReq {
	return llm.ChatReq{Model: model, Messages: []llm.Message{llm.User("hi")}}
}

var _ llm.Provider = (*llmtest.Fake)(nil)
