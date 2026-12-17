package llm_test

import (
	"context"
	"errors"
	"iter"
	"net/http"
	"sync"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
)

var outage = &llm.Error{StatusCode: http.StatusServiceUnavailable, Message: "down"}

func failoverClient(t *testing.T, primary, backup *flaky, mutate func(*llm.Config)) (llm.Client, *[]llm.CallInfo) {
	t.Helper()
	var mu sync.Mutex
	var seen []llm.CallInfo
	cfg := llm.Config{
		Providers: []llm.Provider{primary, backup},
		Routes:    []llm.Route{{Pattern: "gpt-*", Provider: primary.name}, {Pattern: "claude-*", Provider: backup.name}},
		Aliases:   map[string]string{"smart": "gpt-5"},
		Fallbacks: map[string][]string{"gpt-5": {"claude-x"}},
		Retry:     llm.RetryConfig{MaxAttempts: 2, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
		Observer: llm.ObserverFunc(func(_ context.Context, i llm.CallInfo) {
			mu.Lock()
			seen = append(seen, i)
			mu.Unlock()
		}),
	}
	if mutate != nil {
		mutate(&cfg)
	}
	c, err := llm.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return c, &seen
}

func TestFailoverToFallbackModel(t *testing.T) {
	primary := &flaky{name: "openai", n: 100, err: outage}
	backup := &flaky{name: "claude"}
	c, seen := failoverClient(t, primary, backup, nil)
	resp, err := c.Chat(context.Background(), llm.ChatReq{Model: "smart", Messages: []llm.Message{llm.User("hi")}})
	if err != nil || resp.Provider != "claude" || resp.Model != "claude-x" {
		t.Fatalf("%v %+v", err, resp)
	}
	if primary.calls.Load() != 2 || backup.calls.Load() != 1 {
		t.Fatalf("calls primary=%d backup=%d", primary.calls.Load(), backup.calls.Load())
	}
	got := (*seen)[0]
	if got.Provider != "claude" || got.Model != "claude-x" || got.Alias != "smart" || len(got.Failed) != 1 || got.Failed[0] != "openai/gpt-5" {
		t.Fatalf("observed %+v", got)
	}
}

func TestFailoverStopsOnClientErrors(t *testing.T) {
	primary := &flaky{name: "openai", n: 100, err: llm.InvalidRequest("bad")}
	backup := &flaky{name: "claude"}
	c, _ := failoverClient(t, primary, backup, nil)
	_, err := c.Chat(context.Background(), llm.ChatReq{Model: "gpt-5", Messages: []llm.Message{llm.User("hi")}})
	if !errors.Is(err, llm.ErrInvalidRequest) || backup.calls.Load() != 0 {
		t.Fatalf("%v backup=%d", err, backup.calls.Load())
	}
}

func TestFailoverAllFailJoinsErrors(t *testing.T) {
	primary := &flaky{name: "openai", n: 100, err: outage}
	backup := &flaky{name: "claude", n: 100, err: &llm.Error{StatusCode: http.StatusTooManyRequests}}
	c, _ := failoverClient(t, primary, backup, nil)
	_, err := c.Chat(context.Background(), llm.ChatReq{Model: "gpt-5", Messages: []llm.Message{llm.User("hi")}})
	if !errors.Is(err, llm.ErrServer) || !errors.Is(err, llm.ErrRateLimited) {
		t.Fatalf("want both errors, got %v", err)
	}
}

func TestExplicitProviderDisablesFailover(t *testing.T) {
	primary := &flaky{name: "openai", n: 100, err: outage}
	backup := &flaky{name: "claude"}
	c, _ := failoverClient(t, primary, backup, nil)
	_, err := c.Chat(context.Background(), llm.ChatReq{Model: "gpt-5", Provider: "openai", Messages: []llm.Message{llm.User("hi")}})
	if err == nil || backup.calls.Load() != 0 {
		t.Fatalf("%v backup=%d", err, backup.calls.Load())
	}
}

func TestStreamFailsOverBeforeFirstEvent(t *testing.T) {
	primary := &flaky{name: "openai", n: 100, err: outage}
	backup := &flaky{name: "claude"}
	c, _ := failoverClient(t, primary, backup, nil)
	resp, err := llm.CollectStream(c.ChatStream(context.Background(), llm.ChatReq{Model: "gpt-5", Messages: []llm.Message{llm.User("hi")}}))
	if err != nil || resp.Text() != "ok" {
		t.Fatalf("%v %+v", err, resp)
	}
}

func TestBreakerSkipsADeadProvider(t *testing.T) {
	primary := &flaky{name: "openai", n: 1000, err: outage}
	backup := &flaky{name: "claude"}
	c, seen := failoverClient(t, primary, backup, func(cfg *llm.Config) {
		cfg.Breaker = llm.BreakerConfig{Threshold: 2, Cooldown: time.Hour}
		cfg.Retry.MaxAttempts = 1
	})
	req := llm.ChatReq{Model: "gpt-5", Messages: []llm.Message{llm.User("hi")}}
	for i := 0; i < 5; i++ {
		if _, err := c.Chat(context.Background(), req); err != nil {
			t.Fatal(err)
		}
	}
	if primary.calls.Load() != 2 || backup.calls.Load() != 5 {
		t.Fatalf("primary=%d backup=%d", primary.calls.Load(), backup.calls.Load())
	}
	if last := (*seen)[4]; len(last.Failed) != 1 || last.Failed[0] != "openai/gpt-5 (circuit open)" {
		t.Fatalf("%+v", last)
	}
}

func TestFallbackConfigIsValidated(t *testing.T) {
	p := &flaky{name: "openai"}
	for name, fb := range map[string]map[string][]string{
		"empty list":  {"gpt-5": {}},
		"empty model": {"gpt-5": {" "}},
	} {
		if _, err := llm.New(llm.Config{Providers: []llm.Provider{p}, Fallbacks: fb}); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

// batcher is a provider that accepts batches unless down.
type batcher struct {
	name string
	down bool
	gets int
}

func (b *batcher) Name() string { return b.name }

func (b *batcher) CreateBatch(_ context.Context, req llm.BatchCreateReq) (*llm.Batch, error) {
	if b.down {
		return nil, outage
	}
	return &llm.Batch{ID: b.name + "-1", Model: req.Model, Status: llm.BatchInProgress}, nil
}

func (b *batcher) GetBatch(_ context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	b.gets++
	return &llm.Batch{ID: ref.ID, Status: llm.BatchCompleted}, nil
}

func (b *batcher) CancelBatch(_ context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	return &llm.Batch{ID: ref.ID, Status: llm.BatchCancelled}, nil
}

func (b *batcher) BatchResults(context.Context, llm.BatchRef) iter.Seq2[*llm.BatchResult, error] {
	return func(yield func(*llm.BatchResult, error) bool) {}
}

func TestBatchCreateFailsOverAndPollingStaysBound(t *testing.T) {
	openai, claude := &batcher{name: "openai", down: true}, &batcher{name: "claude"}
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{openai, claude},
		Routes:    []llm.Route{{Pattern: "gpt-*", Provider: "openai"}, {Pattern: "claude-*", Provider: "claude"}},
		Aliases:   map[string]string{"bulk": "gpt-5"},
		Fallbacks: map[string][]string{"bulk": {"claude-x"}},
		Retry:     llm.RetryConfig{MaxAttempts: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	b, err := c.CreateBatch(context.Background(), llm.BatchCreateReq{Model: "bulk",
		Items: []llm.BatchItem{{CustomID: "a", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("hi")}}}}})
	if err != nil || b.Provider != "claude" || b.Model != "claude-x" {
		t.Fatalf("%v %+v", err, b)
	}
	// The batch lives at claude: even though openai recovers, polling follows the reference.
	openai.down = false
	done, err := c.WaitBatch(context.Background(), b.Ref(), time.Millisecond)
	if err != nil || done.Status != llm.BatchCompleted || claude.gets != 1 || openai.gets != 0 {
		t.Fatalf("%v %+v claude=%d openai=%d", err, done, claude.gets, openai.gets)
	}
}

func TestFallbackDropsVendorExtras(t *testing.T) {
	var got llm.ChatReq
	backup := &captureChat{name: "claude", got: &got}
	primary := &flaky{name: "openai", n: 100, err: outage}
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{primary, backup},
		Routes:    []llm.Route{{Pattern: "gpt-*", Provider: "openai"}, {Pattern: "claude-*", Provider: "claude"}},
		Fallbacks: map[string][]string{"gpt-5": {"claude-x"}},
		Retry:     llm.RetryConfig{MaxAttempts: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	msg := llm.User("hi")
	msg.Extra = map[string]any{"cache_control": 1}
	req := llm.ChatReq{Model: "gpt-5", Extra: map[string]any{"enable_search": true}, Messages: []llm.Message{msg}}
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if got.Extra != nil || got.Messages[0].Extra != nil || got.Model != "claude-x" {
		t.Fatalf("fallback got %+v", got)
	}
	if req.Extra == nil || req.Messages[0].Extra == nil {
		t.Fatal("the caller's request was modified")
	}
}

type captureChat struct {
	name string
	got  *llm.ChatReq
}

func (c *captureChat) Name() string { return c.name }
func (c *captureChat) Chat(_ context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	*c.got = req
	return &llm.ChatResp{Model: req.Model, Message: llm.Assistant("ok")}, nil
}
func (c *captureChat) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	return func(yield func(*llm.StreamEvent, error) bool) {
		resp, _ := c.Chat(ctx, req)
		yield(&llm.StreamEvent{TextDelta: resp.Text()}, nil)
	}
}
