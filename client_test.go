package llm_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/llmtest"
)

func TestRoutingAliasesAndExplicitProvider(t *testing.T) {
	a, b, d := llmtest.New("a"), llmtest.New("b"), llmtest.New("d")
	c := newClient(t, llm.Config{
		Providers: []llm.Provider{d, a, b},
		Routes: []llm.Route{
			{Pattern: "gpt-*", Provider: "a"},
			{Pattern: "gpt-4o-*", Provider: "b"}, // longer literal wins
			{Pattern: "exact", Provider: "b"},
		},
		Default: "d",
		Aliases: map[string]string{"fast": "gpt-4o-mini", "cheap": "fast"},
	})
	cases := []struct{ model, provider, resolved string }{
		{"gpt-5", "a", "gpt-5"},
		{"gpt-4o-mini", "b", "gpt-4o-mini"},
		{"exact", "b", "exact"},
		{"unknown", "d", "unknown"},
		{"cheap", "b", "gpt-4o-mini"},
	}
	for _, tc := range cases {
		p, m, err := c.Resolve(tc.model)
		if err != nil || p != tc.provider || m != tc.resolved {
			t.Errorf("Resolve(%q) = %q, %q, %v; want %q, %q", tc.model, p, m, err, tc.provider, tc.resolved)
		}
	}
	resp, err := c.Chat(context.Background(), llm.ChatReq{Model: "gpt-5", Provider: "d", Messages: []llm.Message{llm.User("x")}})
	if err != nil || resp.Provider != "d" {
		t.Fatalf("explicit provider: %v %+v", err, resp)
	}
	// The provider receives the resolved model name, not the alias.
	if _, err := c.Chat(context.Background(), hi("cheap")); err != nil {
		t.Fatal(err)
	}
	if got := b.ChatRequests()[0].Model; got != "gpt-4o-mini" {
		t.Fatalf("provider got model %q", got)
	}
	if _, err := c.Chat(context.Background(), llm.ChatReq{Model: "x", Provider: "nope", Messages: []llm.Message{llm.User("x")}}); !errors.Is(err, llm.ErrNoProvider) {
		t.Fatalf("unknown provider: %v", err)
	}
}

func TestConfigValidate(t *testing.T) {
	f := llmtest.New("f")
	bad := []llm.Config{
		{},
		{Providers: []llm.Provider{f, llmtest.New("f")}},
		{Providers: []llm.Provider{llmtest.New("")}},
		{Providers: []llm.Provider{f}, Default: "x"},
		{Providers: []llm.Provider{f}, Routes: []llm.Route{{Pattern: "a", Provider: "x"}}},
		{Providers: []llm.Provider{f}, Routes: []llm.Route{{Pattern: " ", Provider: "f"}}},
		{Providers: []llm.Provider{f}, Aliases: map[string]string{"a": "b", "b": "a"}},
		{Providers: []llm.Provider{f}, Retry: llm.RetryConfig{MaxAttempts: -1}},
	}
	for i, cfg := range bad {
		if _, err := llm.New(cfg); err == nil {
			t.Errorf("case %d: expected error", i)
		}
	}
	if s := (llm.Config{Providers: []llm.Provider{f}}).String(); !strings.Contains(s, "[f]") {
		t.Fatalf("String: %s", s)
	}
}

func TestUnsupportedCapability(t *testing.T) {
	c := newClient(t, llm.Config{Providers: []llm.Provider{&flaky{name: "chat-only"}}})
	_, err := c.Embed(context.Background(), llm.EmbedReq{Model: "m", Inputs: []string{"x"}})
	if !errors.Is(err, llm.ErrUnsupported) || !strings.Contains(err.Error(), "chat-only") {
		t.Fatalf("Embed: %v", err)
	}
	if c.Supports("m", llm.CapBatch) || !c.Supports("m", llm.CapChat) {
		t.Fatal("Supports is wrong")
	}
}

func TestRetryOnRetryableErrors(t *testing.T) {
	p := &flaky{name: "p", n: 2, err: &llm.Error{StatusCode: 503}}
	var infos []llm.CallInfo
	var mu sync.Mutex
	c := newClient(t, llm.Config{
		Providers: []llm.Provider{p},
		Retry:     fastRetry(),
		Observer: llm.ObserverFunc(func(_ context.Context, i llm.CallInfo) {
			mu.Lock()
			infos = append(infos, i)
			mu.Unlock()
		}),
	})
	resp, err := c.Chat(context.Background(), hi("m"))
	if err != nil || resp.Text() != "ok" {
		t.Fatalf("Chat: %v", err)
	}
	if len(infos) != 1 || infos[0].Attempts != 3 || infos[0].Usage.TotalTokens != 3 || infos[0].Provider != "p" {
		t.Fatalf("observer: %+v", infos)
	}
}

func TestNoRetryOnClientErrors(t *testing.T) {
	p := &flaky{name: "p", n: 5, err: &llm.Error{StatusCode: 400, Code: "context_length_exceeded"}}
	c := newClient(t, llm.Config{Providers: []llm.Provider{p}, Retry: fastRetry()})
	_, err := c.Chat(context.Background(), hi("m"))
	if !errors.Is(err, llm.ErrContextTooLong) || !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("err = %v", err)
	}
	if p.calls.Load() != 1 {
		t.Fatalf("calls = %d", p.calls.Load())
	}
}

func TestRetryStopsWhenContextEnds(t *testing.T) {
	p := &flaky{name: "p", n: 5, err: &llm.Error{StatusCode: 429, RetryAfter: time.Hour}}
	c := newClient(t, llm.Config{Providers: []llm.Provider{p},
		Retry: llm.RetryConfig{MaxAttempts: 5, MaxDelay: time.Hour}})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	_, err := c.Chat(ctx, hi("m"))
	if !errors.Is(err, llm.ErrRateLimited) || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
}

func TestValidation(t *testing.T) {
	c := newClient(t, llm.Config{Providers: []llm.Provider{llmtest.New("f")}})
	ctx := context.Background()
	checks := []error{
		func() error { _, err := c.Chat(ctx, llm.ChatReq{Model: "m"}); return err }(),
		func() error {
			_, err := c.Chat(ctx, llm.ChatReq{Model: "m", Messages: []llm.Message{{Role: llm.RoleTool}}})
			return err
		}(),
		func() error { _, err := c.Embed(ctx, llm.EmbedReq{Model: "m"}); return err }(),
		func() error { _, err := c.GenerateImage(ctx, llm.ImageReq{Model: "m"}); return err }(),
		func() error {
			_, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: "m", Items: []llm.BatchItem{
				{CustomID: "a", Chat: hi("")}, {CustomID: "a", Chat: hi("")}}})
			return err
		}(),
		func() error { _, err := c.GetBatch(ctx, llm.BatchRef{Model: "m"}); return err }(),
		func() error { _, err := c.UploadFile(ctx, llm.FileUploadReq{Model: "m"}); return err }(),
	}
	for i, err := range checks {
		if !errors.Is(err, llm.ErrInvalidRequest) {
			t.Errorf("check %d: %v", i, err)
		}
	}
}

func TestBatchFlow(t *testing.T) {
	fake := llmtest.New("f")
	c := newClient(t, llm.Config{Providers: []llm.Provider{fake}})
	ctx := context.Background()
	b, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: "m", Items: []llm.BatchItem{
		{CustomID: "1", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("one")}}},
		{CustomID: "2", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("two")}}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if b.Ref().Model != "m" || b.Provider != "f" {
		t.Fatalf("batch %+v", b)
	}
	done, err := c.WaitBatch(ctx, b.Ref(), time.Millisecond)
	if err != nil || done.Status != llm.BatchCompleted {
		t.Fatalf("WaitBatch: %v %+v", err, done)
	}
	got := map[string]string{}
	for r, err := range c.BatchResults(ctx, b.Ref()) {
		if err != nil {
			t.Fatal(err)
		}
		got[r.CustomID] = r.Resp.Text()
	}
	if got["1"] != "one" || got["2"] != "two" {
		t.Fatalf("results %v", got)
	}
}

func TestImageTaskFlow(t *testing.T) {
	c := newClient(t, llm.Config{Providers: []llm.Provider{llmtest.New("f")}})
	ctx := context.Background()
	task, err := c.SubmitImage(ctx, llm.ImageReq{Model: "img", Prompt: "a cat", N: 2})
	if err != nil || task.Status != llm.TaskPending {
		t.Fatalf("submit: %v %+v", err, task)
	}
	for !task.Status.Done() {
		if task, err = c.GetImageTask(ctx, task.Ref()); err != nil {
			t.Fatal(err)
		}
	}
	if task.Status != llm.TaskSucceeded || len(task.Images) != 2 {
		t.Fatalf("task %+v", task)
	}
}

func TestFilesRoundTrip(t *testing.T) {
	c := newClient(t, llm.Config{Providers: []llm.Provider{llmtest.New("f")}})
	ctx := context.Background()
	f, err := c.UploadFile(ctx, llm.FileUploadReq{Model: "m", Reader: strings.NewReader("data"), Filename: "a.txt"})
	if err != nil || f.Purpose != llm.PurposeUserData || f.Bytes != 4 {
		t.Fatalf("upload: %v %+v", err, f)
	}
	ref := llm.FileRef{Model: "m", ID: f.ID}
	rc, err := c.FileContent(ctx, ref)
	if err != nil {
		t.Fatal(err)
	}
	_ = rc.Close()
	if err := c.DeleteFile(ctx, ref); err != nil {
		t.Fatal(err)
	}
	if _, err := c.GetFile(ctx, ref); !errors.Is(err, llm.ErrNotFound) {
		t.Fatalf("after delete: %v", err)
	}
}
