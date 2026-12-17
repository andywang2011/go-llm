package llm_test

import (
	"context"
	"errors"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/llmtest"
)

func TestChatStreamAccumulates(t *testing.T) {
	fake := llmtest.New("f").ReplyText("hello streaming world")
	c := newClient(t, llm.Config{Providers: []llm.Provider{fake}})
	resp, err := llm.CollectStream(c.ChatStream(context.Background(), hi("m")))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "hello streaming world" || resp.FinishReason != llm.FinishStop || resp.Usage.TotalTokens == 0 {
		t.Fatalf("resp %+v", resp)
	}
}

func TestChatStreamEarlyBreak(t *testing.T) {
	fake := llmtest.New("f").ReplyText("a b c d")
	c := newClient(t, llm.Config{Providers: []llm.Provider{fake}})
	n := 0
	for _, err := range c.ChatStream(context.Background(), hi("m")) {
		if err != nil {
			t.Fatal(err)
		}
		n++
		if n == 2 {
			break
		}
	}
	if n != 2 {
		t.Fatalf("n = %d", n)
	}
}

func TestChatStreamRetriesBeforeFirstEvent(t *testing.T) {
	p := &flaky{name: "p", n: 1, err: &llm.Error{StatusCode: 502}}
	c := newClient(t, llm.Config{Providers: []llm.Provider{p}, Retry: fastRetry()})
	resp, err := llm.CollectStream(c.ChatStream(context.Background(), hi("m")))
	if err != nil || resp.Text() != "ok" || p.calls.Load() != 2 {
		t.Fatalf("resp %+v err %v calls %d", resp, err, p.calls.Load())
	}
}

func TestChatStreamError(t *testing.T) {
	fake := llmtest.New("f").Fail(&llm.Error{StatusCode: 401})
	c := newClient(t, llm.Config{Providers: []llm.Provider{fake}, Retry: fastRetry()})
	_, err := llm.CollectStream(c.ChatStream(context.Background(), hi("m")))
	if !errors.Is(err, llm.ErrAuth) {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamAccumulatorToolCalls(t *testing.T) {
	var acc llm.StreamAccumulator
	acc.Add(&llm.StreamEvent{ID: "r1", ToolCall: &llm.ToolCallDelta{Index: 1, ID: "c2", Name: "b", ArgumentsDelta: `{"y":`}})
	acc.Add(&llm.StreamEvent{ToolCall: &llm.ToolCallDelta{Index: 0, ID: "c1", Name: "a", ArgumentsDelta: `{}`}})
	acc.Add(&llm.StreamEvent{ToolCall: &llm.ToolCallDelta{Index: 1, ArgumentsDelta: `2}`}})
	acc.Add(&llm.StreamEvent{ReasoningDelta: "think", ReasoningSignature: "sig", FinishReason: llm.FinishToolCalls})
	r := acc.Resp()
	calls := r.ToolCalls()
	if len(calls) != 2 || calls[0].ID != "c1" || calls[1].Arguments != `{"y":2}` {
		t.Fatalf("calls %+v", calls)
	}
	var args struct{ Y int }
	if err := calls[1].Decode(&args); err != nil || args.Y != 2 {
		t.Fatalf("decode %v %+v", err, args)
	}
	if r.Reasoning() != "think" || r.Message.Parts[0].Signature != "sig" || r.ID != "r1" {
		t.Fatalf("resp %+v", r)
	}
}
