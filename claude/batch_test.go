package claude_test

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
)

func TestBatchLifecycle(t *testing.T) {
	batch := func(status string, counts map[string]any) map[string]any {
		return map[string]any{"id": "msgbatch_1", "type": "message_batch", "processing_status": status,
			"request_counts": counts, "created_at": "2026-12-01T10:00:00Z", "expires_at": "2026-12-02T10:00:00Z",
			"ended_at": nil, "cancel_initiated_at": nil, "archived_at": nil, "results_url": nil}
	}
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/messages/batches":
			writeJSON(w, 200, batch("in_progress", map[string]any{"processing": 2, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0}))
		case r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/results"):
			w.Header().Set("Content-Type", "application/x-jsonl")
			_, _ = io.WriteString(w, `{"custom_id":"b","result":{"type":"errored","error":{"type":"error","error":{"type":"invalid_request_error","message":"bad input"}}}}`+"\n")
			_, _ = io.WriteString(w, `{"custom_id":"a","result":{"type":"succeeded","message":{"id":"msg_a","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[{"type":"text","text":"done A"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}}}`+"\n")
			_, _ = io.WriteString(w, `{"custom_id":"c","result":{"type":"expired"}}`+"\n")
		case r.Method == http.MethodGet:
			writeJSON(w, 200, batch("ended", map[string]any{"processing": 0, "succeeded": 1, "errored": 1, "canceled": 0, "expired": 1}))
		case strings.HasSuffix(r.URL.Path, "/cancel"):
			writeJSON(w, 200, batch("canceling", map[string]any{"processing": 2, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0}))
		}
	})
	c := newClient(t, f)
	ctx := context.Background()
	b, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: "claude-sonnet-4-5", Items: []llm.BatchItem{
		{CustomID: "a", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("A")}, MaxTokens: 100}},
		{CustomID: "b", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("B")}}}}})
	if err != nil || b.ID != "msgbatch_1" || b.Status != llm.BatchInProgress || b.Total != 2 || b.Provider != "claude" {
		t.Fatalf("%v %+v", err, b)
	}
	reqs := f.req(0).Body["requests"].([]any)
	first := reqs[0].(map[string]any)
	params := first["params"].(map[string]any)
	if len(reqs) != 2 || first["custom_id"] != "a" || params["model"] != "claude-sonnet-4-5" || params["max_tokens"] != float64(100) {
		t.Fatalf("requests %v", reqs)
	}
	done, err := c.WaitBatch(ctx, b.Ref(), time.Millisecond)
	if err != nil || done.Status != llm.BatchCompleted || done.Completed != 1 || done.Failed != 2 {
		t.Fatalf("%v %+v", err, done)
	}
	got := map[string]*llm.BatchResult{}
	for r, err := range c.BatchResults(ctx, done.Ref()) {
		if err != nil {
			t.Fatal(err)
		}
		got[r.CustomID] = r
	}
	if got["a"].Resp == nil || got["a"].Resp.Text() != "done A" || got["b"].Err == nil || got["b"].Err.Message != "bad input" ||
		got["b"].Err.StatusCode != 400 || got["c"].Err == nil || got["c"].Err.Type != "expired" {
		t.Fatalf("results %+v %+v %+v", got["a"], got["b"], got["c"])
	}
	cancelled, err := c.CancelBatch(ctx, b.Ref())
	if err != nil || cancelled.Status != llm.BatchCancelling {
		t.Fatalf("%v %+v", err, cancelled)
	}
}
