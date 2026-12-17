package claude_test

import (
	"context"
	"net/http"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/claude"
)

func TestServerToolsKeepBlocksForNextTurn(t *testing.T) {
	turn := 0
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		turn++
		if turn == 1 {
			writeJSON(w, 200, message([]any{
				map[string]any{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": map[string]any{"query": "go release"}},
				map[string]any{"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []any{map[string]any{"type": "web_search_result", "url": "https://go.dev", "title": "Go", "encrypted_content": "ENC"}}},
				map[string]any{"type": "text", "text": "Go 1.27.5.", "citations": []any{map[string]any{"type": "web_search_result_location", "url": "https://go.dev", "title": "Go", "cited_text": "x", "encrypted_index": "IDX"}}},
			}, "pause_turn"))
			return
		}
		writeJSON(w, 200, message([]any{map[string]any{"type": "text", "text": "done"}}, "end_turn"))
	})
	c := newClient(t, f)
	req := llm.ChatReq{Model: "claude-sonnet-4-5", Messages: []llm.Message{llm.User("latest Go?")}, Tools: []llm.Tool{{Name: "x", Parameters: map[string]any{"type": "object"}}}}
	claude.ChatOptions{ServerTools: []claude.ServerTool{claude.WebSearch(3, "go.dev"), claude.WebFetch(2), claude.CodeExecution()},
		ServiceTier: claude.ServiceTierStandardOnly, InferenceGeo: "us", CacheTTL: claude.CacheOneHour}.Apply(&req)
	resp, err := c.Chat(context.Background(), req)
	if err != nil || resp.Text() != "Go 1.27.5." || resp.FinishReason != llm.FinishOther || resp.RawFinishReason != "pause_turn" {
		t.Fatalf("%v %+v", err, resp)
	}
	b := f.req(0).Body
	tools := b["tools"].([]any)
	ws := tools[1].(map[string]any)
	cc := b["cache_control"].(map[string]any)
	if len(tools) != 4 || tools[0].(map[string]any)["name"] != "x" || ws["type"] != "web_search_20250305" || ws["max_uses"] != float64(3) ||
		ws["allowed_domains"].([]any)[0] != "go.dev" || tools[3].(map[string]any)["type"] != "code_execution_20250825" ||
		b["service_tier"] != "standard_only" || b["inference_geo"] != "us" || cc["ttl"] != "1h" || b["go-llm.claude.server_tools"] != nil {
		t.Fatalf("body %v", b)
	}
	// the reply goes back unchanged, citations and encrypted content included
	req.Messages = append(req.Messages, resp.Message)
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	blocks := f.req(1).Body["messages"].([]any)[1].(map[string]any)["content"].([]any)
	if len(blocks) != 3 || blocks[0].(map[string]any)["type"] != "server_tool_use" ||
		blocks[1].(map[string]any)["content"].([]any)[0].(map[string]any)["encrypted_content"] != "ENC" ||
		blocks[2].(map[string]any)["citations"].([]any)[0].(map[string]any)["encrypted_index"] != "IDX" {
		t.Fatalf("echoed blocks %v", blocks)
	}
}

func TestCacheControlAndCitations(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, 200, message([]any{map[string]any{"type": "text", "text": "ok"}}, "end_turn"))
	})
	c := newClient(t, f)
	req := llm.ChatReq{Model: "claude-sonnet-4-5", Messages: []llm.Message{
		claude.Cached(llm.System("Long instructions."), claude.CacheOneHour),
		claude.Cached(llm.UserParts(llm.Text("context"), llm.PDF([]byte("%PDF"), "a.pdf")), 0),
		llm.User("question")}}
	claude.ChatOptions{Citations: true}.Apply(&req)
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	b := f.req(0).Body
	sys := b["system"].([]any)[0].(map[string]any)
	msgs := b["messages"].([]any)
	first := msgs[0].(map[string]any)["content"].([]any)
	lastBlock := first[1].(map[string]any)
	if sys["cache_control"].(map[string]any)["ttl"] != "1h" || first[0].(map[string]any)["cache_control"] != nil ||
		lastBlock["cache_control"].(map[string]any)["type"] != "ephemeral" || lastBlock["citations"].(map[string]any)["enabled"] != true ||
		msgs[1].(map[string]any)["content"].([]any)[0].(map[string]any)["cache_control"] != nil || b["go-llm.claude.citations"] != nil {
		t.Fatalf("body %v", b)
	}
}

func TestModelsFilesAndBatchLists(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/v1/models" && r.Method == http.MethodGet:
			writeJSON(w, 200, map[string]any{"data": []any{map[string]any{"type": "model", "id": "claude-sonnet-4-5", "display_name": "Claude Sonnet 4.5",
				"created_at": "2025-09-29T00:00:00Z", "max_input_tokens": 200000, "max_tokens": 64000, "lifecycle": "active"}},
				"has_more": false, "first_id": "claude-sonnet-4-5", "last_id": "claude-sonnet-4-5"})
		case r.URL.Path == "/v1/models/claude-sonnet-4-5":
			writeJSON(w, 200, map[string]any{"type": "model", "id": "claude-sonnet-4-5", "display_name": "Claude Sonnet 4.5", "created_at": "2025-09-29T00:00:00Z", "max_input_tokens": 200000, "max_tokens": 64000})
		case r.URL.Path == "/v1/files":
			writeJSON(w, 200, map[string]any{"data": []any{map[string]any{"type": "file", "id": "file_1", "filename": "a.pdf", "mime_type": "application/pdf", "size_bytes": 4, "created_at": "2026-12-01T10:00:00Z", "downloadable": false}}, "has_more": false})
		case r.URL.Path == "/v1/messages/batches" && r.Method == http.MethodGet:
			writeJSON(w, 200, map[string]any{"data": []any{map[string]any{"id": "msgbatch_1", "type": "message_batch", "processing_status": "ended",
				"request_counts": map[string]any{"processing": 0, "succeeded": 2, "errored": 0, "canceled": 0, "expired": 0}, "created_at": "2026-12-01T10:00:00Z", "expires_at": "2026-12-02T10:00:00Z"}},
				"has_more": false, "first_id": "msgbatch_1", "last_id": "msgbatch_1"})
		case r.Method == http.MethodDelete:
			writeJSON(w, 200, map[string]any{"id": "msgbatch_1", "type": "message_batch_deleted"})
		default:
			http.NotFound(w, r)
		}
	})
	p := newProvider(t, f)
	ctx := context.Background()
	ms, err := p.Models(ctx, "active")
	if err != nil || len(ms) != 1 || ms[0].ID != "claude-sonnet-4-5" || ms[0].MaxInputTokens != 200000 || ms[0].Lifecycle != "active" ||
		ms[0].CreatedAt.Year() != 2025 || f.req(0).Path != "/v1/models" {
		t.Fatalf("%v %+v", err, ms)
	}
	m, err := p.GetModel(ctx, "claude-sonnet-4-5")
	if err != nil || m.DisplayName != "Claude Sonnet 4.5" {
		t.Fatalf("%v %+v", err, m)
	}
	files, err := p.ListFiles(ctx)
	if err != nil || len(files) != 1 || files[0].ID != "file_1" {
		t.Fatalf("%v %+v", err, files)
	}
	batches, err := p.ListBatches(ctx, "claude-sonnet-4-5")
	if err != nil || len(batches) != 1 || batches[0].Status != llm.BatchCompleted {
		t.Fatalf("%v %+v", err, batches)
	}
	if err := p.DeleteBatch(ctx, llm.BatchRef{Model: "claude-sonnet-4-5", ID: "msgbatch_1"}); err != nil {
		t.Fatal(err)
	}
	if got := claude.CacheControl(30 * time.Minute); got["ttl"] != "30m0s" {
		t.Fatalf("ttl %v", got)
	}
}
