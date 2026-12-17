package openaicompat_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openaicompat"
)

func batchObject(status string) map[string]any {
	return map[string]any{
		"id": "batch_1", "object": "batch", "endpoint": "/v1/chat/completions", "input_file_id": "file-in",
		"completion_window": "24h", "status": status, "created_at": 1700000000,
		"output_file_id": "file-out", "error_file_id": "file-err",
		"request_counts": map[string]any{"total": 3, "completed": 2, "failed": 1},
		"metadata":       map[string]any{"job": "pdf"},
	}
}

// multipartFile returns the "file" part and the "purpose" field of an upload.
func multipartFile(t *testing.T, r recorded) ([]byte, string) {
	t.Helper()
	_, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		t.Fatal(err)
	}
	mr := multipart.NewReader(bytes.NewReader(r.Body), params["boundary"])
	var file []byte
	var purpose string
	for {
		part, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(part)
		switch part.FormName() {
		case "file":
			file = b
		case "purpose":
			purpose = string(b)
		}
	}
	return file, purpose
}

func TestBatchLifecycle(t *testing.T) {
	out := `{"id":"r1","custom_id":"a","response":{"status_code":200,"request_id":"q1","body":{"id":"c1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"A"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}},"error":null}
{"id":"r2","custom_id":"b","response":{"status_code":200,"request_id":"q2","body":{"id":"c2","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"B"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}},"error":null}
`
	errFile := `{"id":"r3","custom_id":"c","response":{"status_code":400,"request_id":"q3","body":{"error":{"message":"bad","code":"invalid_value"}}},"error":null}` + "\n"
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/files": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"id": "file-in", "object": "file", "bytes": 10, "created_at": 1,
				"filename": "batch.jsonl", "purpose": "batch", "status": "uploaded"})
		},
		"POST /v1/batches": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, batchObject("validating"))
		},
		"GET /v1/batches/batch_1": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, batchObject("completed"))
		},
		"GET /v1/files/file-out/content": func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, out) },
		"GET /v1/files/file-err/content": func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, errFile) },
	})
	p := newProvider(t, s, func(c *openaicompat.Config) { c.HeaderFunc = llm.HigressHeaders("") })
	c := newClient(t, p)
	ctx := context.Background()

	items := []llm.BatchItem{
		{CustomID: "a", Chat: llm.ChatReq{Messages: []llm.Message{llm.System("s"), llm.User("one")}, MaxTokens: 50}},
		{CustomID: "b", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("two")}}},
		{CustomID: "c", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("three")}}},
	}
	b, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: "qwen-plus", Items: items, Metadata: map[string]string{"job": "pdf"}})
	if err != nil {
		t.Fatal(err)
	}
	if b.ID != "batch_1" || b.Status != llm.BatchValidating || b.Model != "qwen-plus" || b.Total != 3 {
		t.Fatalf("batch %+v", b)
	}

	reqs := s.all()
	file, purpose := multipartFile(t, reqs[0])
	if purpose != "batch" || reqs[0].Header.Get("X-Higress-Llm-Model") != "qwen-plus" {
		t.Fatalf("upload purpose %q headers %v", purpose, reqs[0].Header)
	}
	sc := bufio.NewScanner(bytes.NewReader(file))
	var lines []map[string]any
	for sc.Scan() {
		var l map[string]any
		if err := json.Unmarshal(sc.Bytes(), &l); err != nil {
			t.Fatalf("line %q: %v", sc.Text(), err)
		}
		lines = append(lines, l)
	}
	if len(lines) != 3 || lines[0]["custom_id"] != "a" || lines[0]["url"] != "/v1/chat/completions" {
		t.Fatalf("lines %v", lines)
	}
	body := lines[0]["body"].(map[string]any)
	if body["model"] != "qwen-plus" || body["max_completion_tokens"] != float64(50) {
		t.Fatalf("line body %v", body)
	}
	create := reqs[1].json(t)
	if create["input_file_id"] != "file-in" || create["completion_window"] != "24h" || create["endpoint"] != "/v1/chat/completions" {
		t.Fatalf("create %v", create)
	}

	done, err := c.WaitBatch(ctx, b.Ref(), time.Millisecond)
	if err != nil || done.Status != llm.BatchCompleted || done.Completed != 2 || done.Failed != 1 {
		t.Fatalf("wait %v %+v", err, done)
	}
	got := map[string]string{}
	for r, err := range c.BatchResults(ctx, b.Ref()) {
		if err != nil {
			t.Fatal(err)
		}
		if r.Err != nil {
			got[r.CustomID] = "ERR:" + r.Err.Code + ":" + r.Err.Message
			continue
		}
		got[r.CustomID] = r.Resp.Text()
	}
	if got["a"] != "A" || got["b"] != "B" || got["c"] != "ERR:invalid_value:bad" {
		t.Fatalf("results %v", got)
	}
	for _, r := range s.all() {
		if r.Header.Get("X-Higress-Llm-Model") != "qwen-plus" {
			t.Fatalf("%s %s missing model header", r.Method, r.Path)
		}
	}
}

func TestBatchCreateFailureDeletesUpload(t *testing.T) {
	deleted := make(chan string, 1)
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/files": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"id": "file-in", "object": "file", "bytes": 1, "created_at": 1,
				"filename": "batch.jsonl", "purpose": "batch", "status": "uploaded"})
		},
		"POST /v1/batches": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 400, map[string]any{"error": map[string]any{"message": "bad window"}})
		},
		"DELETE /v1/files/file-in": func(w http.ResponseWriter, r *http.Request) {
			deleted <- r.URL.Path
			writeJSON(w, 200, map[string]any{"id": "file-in", "object": "file", "deleted": true})
		},
	})
	c := newClient(t, newProvider(t, s, nil))
	_, err := c.CreateBatch(context.Background(), llm.BatchCreateReq{Model: "m", Window: 72 * time.Hour,
		Items: []llm.BatchItem{{CustomID: "a", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("x")}}}}})
	if !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("err %v", err)
	}
	select {
	case <-deleted:
	default:
		t.Fatal("uploaded file was not deleted")
	}
	if w := s.all()[1].json(t)["completion_window"]; w != "72h" {
		t.Fatalf("window %v", w)
	}
}
