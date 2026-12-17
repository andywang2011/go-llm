package gemini_test

import (
	"context"
	"encoding/base64"
	"errors"
	"net/http"
	"testing"

	llm "github.com/andywang2011/go-llm"
)

func TestBatchLifecycle(t *testing.T) {
	answer := func(text string) map[string]any {
		return map[string]any{"candidates": []any{map[string]any{
			"content": map[string]any{"role": "model", "parts": []any{map[string]any{"text": text}}}, "finishReason": "STOP"}},
			"usageMetadata": map[string]any{"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}}
	}
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :batchGenerateContent": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"name": "batches/42", "metadata": map[string]any{
				"state": "BATCH_STATE_PENDING", "displayName": "go-llm batch", "createTime": "2026-12-17T00:00:00Z"}})
		},
		"GET /batches/42": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"name": "batches/42", "metadata": map[string]any{
				"state": "BATCH_STATE_SUCCEEDED",
				"output": map[string]any{"inlinedResponses": map[string]any{"inlinedResponses": []any{
					map[string]any{"response": answer("A"), "metadata": map[string]any{"custom_id": "a"}},
					map[string]any{"error": map[string]any{"code": 3, "message": "bad input"}, "metadata": map[string]any{"custom_id": "b"}},
				}}},
			}})
		},
	})
	c, _ := newClient(t, f, nil)
	ctx := context.Background()
	b, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: "gemini-test", Items: []llm.BatchItem{
		{CustomID: "a", Chat: llm.ChatReq{Messages: []llm.Message{llm.System("s"), llm.User("one")}, MaxTokens: 10}},
		{CustomID: "b", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("two")}}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if b.ID != "batches/42" || b.Status != llm.BatchValidating || b.Total != 2 || b.Model != "gemini-test" {
		t.Fatalf("batch %+v", b)
	}
	body := f.last(t).Body
	reqs := body["batch"].(map[string]any)["inputConfig"].(map[string]any)["requests"].(map[string]any)["requests"].([]any)
	first := reqs[0].(map[string]any)
	if first["metadata"].(map[string]any)["custom_id"] != "a" {
		t.Fatalf("first request %v", first)
	}
	if _, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: "m", Items: []llm.BatchItem{
		{CustomID: "x", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("q")}, Extra: map[string]any{"a": 1}}}}}); err == nil {
		t.Fatal("Extra in batch items must be rejected")
	}

	done, err := c.GetBatch(ctx, b.Ref())
	if err != nil || done.Status != llm.BatchCompleted || done.Completed != 1 || done.Failed != 1 {
		t.Fatalf("get %v %+v", err, done)
	}
	got := map[string]string{}
	for r, err := range c.BatchResults(ctx, b.Ref()) {
		if err != nil {
			t.Fatal(err)
		}
		if r.Err != nil {
			got[r.CustomID] = "ERR " + r.Err.Code + " " + r.Err.Message
		} else {
			got[r.CustomID] = r.Resp.Text()
		}
	}
	if got["a"] != "A" || got["b"] != "ERR 3 bad input" {
		t.Fatalf("results %v", got)
	}
}

func TestImageGeneration(t *testing.T) {
	png := []byte("\x89PNG")
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :generateContent": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, candidate(
				map[string]any{"text": "here you go"},
				map[string]any{"inlineData": map[string]any{"mimeType": "image/png", "data": base64.StdEncoding.EncodeToString(png)}},
			))
		},
	})
	c, _ := newClient(t, f, nil)
	ctx := context.Background()
	resp, err := c.GenerateImage(ctx, llm.ImageReq{Model: "gemini-2.5-flash-image", Prompt: "a cat", AspectRatio: "16:9",
		Inputs: []llm.ImageInput{{Data: png, MIMEType: "image/png"}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Images) != 1 || string(resp.Images[0].Data) != string(png) || resp.Text != "here you go" {
		t.Fatalf("resp %+v", resp)
	}
	body := f.last(t).Body
	gc := body["generationConfig"].(map[string]any)
	if gc["imageConfig"].(map[string]any)["aspectRatio"] != "16:9" || len(gc["responseModalities"].([]any)) != 2 {
		t.Fatalf("generationConfig %v", gc)
	}
	parts := body["contents"].([]any)[0].(map[string]any)["parts"].([]any)
	if len(parts) != 2 || parts[1].(map[string]any)["text"] != "a cat" {
		t.Fatalf("parts %v", parts)
	}

	if _, err := c.GenerateImage(ctx, llm.ImageReq{Model: "imagen-4.0-generate-001", Prompt: "a dog"}); !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("imagen: %v", err)
	}
}
