package doubao_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/doubao"
)

type fake struct {
	*httptest.Server
	mu     sync.Mutex
	bodies []map[string]any
	paths  []string
}

func newFake(t *testing.T, h http.HandlerFunc) *fake {
	t.Helper()
	f := &fake{}
	f.Server = httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		r.Body = io.NopCloser(bytes.NewReader(raw))
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		f.mu.Lock()
		f.bodies = append(f.bodies, body)
		f.paths = append(f.paths, r.Method+" "+r.URL.RequestURI())
		f.mu.Unlock()
		if r.Header.Get("Authorization") != "Bearer ark-key" {
			http.Error(w, `{"error":{"code":"AuthenticationError","message":"bad key"}}`, 401)
			return
		}
		h(w, r)
	}))
	t.Cleanup(f.Close)
	return f
}

func (f *fake) body(i int) map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.bodies[i]
}

func newProvider(t *testing.T, f *fake, mutate func(*doubao.Config)) *doubao.Provider {
	t.Helper()
	cfg := doubao.Config{APIKey: "ark-key", BaseURL: f.URL + "/api/v3", HTTPClient: f.Client()}
	if mutate != nil {
		mutate(&cfg)
	}
	p, err := doubao.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func newClient(t *testing.T, p *doubao.Provider) llm.Client {
	t.Helper()
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}, Retry: llm.RetryConfig{MaxAttempts: 1}})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func completion(msg map[string]any) map[string]any {
	return map[string]any{"id": "c1", "object": "chat.completion", "created": 1, "model": "doubao-seed-1-6-250615",
		"choices": []any{map[string]any{"index": 0, "finish_reason": "stop", "message": msg}},
		"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
			"prompt_tokens_details":     map[string]any{"cached_tokens": 64},
			"completion_tokens_details": map[string]any{"reasoning_tokens": 12}}}
}

func TestChatDialect(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, completion(map[string]any{"role": "assistant", "content": "Hi", "reasoning_content": "thinking..."}))
	})
	c := newClient(t, newProvider(t, f, nil))
	ctx := context.Background()
	resp, err := c.Chat(ctx, llm.ChatReq{Model: "doubao-seed-1-6-250615", MaxTokens: 300,
		Messages: []llm.Message{llm.User("hello")}, Reasoning: &llm.Reasoning{Effort: "high"},
		Extra: map[string]any{"service_tier": "flex"}})
	if err != nil || resp.Text() != "Hi" || resp.Reasoning() != "thinking..." || resp.Usage.CachedInputTokens != 64 || resp.Usage.ReasoningTokens != 12 {
		t.Fatalf("%v %+v", err, resp)
	}
	b := f.body(0)
	if f.paths[0] != "POST /api/v3/chat/completions" || b["max_completion_tokens"] != float64(300) || b["max_tokens"] != nil ||
		b["thinking"].(map[string]any)["type"] != "enabled" || b["reasoning_effort"] != "high" || b["service_tier"] != "flex" {
		t.Fatalf("request %s %v", f.paths[0], b)
	}
	if _, err := c.Chat(ctx, llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("x")}, Reasoning: &llm.Reasoning{Effort: "none"}}); err != nil {
		t.Fatal(err)
	}
	if b := f.body(1); b["thinking"].(map[string]any)["type"] != "disabled" || b["reasoning_effort"] != nil {
		t.Fatalf("thinking off %v", b)
	}
	// reasoning is sent back, and files are referenced by id
	_, err = c.Chat(ctx, llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("a"), resp.Message,
		llm.UserParts(llm.Text("see"), llm.FileRefPart(&llm.File{ID: "file-1"}), llm.Part{Type: llm.PartImage, FileID: "file-2"})}})
	if err != nil {
		t.Fatal(err)
	}
	msgs := f.body(2)["messages"].([]any)
	parts := msgs[2].(map[string]any)["content"].([]any)
	if msgs[1].(map[string]any)["reasoning_content"] != "thinking..." ||
		parts[1].(map[string]any)["file"].(map[string]any)["file_id"] != "file-1" ||
		parts[2].(map[string]any)["image_url"].(map[string]any)["file_id"] != "file-2" {
		t.Fatalf("history %v", msgs)
	}
}

func TestEmbedOneCallPerInput(t *testing.T) {
	var inflight, peak atomic.Int32
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		n := inflight.Add(1)
		for {
			p := peak.Load()
			if n <= p || peak.CompareAndSwap(p, n) {
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
		inflight.Add(-1)
		var in struct {
			Input []struct{ Text string } `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&in)
		v := float64(len(in.Input[0].Text))
		writeJSON(w, map[string]any{"object": "list", "model": "doubao-embedding-vision-251215",
			"data":  map[string]any{"object": "embedding", "embedding": []float64{v, 0}},
			"usage": map[string]any{"prompt_tokens": 3, "total_tokens": 3}})
	})
	c := newClient(t, newProvider(t, f, func(cfg *doubao.Config) { cfg.EmbedConcurrency = 2 }))
	resp, err := c.Embed(context.Background(), llm.EmbedReq{Model: "doubao-embedding-vision-251215",
		Inputs: []string{"a", "bb", "ccc", "dddd", "eeeee"}, Dimensions: 1024})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Vectors) != 5 || resp.Vectors[0][0] != 1 || resp.Vectors[4][0] != 5 || resp.Usage.InputTokens != 15 {
		t.Fatalf("resp %+v", resp)
	}
	if peak.Load() > 2 || len(f.bodies) != 5 {
		t.Fatalf("concurrency peak %d, calls %d", peak.Load(), len(f.bodies))
	}
	b := f.body(0)
	if f.paths[0] != "POST /api/v3/embeddings/multimodal" || b["dimensions"] != float64(1024) || b["encoding_format"] != "float" {
		t.Fatalf("request %s %v", f.paths[0], b)
	}
	if _, err := c.Embed(context.Background(), llm.EmbedReq{Model: "doubao-embedding-vision-251215", Inputs: []string{"x"}, Dimensions: 512}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("dimensions: %v", err)
	}
}

func TestEmbedPartsAndListShape(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, map[string]any{"data": []any{map[string]any{"embedding": []float64{0.5, 0.25}}}, "usage": map[string]any{"prompt_tokens": 9}})
	})
	p := newProvider(t, f, nil)
	vec, err := p.EmbedParts(context.Background(), "doubao-embedding-vision-251215", []doubao.EmbedPart{
		{Text: "a red bicycle"}, {ImageURL: "https://x/bike.png"}}, 0)
	if err != nil || len(vec) != 2 || vec[0] != 0.5 {
		t.Fatalf("%v %v", err, vec)
	}
	in := f.body(0)["input"].([]any)
	if len(in) != 2 || in[1].(map[string]any)["image_url"].(map[string]any)["url"] != "https://x/bike.png" {
		t.Fatalf("input %v", in)
	}
}

func TestGenerateImage(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, map[string]any{"model": "doubao-seedream-4-0-250828", "created": 1,
			"data": []any{
				map[string]any{"url": "https://cdn/1.jpg", "size": "2048x2048"},
				map[string]any{"error": map[string]any{"code": "OutputImageSensitiveContentDetected", "message": "blocked"}},
			},
			"usage": map[string]any{"generated_images": 1, "output_tokens": 16384, "total_tokens": 16384}})
	})
	c := newClient(t, newProvider(t, f, nil))
	resp, err := c.GenerateImage(context.Background(), llm.ImageReq{Model: "doubao-seedream-4-0-250828", Prompt: "a cat", Size: "2K", N: 2,
		Inputs: []llm.ImageInput{{URL: "https://x/ref.png"}, {Data: []byte("png"), MIMEType: "image/png"}},
		Extra:  map[string]any{"watermark": false, "seed": 7}})
	if err != nil || len(resp.Images) != 1 || resp.Images[0].URL != "https://cdn/1.jpg" || resp.Usage.TotalTokens != 16384 {
		t.Fatalf("%v %+v", err, resp)
	}
	b := f.body(0)
	imgs := b["image"].([]any)
	if f.paths[0] != "POST /api/v3/images/generations" || b["size"] != "2K" || b["watermark"] != false || b["seed"] != float64(7) ||
		b["sequential_image_generation"] != "auto" || b["sequential_image_generation_options"].(map[string]any)["max_images"] != float64(2) ||
		len(imgs) != 2 || imgs[0] != "https://x/ref.png" || !strings.HasPrefix(imgs[1].(string), "data:image/png;base64,") {
		t.Fatalf("request %s %v", f.paths[0], b)
	}
	if _, err := c.GenerateImage(context.Background(), llm.ImageReq{Model: "m", Prompt: "x", Inputs: []llm.ImageInput{{URL: "u"}},
		Mask: &llm.ImageInput{URL: "m"}}); !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("mask: %v", err)
	}
	if _, err := c.EditImage(context.Background(), llm.ImageReq{Model: "m", Prompt: "x"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("edit without input: %v", err)
	}
}

func TestFiles(t *testing.T) {
	polls := 0
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost:
			mr, err := r.MultipartReader()
			if err != nil {
				t.Error(err)
				return
			}
			fields := []string{}
			for {
				part, err := mr.NextPart()
				if err != nil {
					break
				}
				b, _ := io.ReadAll(part)
				fields = append(fields, part.FormName()+"="+string(b))
			}
			writeJSON(w, map[string]any{"object": "file", "id": "file-2025-1", "purpose": "user_data", "filename": "a.mp4",
				"bytes": 7, "mime_type": "video/mp4", "created_at": 1700000000, "expire_at": 1700600000, "status": "processing",
				"_form": strings.Join(fields, "|")})
		case r.Method == http.MethodDelete:
			writeJSON(w, map[string]any{"id": "file-2025-1", "deleted": true})
		default:
			polls++
			status := "processing"
			if polls >= 2 {
				status = "active"
			}
			writeJSON(w, map[string]any{"id": "file-2025-1", "status": status, "filename": "a.mp4"})
		}
	})
	p := newProvider(t, f, nil)
	c := newClient(t, p)
	ctx := context.Background()
	file, err := c.UploadFile(ctx, llm.FileUploadReq{Model: "doubao-seed-1-6-250615", Reader: strings.NewReader("videoXX"), Filename: "a.mp4", MIMEType: "video/mp4"})
	if err != nil || file.ID != "file-2025-1" || file.Status != "processing" || file.ExpiresAt.Unix() != 1700600000 || file.Provider != "doubao" {
		t.Fatalf("%v %+v", err, file)
	}
	ready, err := p.WaitFile(ctx, llm.FileRef{Model: "m", ID: file.ID}, time.Millisecond)
	if err != nil || ready.Status != "active" || polls != 2 {
		t.Fatalf("%v %+v polls=%d", err, ready, polls)
	}
	if err := c.DeleteFile(ctx, llm.FileRef{Model: "m", ID: "file-2025-1"}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.FileContent(ctx, llm.FileRef{Model: "m", ID: "x"}); !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("content: %v", err)
	}
	if _, err := p.UploadFileExpiring(ctx, llm.FileUploadReq{Reader: strings.NewReader("x")}, time.Hour); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("ttl: %v", err)
	}
}

func TestErrorsAndCapabilities(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(429)
		_, _ = w.Write([]byte(`{"error":{"code":"RateLimitExceeded.EndpointRPMExceeded","message":"too fast","type":"TooManyRequests"}}`))
	})
	c := newClient(t, newProvider(t, f, nil))
	var le *llm.Error
	_, err := c.Embed(context.Background(), llm.EmbedReq{Model: "m", Inputs: []string{"x"}})
	if !errors.Is(err, llm.ErrRateLimited) || !errors.As(err, &le) || le.Message != "too fast" {
		t.Fatalf("rate limit: %v", err)
	}
	for _, cp := range []llm.Capability{llm.CapChat, llm.CapEmbed, llm.CapImage, llm.CapFile} {
		if !c.Supports("m", cp) {
			t.Fatalf("%s must be supported", cp)
		}
	}
	for _, cp := range []llm.Capability{llm.CapBatch, llm.CapSpeech, llm.CapTranscribe, llm.CapRerank, llm.CapCountTokens} {
		if c.Supports("m", cp) {
			t.Fatalf("%s must be unsupported", cp)
		}
	}
	if _, err := doubao.New(doubao.Config{}); err == nil {
		t.Fatal("missing key must fail")
	}
	cfg := doubao.Config{APIKey: "ark-secret"}
	if s := fmt.Sprintf("%#v %v", cfg, cfg); strings.Contains(s, "secret") {
		t.Fatalf("key leaked: %s", s)
	}
}

func TestTextEmbeddingsUseBatchEndpoint(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, map[string]any{"id": "e1", "object": "list", "created": 1, "model": "doubao-embedding-text-240715",
			"data": []any{
				map[string]any{"index": 0, "object": "embedding", "embedding": []float64{1, 0}},
				map[string]any{"index": 1, "object": "embedding", "embedding": []float64{0, 1}}},
			"usage": map[string]any{"prompt_tokens": 6, "total_tokens": 6}})
	})
	c := newClient(t, newProvider(t, f, nil))
	resp, err := c.Embed(context.Background(), llm.EmbedReq{Model: "doubao-embedding-text-240715", Inputs: []string{"a", "b"}})
	if err != nil || len(resp.Vectors) != 2 || resp.Vectors[1][1] != 1 || resp.Usage.InputTokens != 6 {
		t.Fatalf("%v %+v", err, resp)
	}
	in := f.body(0)["input"].([]any)
	if f.paths[0] != "POST /api/v3/embeddings" || len(f.bodies) != 1 || len(in) != 2 || in[0] != "a" {
		t.Fatalf("request %v %v", f.paths, f.body(0))
	}
}

func TestMultimodalEmbeddingShapes(t *testing.T) {
	// the documented spec puts usage inside the data item and nests the vector
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, map[string]any{"id": "e1", "object": "list", "created": 1, "model": "doubao-embedding-vision-241215",
			"data": map[string]any{"object": "embedding", "embedding": [][]float64{{0.5, 0.25}},
				"usage": map[string]any{"prompt_tokens": 9, "total_tokens": 9}}})
	})
	p := newProvider(t, f, nil)
	vec, err := p.EmbedParts(context.Background(), "doubao-embedding-vision-241215", []doubao.EmbedPart{{Text: "x"}}, 0)
	if err != nil || len(vec) != 2 || vec[0] != 0.5 {
		t.Fatalf("%v %v", err, vec)
	}
	if !doubao.IsMultimodalEmbedModel("doubao-embedding-vision-250615") || doubao.IsMultimodalEmbedModel("doubao-embedding-large-text-240915") {
		t.Fatal("model detection")
	}
}

func TestVideoTasks(t *testing.T) {
	task := func(status string) map[string]any {
		return map[string]any{"id": "cgt-1", "model": "doubao-seedance-1-0-pro-250528", "status": status, "created_at": "1718049470", "updated_at": 1718049500,
			"content": map[string]any{"video_url": "https://x/v.mp4"}, "usage": map[string]any{"completion_tokens": 35800, "total_tokens": 35800}}
	}
	polls := 0
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost:
			writeJSON(w, map[string]any{"id": "cgt-1"})
		case r.Method == http.MethodDelete:
			writeJSON(w, map[string]any{})
		case r.URL.Path == "/api/v3/contents/generations/tasks":
			writeJSON(w, map[string]any{"items": []any{task("succeeded"), task("failed")}, "total": 2})
		default:
			polls++
			if polls < 2 {
				writeJSON(w, map[string]any{"id": "cgt-1", "status": "running", "created_at": "1718049470", "updated_at": "1718049470"})
				return
			}
			writeJSON(w, task("succeeded"))
		}
	})
	p := newProvider(t, f, nil)
	ctx := context.Background()
	id, err := p.CreateVideo(ctx, doubao.VideoReq{Model: "doubao-seedance-1-0-pro-250528", Parts: []doubao.VideoPart{
		{Text: "a fox runs --ratio 16:9 --dur 5"}, {ImageURL: "https://x/first.png"}}})
	if err != nil || id != "cgt-1" {
		t.Fatalf("%v %q", err, id)
	}
	content := f.body(0)["content"].([]any)
	if f.paths[0] != "POST /api/v3/contents/generations/tasks" || content[0].(map[string]any)["type"] != "text" ||
		content[1].(map[string]any)["image_url"].(map[string]any)["url"] != "https://x/first.png" {
		t.Fatalf("create %s %v", f.paths[0], f.body(0))
	}
	done, err := p.WaitVideo(ctx, "m", id, time.Millisecond)
	if err != nil || done.Status != doubao.VideoSucceeded || done.VideoURL != "https://x/v.mp4" || done.Usage.TotalTokens != 35800 ||
		done.CreatedAt.Unix() != 1718049470 || done.UpdatedAt.Unix() != 1718049500 {
		t.Fatalf("%v %+v", err, done)
	}
	list, err := p.ListVideos(ctx, doubao.VideoListReq{PageNum: 2, PageSize: 20, Status: doubao.VideoSucceeded, TaskIDs: []string{"a", "b"}})
	if err != nil || list.Total != 2 || len(list.Items) != 2 || list.Items[1].Status != doubao.VideoFailed {
		t.Fatalf("%v %+v", err, list)
	}
	last := f.paths[len(f.paths)-1]
	if !strings.Contains(last, "page_num=2") || !strings.Contains(last, "filter.status=succeeded") {
		t.Fatalf("list path %q", last)
	}
	if _, err := p.ListVideos(ctx, doubao.VideoListReq{PageSize: 501}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("page size: %v", err)
	}
	if err := p.CancelVideo(ctx, "m", id); err != nil || f.paths[len(f.paths)-1] != "DELETE /api/v3/contents/generations/tasks/cgt-1" {
		t.Fatalf("%v %v", err, f.paths)
	}
	if _, err := p.CreateVideo(ctx, doubao.VideoReq{Model: "m"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("empty: %v", err)
	}
}

func TestModelsAndEmbedErrorIsNotCancel(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/v3/models" {
			writeJSON(w, map[string]any{"object": "list", "data": []any{map[string]any{
				"id": "doubao-seed-2-1-lite-260915", "name": "doubao-seed-2-1-lite", "version": "260915", "domain": "VLM", "status": "Published",
				"api_supported": map[string]any{"chat/completions": true, "responses": true, "files": false}, "context_window": 262144, "max_output_tokens": 65536,
				"effort":     map[string]any{"default_level": "high", "supported_levels": []string{"low", "high", "none"}},
				"modalities": map[string]any{"input_modalities": []string{"text", "image"}, "output_modalities": []string{"text"}}}}})
			return
		}
		w.WriteHeader(404)
		_, _ = w.Write([]byte(`{"error":{"code":"ModelNotOpen","message":"Your account has not activated the model"}}`))
	})
	p := newProvider(t, f, nil)
	ms, err := p.Models(context.Background())
	if err != nil || len(ms) != 1 || ms[0].Domain != "VLM" || ms[0].ContextWindow != 262144 || len(ms[0].APIs) != 2 ||
		ms[0].APIs[0] != "chat/completions" || ms[0].DefaultEffort != "high" || ms[0].InputModalities[1] != "image" {
		t.Fatalf("%v %+v", err, ms)
	}
	// several inputs fail together: the reported error is the real one, not the cancellation echo
	_, err = p.Embed(context.Background(), llm.EmbedReq{Model: "doubao-embedding-vision-251215", Inputs: []string{"a", "b", "c", "d"}})
	var le *llm.Error
	if !errors.As(err, &le) || le.Code != "ModelNotOpen" {
		t.Fatalf("got %v", err)
	}
}
