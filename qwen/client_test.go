package qwen_test

import (
	"context"
	"encoding/base64"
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
	"github.com/andywang2011/go-llm/qwen"
	"github.com/coder/websocket"
)

type recorded struct {
	Method, Path string
	Header       http.Header
	Body         map[string]any
}

type fake struct {
	*httptest.Server
	mu   sync.Mutex
	reqs []recorded
}

func newFake(t *testing.T, h func(w http.ResponseWriter, r *http.Request)) *fake {
	t.Helper()
	f := &fake{}
	f.Server = httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		f.mu.Lock()
		f.reqs = append(f.reqs, recorded{r.Method, r.URL.Path, r.Header.Clone(), body})
		f.mu.Unlock()
		h(w, r)
	}))
	t.Cleanup(f.Close)
	return f
}

func (f *fake) all() []recorded {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]recorded(nil), f.reqs...)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func newClient(t *testing.T, f *fake) llm.Client {
	t.Helper()
	p, err := qwen.New(qwen.Config{
		APIKey: "dash-key", BaseURL: f.URL + "/compatible-mode/v1", NativeBaseURL: f.URL + "/api/v1",
		HTTPClient: f.Client(), ImagePollInterval: time.Millisecond, HeaderFunc: llm.HigressHeaders(""),
	})
	if err != nil {
		t.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}, Retry: llm.RetryConfig{MaxAttempts: 1}})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestChatDialectAndFileIDs(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, 200, map[string]any{"id": "c", "object": "chat.completion", "created": 1, "model": "qwen-long",
			"choices": []any{map[string]any{"index": 0, "finish_reason": "stop",
				"message": map[string]any{"role": "assistant", "content": "summary", "reasoning_content": "why"}}},
			"usage": map[string]any{"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
	})
	c := newClient(t, f)
	doc := &llm.File{ID: "file-fe-123"}
	req := llm.ChatReq{
		Model:     "qwen-long",
		MaxTokens: 200,
		Reasoning: &llm.Reasoning{BudgetTokens: 500},
		Messages: []llm.Message{
			llm.System("You summarise."),
			llm.UserParts(llm.FileRefPart(doc), llm.Text("Summarise the document.")),
		},
	}
	resp, err := c.Chat(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "summary" || resp.Reasoning() != "why" || resp.Provider != "qwen" {
		t.Fatalf("resp %+v", resp)
	}
	r := f.all()[0]
	if r.Path != "/compatible-mode/v1/chat/completions" || r.Header.Get("X-Higress-Llm-Model") != "qwen-long" {
		t.Fatalf("request %s %v", r.Path, r.Header)
	}
	if r.Body["enable_thinking"] != true || r.Body["thinking_budget"] != float64(500) || r.Body["max_tokens"] != float64(200) {
		t.Fatalf("body %v", r.Body)
	}
	msgs := r.Body["messages"].([]any)
	if len(msgs) != 3 || msgs[1].(map[string]any)["content"] != "fileid://file-fe-123" || msgs[2].(map[string]any)["content"] != "Summarise the document." {
		t.Fatalf("messages %v", msgs)
	}
	if len(req.Messages[1].Parts) != 2 {
		t.Fatal("caller's request was modified")
	}
	_, err = c.Chat(context.Background(), llm.ChatReq{Model: "qwen-long", Messages: []llm.Message{llm.UserParts(llm.PDF([]byte("x"), "a.pdf"))}})
	if !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("inline PDF: %v", err)
	}
}

func TestImageTaskLifecycle(t *testing.T) {
	var polls atomic.Int32
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/text2image/image-synthesis"):
			writeJSON(w, 200, map[string]any{"request_id": "r1", "output": map[string]any{"task_id": "t-1", "task_status": "PENDING"}})
		case r.Method == http.MethodGet && r.URL.Path == "/api/v1/tasks/t-1":
			if polls.Add(1) < 2 {
				writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "t-1", "task_status": "RUNNING"}})
				return
			}
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "t-1", "task_status": "SUCCEEDED",
				"results": []any{map[string]any{"url": "https://oss/1.png", "actual_prompt": "a cute cat"},
					map[string]any{"code": "DataInspectionFailed", "message": "blocked"}}},
				"usage": map[string]any{"image_count": 1}})
		default:
			http.NotFound(w, r)
		}
	})
	c := newClient(t, f)
	resp, err := c.GenerateImage(context.Background(), llm.ImageReq{Model: "wanx2.1-t2i-turbo", Prompt: "a cat",
		Size: "1024x1024", N: 2, NegativePrompt: "dogs", Extra: map[string]any{"prompt_extend": true}})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Images) != 1 || resp.Images[0].URL != "https://oss/1.png" || resp.Images[0].RevisedPrompt != "a cute cat" {
		t.Fatalf("resp %+v", resp)
	}
	submit := f.all()[0]
	if submit.Header.Get("X-Dashscope-Async") != "enable" || submit.Header.Get("Authorization") != "Bearer dash-key" ||
		submit.Header.Get("X-Higress-Llm-Model") != "wanx2.1-t2i-turbo" {
		t.Fatalf("submit headers %v", submit.Header)
	}
	params := submit.Body["parameters"].(map[string]any)
	if params["size"] != "1024*1024" || params["n"] != float64(2) || params["prompt_extend"] != true ||
		submit.Body["input"].(map[string]any)["negative_prompt"] != "dogs" {
		t.Fatalf("submit body %v", submit.Body)
	}
}

func TestImageTaskFailureAndErrors(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/image2image/image-synthesis"):
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "t-2", "task_status": "PENDING"}})
		case r.URL.Path == "/api/v1/tasks/t-2":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "t-2", "task_status": "FAILED",
				"code": "InvalidParameter", "message": "bad image"}})
		case r.URL.Path == "/api/v1/tasks/missing":
			writeJSON(w, 401, map[string]any{"code": "InvalidApiKey", "message": "invalid key", "request_id": "rq"})
		}
	})
	c := newClient(t, f)
	ctx := context.Background()
	_, err := c.GenerateImage(ctx, llm.ImageReq{Model: "wanx2.1-imageedit", Prompt: "make it red",
		Inputs: []llm.ImageInput{{URL: "https://x/base.png"}}, Extra: map[string]any{"function": "description_edit"}})
	var e *llm.Error
	if !errors.As(err, &e) || e.Code != "InvalidParameter" {
		t.Fatalf("err %v", err)
	}
	submit := f.all()[0]
	if in := submit.Body["input"].(map[string]any); in["function"] != "description_edit" || in["base_image_url"] != "https://x/base.png" {
		t.Fatalf("edit body %v", submit.Body)
	}
	if _, err := c.GetImageTask(ctx, llm.TaskRef{Model: "wanx", ID: "missing"}); !errors.Is(err, llm.ErrAuth) {
		t.Fatalf("auth err %v", err)
	}
	if _, err := c.SubmitImage(ctx, llm.ImageReq{Model: "wanx", Prompt: "x", Inputs: []llm.ImageInput{{URL: "u"}}}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("missing function: %v", err)
	}
	if !c.Supports("anything", llm.CapImageTask) {
		t.Fatal("qwen must support image tasks")
	}
}

func TestGenerateImageHonoursContext(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "slow", "task_status": "PENDING"}})
			return
		}
		writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "slow", "task_status": "RUNNING"}})
	})
	c := newClient(t, f)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	_, err := c.GenerateImage(ctx, llm.ImageReq{Model: "wanx", Prompt: "x"})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err %v", err)
	}
}

func TestConfigRedaction(t *testing.T) {
	if _, err := qwen.New(qwen.Config{}); err == nil {
		t.Fatal("missing key must fail")
	}
	p, err := qwen.New(qwen.Config{APIKey: "dash-secret"})
	if err != nil {
		t.Fatal(err)
	}
	if s := fmt.Sprintf("%v %#v", p, qwen.Config{APIKey: "dash-secret"}); strings.Contains(s, "dash-secret") {
		t.Fatal(s)
	}
}

func TestEmbedSplitsIntoTens(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		data := make([]any, 10)
		for i := range data {
			data[i] = map[string]any{"object": "embedding", "index": i, "embedding": []float64{1, 0}}
		}
		writeJSON(w, 200, map[string]any{"object": "list", "model": "text-embedding-v4", "data": data,
			"usage": map[string]any{"prompt_tokens": 10, "total_tokens": 10}})
	})
	c := newClient(t, f)
	inputs := make([]string, 20)
	for i := range inputs {
		inputs[i] = fmt.Sprint("text ", i)
	}
	resp, err := c.Embed(context.Background(), llm.EmbedReq{Model: "text-embedding-v4", Inputs: inputs, Dimensions: 1024})
	if err != nil {
		t.Fatal(err)
	}
	reqs := f.all()
	if len(reqs) != 2 || len(resp.Vectors) != 20 || resp.Usage.InputTokens != 20 {
		t.Fatalf("calls %d resp vectors %d usage %+v", len(reqs), len(resp.Vectors), resp.Usage)
	}
	if reqs[0].Path != "/compatible-mode/v1/embeddings" || len(reqs[0].Body["input"].([]any)) != 10 || reqs[0].Body["dimensions"] != float64(1024) {
		t.Fatalf("request %s %v", reqs[0].Path, reqs[0].Body)
	}
}

func TestSpeechDownloadsAudio(t *testing.T) {
	var f *fake
	f = newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/services/aigc/multimodal-generation/generation":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"audio": map[string]any{"url": f.URL + "/oss/a.wav"}},
				"usage": map[string]any{"input_tokens": 5, "output_tokens": 40, "total_tokens": 45}})
		case "/oss/a.wav":
			if r.Header.Get("Authorization") != "" {
				t.Error("key sent to the download host")
			}
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = w.Write([]byte("RIFF-qwen"))
		}
	})
	c := newClient(t, f)
	resp, err := c.Speech(context.Background(), llm.SpeechReq{Model: "qwen3-tts-flash", Text: "hello", Language: "English"})
	if err != nil {
		t.Fatal(err)
	}
	if string(resp.Audio) != "RIFF-qwen" || resp.URL == "" || resp.Usage.TotalTokens != 45 {
		t.Fatalf("resp %+v", resp)
	}
	in := f.all()[0].Body["input"].(map[string]any)
	if in["voice"] != "Cherry" || in["language_type"] != "English" || in["text"] != "hello" {
		t.Fatalf("input %v", in)
	}
}

func TestTranscribeASR(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]any{"choices": []any{map[string]any{"message": map[string]any{
			"role": "assistant", "content": "ni hao", "annotations": []any{map[string]any{"language": "zh"}}}}},
			"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "seconds": 3}})
	})
	c := newClient(t, f)
	resp, err := c.Transcribe(context.Background(), llm.TranscribeReq{Model: "qwen3-asr-flash", Audio: []byte("ID3"),
		Filename: "a.mp3", Prompt: "names: Lin", Language: "zh"})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text != "ni hao" || resp.Language != "zh" || resp.Duration != 3 {
		t.Fatalf("resp %+v", resp)
	}
	r := f.all()[0]
	msgs := r.Body["messages"].([]any)
	audio := msgs[1].(map[string]any)["content"].([]any)[0].(map[string]any)["input_audio"].(map[string]any)["data"].(string)
	if r.Path != "/compatible-mode/v1/chat/completions" || !strings.HasPrefix(audio, "data:audio/mpeg;base64,") ||
		r.Body["asr_options"].(map[string]any)["language"] != "zh" {
		t.Fatalf("request %s %v", r.Path, r.Body)
	}
}

func TestRerank(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]any{"request_id": "r1",
			"output": map[string]any{"results": []any{
				map[string]any{"index": 2, "relevance_score": 0.91, "document": map[string]any{"text": "refund steps"}},
				map[string]any{"index": 0, "relevance_score": 0.12},
			}},
			"usage": map[string]any{"total_tokens": 42}})
	})
	c := newClient(t, f)
	docs := []string{"cats", "shipping", "refund steps"}
	resp, err := c.Rerank(context.Background(), llm.RerankReq{Model: "qwen3-rerank", Query: "refund", Documents: docs,
		TopN: 2, ReturnDocuments: true, Instruct: "Find refund help", Extra: map[string]any{"fps": 1}})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Results) != 2 || resp.Results[0].Index != 2 || resp.Results[0].Score != 0.91 || resp.Results[0].Document != "refund steps" ||
		resp.Results[1].Document != "cats" || resp.Usage.TotalTokens != 42 || resp.Provider != "qwen" {
		t.Fatalf("resp %+v", resp)
	}
	r := f.all()[0]
	in := r.Body["input"].(map[string]any)
	pm := r.Body["parameters"].(map[string]any)
	if r.Path != "/api/v1/services/rerank/text-rerank/text-rerank" || in["query"] != "refund" || len(in["documents"].([]any)) != 3 ||
		pm["top_n"] != float64(2) || pm["return_documents"] != true || pm["instruct"] != "Find refund help" || pm["fps"] != float64(1) {
		t.Fatalf("request %s %v", r.Path, r.Body)
	}
	many := make([]string, 501)
	for i := range many {
		many[i] = "d"
	}
	if _, err := c.Rerank(context.Background(), llm.RerankReq{Model: "qwen3-rerank", Query: "q", Documents: many}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("501 documents: %v", err)
	}
	if len(f.all()) != 1 {
		t.Fatal("over-limit request reached the network")
	}
}

func TestQwenImageSyncAndEdit(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/services/aigc/multimodal-generation/generation" {
			http.NotFound(w, r)
			return
		}
		writeJSON(w, 200, map[string]any{"output": map[string]any{"choices": []any{map[string]any{"message": map[string]any{
			"content": []any{map[string]any{"image": "https://oss/q.png"}}}}}}})
	})
	c := newClient(t, f)
	resp, err := c.GenerateImage(context.Background(), llm.ImageReq{Model: "qwen-image-2.0", Prompt: "a cat", Size: "1024x1024", N: 1})
	if err != nil || len(resp.Images) != 1 || resp.Images[0].URL != "https://oss/q.png" {
		t.Fatalf("%v %+v", err, resp)
	}
	b := f.all()[0].Body
	msg := b["input"].(map[string]any)["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if len(msg) != 1 || msg[0].(map[string]any)["text"] != "a cat" || b["parameters"].(map[string]any)["size"] != "1024*1024" ||
		f.all()[0].Header.Get("X-Dashscope-Async") != "" {
		t.Fatalf("body %v", b)
	}
	_, err = c.GenerateImage(context.Background(), llm.ImageReq{Model: "qwen-image-2.0", Prompt: "make it blue",
		Inputs: []llm.ImageInput{{URL: "https://x/1.png"}, {Data: []byte("png"), MIMEType: "image/png"}}})
	if err != nil {
		t.Fatal(err)
	}
	msg = f.all()[1].Body["input"].(map[string]any)["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if len(msg) != 3 || msg[0].(map[string]any)["image"] != "https://x/1.png" ||
		!strings.HasPrefix(msg[1].(map[string]any)["image"].(string), "data:image/png;base64,") || msg[2].(map[string]any)["text"] != "make it blue" {
		t.Fatalf("edit content %v", msg)
	}
	if _, err := c.GenerateImage(context.Background(), llm.ImageReq{Model: "qwen-image-2.0", Prompt: "x", Mask: &llm.ImageInput{URL: "u"}}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("mask: %v", err)
	}
}

func newProvider(t *testing.T, f *fake) *qwen.Provider {
	t.Helper()
	p, err := qwen.New(qwen.Config{APIKey: "k", BaseURL: f.URL + "/compatible-mode/v1", NativeBaseURL: f.URL + "/api/v1",
		HTTPClient: f.Client(), ImagePollInterval: time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestVideoLifecycle(t *testing.T) {
	var polls atomic.Int32
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/api/v1/services/aigc/video-generation/video-synthesis":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "v-1", "task_status": "PENDING"}})
		case r.URL.Path == "/api/v1/tasks/v-1":
			if polls.Add(1) < 2 {
				writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "v-1", "task_status": "RUNNING"}})
				return
			}
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "v-1", "task_status": "SUCCEEDED", "video_url": "https://oss/v.mp4"}})
		default:
			http.NotFound(w, r)
		}
	})
	p := newProvider(t, f)
	yes := true
	task, err := p.CreateVideo(context.Background(), qwen.VideoReq{Model: "wan2.7-i2v", Prompt: "waves", Resolution: qwen.Resolution720P, Duration: 5, Watermark: &yes,
		Media: []qwen.VideoMedia{{Type: qwen.MediaFirstFrame, URL: "https://x/a.png"}, {Type: qwen.MediaLastFrame, URL: "https://x/b.png"}}})
	if err != nil || task.ID != "v-1" || task.Status != llm.TaskPending {
		t.Fatalf("%v %+v", err, task)
	}
	r := f.all()[0]
	media := r.Body["input"].(map[string]any)["media"].([]any)
	params := r.Body["parameters"].(map[string]any)
	if r.Header.Get("X-Dashscope-Async") != "enable" || len(media) != 2 || media[1].(map[string]any)["type"] != "last_frame" ||
		params["resolution"] != "720P" || params["duration"] != float64(5) || params["watermark"] != true {
		t.Fatalf("request %v %v", r.Header, r.Body)
	}
	done, err := p.WaitVideo(context.Background(), "wan2.7-i2v", task.ID)
	if err != nil || done.Status != llm.TaskSucceeded || done.VideoURL != "https://oss/v.mp4" {
		t.Fatalf("%v %+v", err, done)
	}
	if _, err := p.CreateVideo(context.Background(), qwen.VideoReq{Model: "wan2.7-t2v"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("empty: %v", err)
	}
}

func TestChatOptions(t *testing.T) {
	req := llm.ChatReq{Extra: map[string]any{"keep": 1}}
	qwen.ChatOptions{EnableSearch: true, SearchStrategy: qwen.SearchAgent, TopK: 20, HighResolutionImages: true}.Apply(&req)
	if req.Extra["keep"] != 1 || req.Extra["enable_search"] != true || req.Extra["top_k"] != 20 || req.Extra["vl_high_resolution_images"] != true ||
		req.Extra["search_options"].(map[string]any)["search_strategy"] != "agent" {
		t.Fatalf("%v", req.Extra)
	}
}

func TestQwenExtensionsOnTheWire(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/chat/completions"):
			writeJSON(w, 200, map[string]any{"id": "c", "model": "qwen-plus", "choices": []any{map[string]any{"index": 0, "finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": "ok"}}}})
		case r.URL.Path == "/compatible-mode/v1/responses":
			writeJSON(w, 200, map[string]any{"id": "resp_1", "status": "completed"})
		case r.URL.Path == "/api/v1/services/audio/tts/customization":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"voice_id": "v-1", "voice_list": []any{map[string]any{"voice_id": "v-1", "target_model": "m", "status": "OK"}}, "base_resp": map[string]any{"status_code": 0}}})
		case r.URL.Path == "/api/v1/tasks" && r.Method == http.MethodGet:
			writeJSON(w, 200, map[string]any{"total": 1, "data": []any{map[string]any{"task_id": "t1", "status": "SUCCEEDED", "model_name": "wan", "gmt_create": 1766000000000}}})
		case r.URL.Path == "/api/v1/tasks/t1/cancel":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "t1", "task_status": "CANCELED"}})
		case strings.HasSuffix(r.URL.Path, "/image-synthesis"):
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "t1", "task_status": "PENDING"}})
		default:
			http.NotFound(w, r)
		}
	})
	c := newClient(t, f)
	ctx := context.Background()
	req := llm.ChatReq{Model: "qwen-mt-plus", Messages: []llm.Message{llm.User("hi"), qwen.Partial("Dear")}}
	qwen.ChatOptions{PreserveThinking: true, PromptCache: &qwen.PromptCache{Mode: qwen.CacheExplicit, TTL: "1h"},
		Translation: &qwen.Translation{TargetLang: "French", Terms: []qwen.TermPair{{Source: "a", Target: "b"}}}}.Apply(&req)
	if _, err := c.Chat(ctx, req); err != nil {
		t.Fatal(err)
	}
	b := f.all()[0].Body
	last := b["messages"].([]any)[1].(map[string]any)
	to := b["translation_options"].(map[string]any)
	if last["partial"] != true || b["preserve_thinking"] != true || b["prompt_cache_options"].(map[string]any)["ttl"] != "1h" ||
		to["source_lang"] != "auto" || to["target_lang"] != "French" || to["terms"].([]any)[0].(map[string]any)["target"] != "b" {
		t.Fatalf("body %v", b)
	}
	p := newProvider(t, f)
	if raw, err := p.Responses(ctx, map[string]any{"model": "qwen-plus", "input": "hi"}); err != nil || !strings.Contains(string(raw), "resp_1") {
		t.Fatalf("%v %s", err, raw)
	}
	v, err := p.CreateVoice(ctx, qwen.CloneVoiceReq{TargetModel: "m", Prefix: "mine", Audio: []byte("wav"), Language: "en"})
	if err != nil || v.ID != "v-1" {
		t.Fatalf("%v %+v", err, v)
	}
	in := f.all()[len(f.all())-1].Body["input"].(map[string]any)
	if in["action"] != "create_voice" || !strings.HasPrefix(in["audio"].(map[string]any)["data"].(string), "data:audio/wav;base64,") {
		t.Fatalf("voice %v", in)
	}
	if vs, err := p.ListVoices(ctx, "mine"); err != nil || len(vs) != 1 {
		t.Fatalf("%v %+v", err, vs)
	}
	task, err := p.SubmitTask(ctx, qwen.TaskReq{Model: "wanx-style-repaint-v1", Path: qwen.PathImageEdit, Input: map[string]any{"image_url": "u"}})
	if err != nil || task.ID != "t1" || task.Status != llm.TaskPending {
		t.Fatalf("%v %+v", err, task)
	}
	if err := p.CancelTask(ctx, "wan", "t1"); err != nil {
		t.Fatal(err)
	}
	list, err := p.ListTasks(ctx, qwen.TaskListReq{Status: "SUCCEEDED", PageSize: 5})
	if err != nil || list.Total != 1 || list.Tasks[0].ID != "t1" {
		t.Fatalf("%v %+v", err, list)
	}
	if q := f.all()[len(f.all())-1]; q.Path != "/api/v1/tasks" {
		t.Fatalf("list path %s", q.Path)
	}
}

func TestQwenMediaEndpoints(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/services/audio/tts/SpeechSynthesizer":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"audio": map[string]any{"data": "UklGRg=="}}})
		case "/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"embeddings": []any{map[string]any{"index": 0, "type": "image", "embedding": []float64{0.1, 0.2}}}}, "usage": map[string]any{"input_tokens": 5, "total_tokens": 5}})
		case "/api/v1/services/aigc/multimodal-generation/generation":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"choices": []any{map[string]any{"message": map[string]any{
				"content": []any{map[string]any{"text": "INVOICE 42"}}, "ocr_result": map[string]any{"processed_text": "INVOICE 42"}}}}}, "usage": map[string]any{"total_tokens": 9}})
		default:
			http.NotFound(w, r)
		}
	})
	p := newProvider(t, f)
	ctx := context.Background()
	sp, err := p.Speech(ctx, llm.SpeechReq{Model: "qwen-audio-3.1-tts-flash", Text: "hi", Voice: "v", Format: llm.AudioWAV, Speed: 1.2, Instructions: "calm", Language: "en"})
	if err != nil || len(sp.Audio) == 0 {
		t.Fatalf("%v %+v", err, sp)
	}
	in := f.all()[0].Body["input"].(map[string]any)
	if in["format"] != "wav" || in["rate"] != 1.2 || in["instruction"] != "calm" || in["language_hints"].([]any)[0] != "en" || in["language_type"] != nil {
		t.Fatalf("speech input %v", in)
	}
	mm, err := p.EmbedMultimodal(ctx, qwen.MultimodalEmbedReq{Model: "qwen3-vl-embedding", Contents: []qwen.EmbedContent{{Image: "https://x/a.png"}}, Dimension: 512, Fusion: true})
	if err != nil || len(mm.Vectors) != 1 || mm.Types[0] != "image" {
		t.Fatalf("%v %+v", err, mm)
	}
	pr := f.all()[1].Body["parameters"].(map[string]any)
	if pr["dimension"] != float64(512) || pr["enable_fusion"] != true {
		t.Fatalf("embed params %v", pr)
	}
	ocr, err := p.OCR(ctx, qwen.OCRReq{Model: "qwen3.5-ocr", Image: []byte("png"), Task: qwen.OCRKeyInformationExtraction, ResultSchema: map[string]any{"total": ""}, EnableRotate: true})
	if err != nil || ocr.Text != "INVOICE 42" || !strings.Contains(string(ocr.Result), "INVOICE") {
		t.Fatalf("%v %+v", err, ocr)
	}
	b := f.all()[2].Body
	opts := b["parameters"].(map[string]any)["ocr_options"].(map[string]any)
	img := b["input"].(map[string]any)["messages"].([]any)[0].(map[string]any)["content"].([]any)[0].(map[string]any)
	if opts["task"] != "key_information_extraction" || opts["task_config"].(map[string]any)["result_schema"] == nil ||
		!strings.HasPrefix(img["image"].(string), "data:image/png;base64,") || img["enable_rotate"] != true {
		t.Fatalf("ocr body %v", b)
	}
	if text, err := p.UnderstandAudio(ctx, qwen.AudioUnderstandReq{Model: "qwen-audio-3.1-understanding", Prompt: "what is said?", AudioURL: "https://x/a.mp3", Format: "mp3", SampleRate: 16000}); err != nil || text != "INVOICE 42" {
		t.Fatalf("%v %q", err, text)
	}
	if _, err := p.OCR(ctx, qwen.OCRReq{Model: "m"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("empty ocr: %v", err)
	}
}

func TestBatchFilesAndAudioGeneration(t *testing.T) {
	batch := map[string]any{"id": "batch_1", "object": "batch", "endpoint": "/v1/embeddings", "input_file_id": "file-in", "output_file_id": "file-out", "error_file_id": "file-err",
		"status": "completed", "created_at": 1766000000, "request_counts": map[string]any{"total": 3, "completed": 2, "failed": 1},
		"metadata": map[string]any{"ds_name": "nightly"}}
	var f *fake
	f = newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/compatible-mode/v1/batches":
			writeJSON(w, 200, batch)
		case r.URL.Path == "/compatible-mode/v1/batches/batch_1":
			writeJSON(w, 200, batch)
		case r.URL.Path == "/compatible-mode/v1/batches":
			writeJSON(w, 200, map[string]any{"object": "list", "data": []any{batch}, "has_more": true, "last_id": "batch_1"})
		case r.URL.Path == "/compatible-mode/v1/files":
			writeJSON(w, 200, map[string]any{"object": "list", "has_more": false, "data": []any{map[string]any{"id": "file-in", "bytes": 10, "created_at": 1766000000, "filename": "a.jsonl", "purpose": "batch", "status": "processed"}}})
		case r.URL.Path == "/api/v1/services/audio/tts/SpeechSynthesizer", r.URL.Path == "/api/v1/services/audio/music/generation":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"audio": map[string]any{"url": f.URL + "/dl/a.wav", "duration": 3.5}, "extra_info": map[string]any{"lyrics": "la la"}}})
		case r.URL.Path == "/dl/a.wav":
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = w.Write([]byte("RIFFdata"))
		default:
			http.NotFound(w, r)
		}
	})
	p := newProvider(t, f)
	ctx := context.Background()
	b, err := p.CreateBatchFromFile(ctx, qwen.BatchFileReq{InputFileID: "file-in", Endpoint: qwen.BatchEmbeddings, Window: 48 * time.Hour, Name: "nightly", CallbackURL: "https://x/cb"})
	if err != nil || b.OutputFileID != "file-out" || b.ErrorFileID != "file-err" || b.Status != llm.BatchCompleted || b.Failed != 1 {
		t.Fatalf("%v %+v", err, b)
	}
	body := f.all()[0].Body
	meta := body["metadata"].(map[string]any)
	if body["endpoint"] != "/v1/embeddings" || body["completion_window"] != "48h" || meta["ds_name"] != "nightly" || meta["ds_batch_finish_callback"] != "https://x/cb" {
		t.Fatalf("body %v", body)
	}
	if _, err := p.CreateBatchFromFile(ctx, qwen.BatchFileReq{InputFileID: "x", Endpoint: "/v1/other"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("endpoint: %v", err)
	}
	if g, err := p.GetBatchInfo(ctx, "batch_1"); err != nil || g.ID != "batch_1" {
		t.Fatalf("%v %+v", err, g)
	}
	page, err := p.ListBatches(ctx, qwen.BatchListReq{Limit: 5, Name: "night", Statuses: []llm.BatchStatus{llm.BatchCompleted, llm.BatchFailed}, CreatedAfter: time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)})
	if err != nil || len(page.Batches) != 1 || !page.HasMore || page.LastID != "batch_1" {
		t.Fatalf("%v %+v", err, page)
	}
	rq := f.all()[len(f.all())-1]
	_ = rq
	files, err := p.ListFiles(ctx, qwen.FileListReq{Purpose: llm.PurposeBatch, Limit: 10})
	if err != nil || len(files.Files) != 1 || files.Files[0].Purpose != llm.PurposeBatch {
		t.Fatalf("%v %+v", err, files)
	}
	ag, err := p.GenerateAudio(ctx, qwen.AudioGenReq{TextPrompt: "@voice1 says hi", References: []qwen.Reference{{URL: "https://x/v.wav"}, {Data: []byte("w")}}, Format: llm.AudioMP3, Rate: 1.5})
	if err != nil || string(ag.Audio) != "RIFFdata" || ag.Duration != 3.5 {
		t.Fatalf("%v %+v", err, ag)
	}
	in := f.all()[len(f.all())-2].Body
	input := in["input"].(map[string]any)
	if in["model"] != qwen.ModelAudioGen || input["text_prompt"] != "@voice1 says hi" || len(input["references"].([]any)) != 2 || input["format"] != "mp3" || input["rate"] != 1.5 {
		t.Fatalf("audio body %v", in)
	}
	mu, err := p.GenerateMusic(ctx, qwen.MusicReq{Prompt: "jazz", Instrumental: true, Gender: qwen.GenderMale})
	if err != nil || mu.Lyrics != "la la" {
		t.Fatalf("%v %+v", err, mu)
	}
	if _, err := p.GenerateMusic(ctx, qwen.MusicReq{}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("empty music: %v", err)
	}
}

func TestNativeChat(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-DashScope-SSE") == "enable" {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, ev := range []string{
				`{"output":{"choices":[{"finish_reason":"null","message":{"role":"assistant","reasoning_content":"think "}}]},"request_id":"r1"}`,
				`{"output":{"choices":[{"finish_reason":"null","message":{"content":"Hel","tool_calls":[{"index":0,"id":"c1","function":{"name":"get_weather","arguments":"{\"ci"}}]}}]},"request_id":"r1"}`,
				`{"output":{"choices":[{"finish_reason":"null","message":{"content":"lo","tool_calls":[{"index":0,"function":{"arguments":"ty\":1}"}}]}}]},"request_id":"r1"}`,
				`{"output":{"choices":[{"finish_reason":"stop","message":{"content":""}}]},"usage":{"input_tokens":5,"output_tokens":7,"total_tokens":12,"output_tokens_details":{"reasoning_tokens":3}},"request_id":"r1"}`,
			} {
				fmt.Fprintf(w, "id:1\nevent:result\ndata:%s\n\n", ev)
			}
			return
		}
		writeJSON(w, 200, map[string]any{"request_id": "r2", "output": map[string]any{"choices": []any{map[string]any{"finish_reason": "tool_calls",
			"message": map[string]any{"role": "assistant", "content": []any{map[string]any{"text": "ok"}}, "reasoning_content": "hmm",
				"tool_calls": []any{map[string]any{"id": "c9", "type": "function", "function": map[string]any{"name": "f", "arguments": "{}"}}}}}}},
			"usage": map[string]any{"input_tokens": 3, "output_tokens": 4, "prompt_tokens_details": map[string]any{"cached_tokens": 2}}})
	})
	p := newProvider(t, f)
	ctx := context.Background()
	req := llm.ChatReq{Model: "qwen3.7-plus", MaxTokens: 50, Messages: []llm.Message{llm.System("s"), llm.UserParts(llm.Text("look"), llm.ImageURL("https://x/a.png")), qwen.Partial("Dear"), llm.ToolResult(llm.ToolCall{ID: "c0", Name: "f"}, "sunny")},
		Tools:     []llm.Tool{{Name: "f", Parameters: map[string]any{"type": "object"}}},
		Reasoning: &llm.Reasoning{Effort: llm.EffortLow, BudgetTokens: 100}}
	qwen.ChatOptions{EnableSearch: true, SearchStrategy: qwen.SearchAgent, Citations: true}.Apply(&req)
	resp, err := p.ChatNative(ctx, req, qwen.NativeOptions{InspectInput: true})
	if err != nil || resp.Text() != "ok" || resp.FinishReason != llm.FinishToolCalls || len(resp.Message.ToolCalls) != 1 || resp.Usage.CachedInputTokens != 2 || resp.Usage.TotalTokens != 7 {
		t.Fatalf("%v %+v", err, resp)
	}
	r := f.all()[0]
	params := r.Body["parameters"].(map[string]any)
	msgs := r.Body["input"].(map[string]any)["messages"].([]any)
	user := msgs[1].(map[string]any)["content"].([]any)
	so := params["search_options"].(map[string]any)
	if r.Path != "/api/v1/services/aigc/multimodal-generation/generation" || params["result_format"] != "message" || params["enable_thinking"] != true || params["thinking_budget"] != float64(100) ||
		params["reasoning_effort"] != nil || params["enable_search"] != true || so["enable_citation"] != true || so["enable_source"] != true ||
		user[1].(map[string]any)["image"] != "https://x/a.png" || msgs[2].(map[string]any)["partial"] != true || r.Header.Get("X-DashScope-DataInspection") != `{"input":"cip"}` ||
		len(params["tools"].([]any)) != 1 {
		t.Fatalf("request %v %v", r.Path, r.Body)
	}
	if _, err := p.ChatNative(ctx, llm.ChatReq{Model: "qwen-plus", Messages: []llm.Message{llm.User("x")}}, qwen.NativeOptions{}); err != nil {
		t.Fatal(err)
	}
	if got := f.all()[1].Path; got != "/api/v1/services/aigc/text-generation/generation" {
		t.Fatalf("qwen-plus endpoint %s", got)
	}
	var text, reasoning, args string
	var fin llm.FinishReason
	var usage *llm.Usage
	for ev, err := range p.ChatNativeStream(ctx, llm.ChatReq{Model: "qwen-plus", Messages: []llm.Message{llm.User("x")}}, qwen.NativeOptions{}) {
		if err != nil {
			t.Fatal(err)
		}
		text += ev.TextDelta
		reasoning += ev.ReasoningDelta
		if ev.ToolCall != nil {
			args += ev.ToolCall.ArgumentsDelta
		}
		if ev.FinishReason != "" {
			fin, usage = ev.FinishReason, ev.Usage
		}
	}
	sb := f.all()[2].Body["parameters"].(map[string]any)
	if text != "Hello" || reasoning != "think " || args != `{"city":1}` || fin != llm.FinishStop || usage == nil || usage.ReasoningTokens != 3 || sb["stream"] != true || sb["incremental_output"] != true {
		t.Fatalf("stream text=%q reasoning=%q args=%q fin=%s usage=%+v params=%v", text, reasoning, args, fin, usage, sb)
	}
}

func TestSpeechStreamMiniMaxAndTagging(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/api/v1/services/audio/tts/SpeechSynthesizer" && r.Header.Get("X-DashScope-SSE") == "enable":
			w.Header().Set("Content-Type", "text/event-stream")
			for _, c := range []string{"YWI=", "Y2Q="} {
				fmt.Fprintf(w, "data:{\"output\":{\"type\":\"sentence-synthesis\",\"audio\":{\"data\":%q}}}\n\n", c)
			}
			fmt.Fprint(w, "data:{\"output\":{\"finish_reason\":\"stop\",\"audio\":{\"data\":\"\"}}}\n\n")
		case r.URL.Path == "/api/v1/services/aigc/multimodal-generation/generation":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"base_resp": map[string]any{"status_code": 0}, "data": map[string]any{"audio": "https://" + r.Host + "/dl/m.mp3"}}})
		case r.URL.Path == "/dl/m.mp3":
			w.Header().Set("Content-Type", "audio/mpeg")
			_, _ = w.Write([]byte("MP3"))
		case r.URL.Path == "/api/v1/services/audio/asr/transcription":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "tg1", "task_status": "PENDING"}})
		case r.URL.Path == "/api/v1/tasks/tg1":
			writeJSON(w, 200, map[string]any{"output": map[string]any{"task_id": "tg1", "task_status": "SUCCEEDED", "transcription_url": "https://" + r.Host + "/dl/tags.json"}})
		case r.URL.Path == "/dl/tags.json":
			_, _ = w.Write([]byte(`{"transcripts":[{"channel_id":0}]}`))
		default:
			http.NotFound(w, r)
		}
	})
	p := newProvider(t, f)
	ctx := context.Background()
	var got string
	for chunk, err := range p.SpeechStream(ctx, llm.SpeechReq{Model: "qwen-audio-3.1-tts-flash", Text: "hi", Voice: "v"}) {
		if err != nil {
			t.Fatal(err)
		}
		got += string(chunk)
	}
	if got != "abcd" {
		t.Fatalf("stream %q", got)
	}
	sp, err := p.Speech(ctx, llm.SpeechReq{Model: "MiniMax/speech-2.8-turbo", Text: "hello", Voice: "v1", Speed: 1.1, Format: llm.AudioMP3})
	if err != nil || string(sp.Audio) != "MP3" {
		t.Fatalf("%v %+v", err, sp)
	}
	in := f.all()[1].Body["input"].(map[string]any)
	if in["voice_setting"].(map[string]any)["voice_id"] != "v1" || in["output_format"] != "url" || in["audio_setting"].(map[string]any)["format"] != "mp3" {
		t.Fatalf("minimax input %v", in)
	}
	tags, err := p.TagAudio(ctx, qwen.AudioTagReq{FileURL: "https://x/a.mp3", SeparateSources: true})
	if err != nil || !strings.Contains(string(tags), "transcripts") {
		t.Fatalf("%v %s", err, tags)
	}
	if _, err := p.TagAudio(ctx, qwen.AudioTagReq{}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("empty: %v", err)
	}
}

func TestRealtimeSession(t *testing.T) {
	var auth, query string
	var got []map[string]any
	var mu sync.Mutex
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth, query = r.Header.Get("Authorization"), r.URL.RawQuery
		if r.URL.Path != "/api-ws/v1/realtime" {
			http.NotFound(w, r)
			return
		}
		c, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer c.CloseNow()
		ctx := r.Context()
		write := func(v any) {
			b, _ := json.Marshal(v)
			_ = c.Write(ctx, websocket.MessageText, b)
		}
		write(map[string]any{"type": "session.created", "session": map[string]any{"id": "s1"}})
		for {
			_, data, err := c.Read(ctx)
			if err != nil {
				return
			}
			var m map[string]any
			_ = json.Unmarshal(data, &m)
			mu.Lock()
			got = append(got, m)
			mu.Unlock()
			switch m["type"] {
			case "input_text_buffer.append":
				write(map[string]any{"type": "response.audio.delta", "delta": base64.StdEncoding.EncodeToString([]byte("pcm1"))})
				write(map[string]any{"type": "response.function_call_arguments.done", "call_id": "c1", "name": "f", "arguments": "{}"})
				write(map[string]any{"type": "response.done", "response": map[string]any{"status": "completed", "usage": map[string]any{"total_tokens": 9, "input_tokens": 4, "output_tokens": 5}}})
				write(map[string]any{"type": "error", "error": map[string]any{"type": "invalid_request_error", "code": "bad", "message": "nope"}})
			case "session.finish":
				write(map[string]any{"type": "session.finished"})
			}
		}
	}))
	defer srv.Close()
	p, err := qwen.New(qwen.Config{APIKey: "rt-key", BaseURL: srv.URL + "/compatible-mode/v1", NativeBaseURL: srv.URL + "/api/v1", HTTPClient: srv.Client()})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	s, err := p.Realtime(ctx, qwen.RealtimeOpts{Model: "qwen3-tts-flash-realtime"})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Update(ctx, map[string]any{"voice": "Cherry"}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendText(ctx, "hi"); err != nil {
		t.Fatal(err)
	}
	if err := s.Finish(ctx); err != nil {
		t.Fatal(err)
	}
	var types []qwen.RealtimeEventType
	var audio string
	var usage *llm.Usage
	var tool *llm.ToolCall
	var evErr *llm.Error
	for ev, err := range s.Events(ctx) {
		if err != nil {
			t.Fatal(err)
		}
		types = append(types, ev.Type)
		audio += string(ev.Audio)
		if ev.Usage != nil {
			usage = ev.Usage
		}
		if ev.ToolCall != nil {
			tool = ev.ToolCall
		}
		if ev.Err != nil {
			evErr = ev.Err
		}
	}
	if auth != "Bearer rt-key" || query != "model=qwen3-tts-flash-realtime" || audio != "pcm1" || usage == nil || usage.TotalTokens != 9 ||
		tool == nil || tool.ID != "c1" || evErr == nil || evErr.Code != "bad" || types[0] != qwen.EventSessionCreated || types[len(types)-1] != qwen.EventSessionFinished {
		t.Fatalf("auth=%q query=%q audio=%q usage=%+v tool=%+v err=%+v types=%v", auth, query, audio, usage, tool, evErr, types)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(got) != 3 || got[0]["type"] != "session.update" || got[0]["session"].(map[string]any)["voice"] != "Cherry" || got[1]["text"] != "hi" || got[0]["event_id"] == "" {
		t.Fatalf("client events %v", got)
	}
	if _, err := p.Realtime(ctx, qwen.RealtimeOpts{}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("no model: %v", err)
	}
}
