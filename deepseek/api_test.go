package deepseek_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
)

func jsonReply(w http.ResponseWriter, s string) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(s))
}

// form reads a multipart request into field values and file contents, and
// the order the fields arrived in.
func form(t *testing.T, r *http.Request) (fields map[string]string, files map[string]string, order []string) {
	t.Helper()
	mr, err := r.MultipartReader()
	if err != nil {
		t.Fatal(err)
	}
	fields, files = map[string]string{}, map[string]string{}
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			return
		}
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(part)
		order = append(order, part.FormName())
		if part.FileName() != "" {
			files[part.FormName()] = part.FileName() + "|" + string(b)
		} else {
			fields[part.FormName()] = string(b)
		}
	}
}

const fileJSON = `{"id":"file-api-1","object":"file","bytes":3,"created_at":1700000000,"filename":"a.pdf","purpose":"text_recognition","expires_at":1700003600}`

func TestFilesLifecycle(t *testing.T) {
	var uploads []map[string]string
	var orders [][]string
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/files":
			fields, files, order := form(t, r)
			fields["file"] = files["file"]
			uploads, orders = append(uploads, fields), append(orders, order)
			jsonReply(w, fileJSON)
		case r.Method == http.MethodGet && r.URL.Path == "/files":
			if r.URL.Query().Get("after") != "file-api-0" || r.URL.Query().Get("limit") != "5" ||
				r.URL.Query().Get("order") != "desc" || r.URL.Query().Get("purpose") != "user_data" {
				t.Errorf("query %v", r.URL.RawQuery)
			}
			jsonReply(w, `{"object":"list","data":[`+fileJSON+`],"first_id":"file-api-1","last_id":"file-api-1","has_more":true}`)
		case r.Method == http.MethodGet:
			jsonReply(w, fileJSON)
		case r.Method == http.MethodDelete:
			jsonReply(w, `{"id":"file-api-1","object":"file","deleted":true}`)
		}
	})
	c := newClient(t, f)
	ctx := context.Background()
	file, err := c.UploadFile(ctx, llm.FileUploadReq{Model: "deepseek-flash", Reader: strings.NewReader("pdf"), Filename: "a.pdf"})
	if err != nil || file.ID != "file-api-1" || file.Provider != "deepseek" || file.Bytes != 3 || file.ExpiresAt.Unix() != 1700003600 {
		t.Fatalf("%v %+v", err, file)
	}
	if uploads[0]["purpose"] != "text_recognition" || uploads[0]["file"] != "a.pdf|pdf" || orders[0][0] != "purpose" {
		t.Fatalf("upload %v %v", uploads, orders)
	}
	if _, err = c.UploadFile(ctx, llm.FileUploadReq{Model: "deepseek-flash", Reader: strings.NewReader("png"), Filename: "a.png"}); err != nil ||
		uploads[1]["purpose"] != "user_data" {
		t.Fatalf("image purpose %v %v", err, uploads)
	}
	if _, err = c.UploadFile(ctx, llm.FileUploadReq{Model: "deepseek-flash", Reader: strings.NewReader("pdf"), Filename: "a.pdf",
		Purpose: deepseek.PurposeRichLayout}); err != nil || uploads[2]["purpose"] != "rich_layout_recognition" {
		t.Fatalf("rich purpose %v %v", err, uploads)
	}
	got, err := c.GetFile(ctx, llm.FileRef{Model: "deepseek-flash", ID: "file-api-1"})
	if err != nil || got.Filename != "a.pdf" {
		t.Fatalf("%v %+v", err, got)
	}
	if err := c.DeleteFile(ctx, llm.FileRef{Model: "deepseek-flash", ID: "file-api-1"}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.FileContent(ctx, llm.FileRef{Model: "deepseek-flash", ID: "file-api-1"}); !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("content: %v", err)
	}

	p := newProvider(t, f)
	l, err := p.ListFiles(ctx, deepseek.ListFilesReq{After: "file-api-0", Limit: 5, Descending: true, Purpose: deepseek.PurposeUserData})
	if err != nil || len(l.Files) != 1 || !l.HasMore || l.LastID != "file-api-1" {
		t.Fatalf("%v %+v", err, l)
	}
	if _, err := p.ListFiles(ctx, deepseek.ListFilesReq{Limit: 1001}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("limit: %v", err)
	}
	if _, err := p.UploadFileExpiring(ctx, llm.FileUploadReq{Reader: strings.NewReader("x"), Filename: "x.txt"}, time.Minute); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("ttl: %v", err)
	}
	if _, err := p.UploadFileExpiring(ctx, llm.FileUploadReq{Reader: strings.NewReader("x"), Filename: "x.txt"}, 2*time.Hour); err != nil ||
		uploads[3]["expires_after[anchor]"] != "created_at" || uploads[3]["expires_after[seconds]"] != "7200" {
		t.Fatalf("expiry %v %v", err, uploads)
	}
}

func TestChatReferencesUploadedFile(t *testing.T) {
	f := newFake(t, okChat)
	_, err := newClient(t, f).Chat(context.Background(), llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{
		llm.UserParts(llm.Text("Summarize"), llm.FileRefPart(&llm.File{ID: "file-api-1", Filename: "a.pdf"}))}})
	if err != nil {
		t.Fatal(err)
	}
	part := f.body(0)["messages"].([]any)[0].(map[string]any)["content"].([]any)[1].(map[string]any)
	if part["type"] != "file" || part["file"].(map[string]any)["file_id"] != "file-api-1" {
		t.Fatalf("part %v", part)
	}
}

func TestSpeechAndTranscribe(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/tools/tts":
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = w.Write([]byte("RIFFfake"))
		case "/v1/tools/asr":
			_, files, _ := form(t, r)
			if files["file"] != "m.wav|PCM" {
				t.Errorf("asr file %q", files["file"])
			}
			jsonReply(w, `{"request_id":"r","text":"hello there","duration_ms":3200}`)
		}
	})
	c := newClient(t, f)
	ctx := context.Background()
	sp, err := c.Speech(ctx, llm.SpeechReq{Model: "deepseek-tts", Text: "Hello", Voice: deepseek.VoiceTide, Format: "pcm",
		Extra: map[string]any{"filter_markdown": false}})
	if err != nil || string(sp.Audio) != "RIFFfake" || sp.MIMEType != "audio/pcm" || sp.Provider != "deepseek" {
		t.Fatalf("%v %+v", err, sp)
	}
	b := f.body(0)
	if b["voice_id"] != "tide" || b["format"] != "pcm" || b["filter_markdown"] != false || b["text"] != "Hello" {
		t.Fatalf("tts body %v", b)
	}
	if _, err := c.Speech(ctx, llm.SpeechReq{Model: "deepseek-tts", Text: "x", Format: "mp3"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("mp3: %v", err)
	}
	rc, mime, err := newProvider(t, f).SpeechStream(ctx, llm.SpeechReq{Text: "Stream me"})
	if err != nil || mime != "audio/wav" {
		t.Fatalf("%v %s", err, mime)
	}
	data, _ := io.ReadAll(rc)
	rc.Close()
	if string(data) != "RIFFfake" || f.body(1)["format"] != "wav" {
		t.Fatalf("stream %q %v", data, f.body(1))
	}

	tr, err := c.Transcribe(ctx, llm.TranscribeReq{Model: "deepseek-asr", Audio: []byte("PCM"), Filename: "m.wav"})
	if err != nil || tr.Text != "hello there" || tr.Duration != 3.2 {
		t.Fatalf("%v %+v", err, tr)
	}
	if _, err := c.Transcribe(ctx, llm.TranscribeReq{Model: "deepseek-asr", Audio: []byte("PCM"), Timestamps: true}); !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("timestamps: %v", err)
	}
	if _, err := c.Transcribe(ctx, llm.TranscribeReq{Model: "deepseek-asr", URL: "https://x/a.wav"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("url: %v", err)
	}
}

func TestSearchFetchOCR(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/tools/search":
			jsonReply(w, `{"results":[{"rerank_score":2.4,"title":"T","url":"https://e.x","snippet":"s","summary":"S","content":"","site_name":null,"site_icon":null,"date":"2026-06-01T00:00:00+00:00","authority":3}]}`)
		case "/v1/tools/fetch":
			jsonReply(w, `{"title":"Docs","content":"# Hi"}`)
		case "/v1/tools/ocr":
			fields, files, order := form(t, r)
			if fields["purpose"] != "rich_layout_recognition" || files["file"] != "d.pdf|PDF" || order[0] != "purpose" {
				t.Errorf("ocr form %v %v %v", fields, files, order)
			}
			jsonReply(w, `{"id":"ocr-1","object":"ocr.result","created":1,"purpose":"rich_layout_recognition","page_count":2,"pages":[{"index":0,"text":"A","finish_reason":"stop"},{"index":1,"text":"B","finish_reason":"length"}],"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}`)
		}
	})
	p := newProvider(t, f)
	ctx := context.Background()
	res, err := p.Search(ctx, deepseek.SearchReq{Query: "site:go.dev release", Count: 5, NeedContent: true, OriginalQuestion: "q"})
	if err != nil || len(res) != 1 || res[0].RerankScore != 2.4 || res[0].SiteName != nil || res[0].Date == nil || res[0].Authority != 3 {
		t.Fatalf("%v %+v", err, res)
	}
	if b := f.body(0); b["query"] != "site:go.dev release" || b["count"] != float64(5) || b["need_content"] != true || b["ori_question"] != "q" {
		t.Fatalf("search body %v", b)
	}
	if _, err := p.Search(ctx, deepseek.SearchReq{Query: "  "}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("empty query: %v", err)
	}
	pg, err := p.Fetch(ctx, "https://example.com/a")
	if err != nil || pg.Title != "Docs" || pg.Content != "# Hi" {
		t.Fatalf("%v %+v", err, pg)
	}
	if _, err := p.Fetch(ctx, "ftp://x"); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("ftp: %v", err)
	}
	ocr, err := p.OCR(ctx, deepseek.OCRReq{Filename: "d.pdf", Data: []byte("PDF"), Purpose: deepseek.PurposeRichLayout})
	if err != nil || ocr.PageCount != 2 || ocr.Pages[1].FinishReason != "length" || ocr.Text() != "A\n\nB" || ocr.Usage.TotalTokens != 7 {
		t.Fatalf("%v %+v", err, ocr)
	}
	if _, err := p.OCR(ctx, deepseek.OCRReq{Filename: "d.pdf", Data: []byte("x"), Purpose: "user_data"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("purpose: %v", err)
	}
}

func TestMessagesAndResponsesRaw(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if r.Header.Get("Authorization") != "Bearer ds-key" || r.Header.Get("anthropic-beta") != "files-api-2025-04-14" && strings.Contains(r.URL.Path, "anthropic") {
			t.Errorf("headers %v", r.Header)
		}
		if body["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			if strings.Contains(r.URL.Path, "anthropic") {
				fmt.Fprint(w, "event: message_start\ndata: {\"type\":\"message_start\"}\n\n")
				fmt.Fprint(w, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n")
				fmt.Fprint(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
			} else {
				fmt.Fprint(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Hi\"}\n\n")
				fmt.Fprint(w, "event: response.completed\ndata: {\"type\":\"response.completed\"}\n\n")
			}
			return
		}
		if strings.Contains(r.URL.Path, "anthropic") {
			jsonReply(w, `{"id":"m","type":"message","role":"assistant","content":[{"type":"text","text":"Hello!"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":2}}`)
			return
		}
		jsonReply(w, `{"id":"r","object":"response","status":"completed","output":[]}`)
	})
	p := newProvider(t, f)
	ctx := context.Background()
	hdr := http.Header{"Anthropic-Beta": {"files-api-2025-04-14"}}
	raw, err := p.Messages(ctx, map[string]any{"model": "deepseek-flash", "max_tokens": 50,
		"messages": []any{map[string]any{"role": "user", "content": "hi"}}}, hdr)
	if err != nil || !strings.Contains(string(raw), "Hello!") || f.paths[0] != "/anthropic/v1/messages" {
		t.Fatalf("%v %s %v", err, raw, f.paths)
	}
	var events []string
	for ev, err := range p.MessagesStream(ctx, json.RawMessage(`{"model":"deepseek-flash","max_tokens":5,"messages":[]}`), hdr) {
		if err != nil {
			t.Fatal(err)
		}
		events = append(events, ev.Event)
	}
	if strings.Join(events, ",") != "message_start,content_block_delta,message_stop" || f.body(1)["stream"] != true {
		t.Fatalf("events %v", events)
	}
	raw, err = p.Responses(ctx, map[string]any{"model": "deepseek-flash", "input": "hi"}, nil)
	if err != nil || !strings.Contains(string(raw), `"completed"`) || f.paths[2] != "/responses" {
		t.Fatalf("%v %s %v", err, raw, f.paths)
	}
	n := 0
	for ev, err := range p.ResponsesStream(ctx, map[string]any{"model": "deepseek-flash", "input": "hi"}, nil) {
		if err != nil {
			t.Fatal(err)
		}
		n++
		_ = ev
	}
	if n != 2 {
		t.Fatalf("response events %d", n)
	}
	if _, err := p.Messages(ctx, "not an object", nil); err == nil {
		t.Fatal("a non-object body must fail")
	}
}

func TestLatestReminderRoleAndWebToolRules(t *testing.T) {
	f := newFake(t, okChat)
	c := newClient(t, f)
	ctx := context.Background()
	day := time.Date(2026, 11, 11, 0, 0, 0, 0, time.UTC)
	_, err := c.Chat(ctx, llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{
		deepseek.LatestReminder(day, "Wednesday", "Singapore", "Web", "English"), llm.User("What's new today?")}})
	if err != nil {
		t.Fatal(err)
	}
	m := f.body(0)["messages"].([]any)[0].(map[string]any)
	if m["role"] != "latest_reminder" || m["content"] != "2026-11-11,Wednesday,Singapore,Web,English" {
		t.Fatalf("reminder %v", m)
	}
	if got := deepseek.LatestReminder(day, "", "", "App", "English").Text(); got != "2026-11-11,Wednesday,,App,English" {
		t.Fatalf("default weekday %q", got)
	}
	// an unknown role is still rejected by the provider
	_, err = c.Chat(ctx, llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{{Role: "wizard", Parts: []llm.Part{llm.Text("x")}}}})
	if !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("unknown role: %v", err)
	}
	req := llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{llm.User("x")}}
	deepseek.ChatOptions{WebSearch: true, Title: true}.Apply(&req)
	if _, err := c.Chat(ctx, req); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("web tools with title: %v", err)
	}
	if len(f.paths) != 1 {
		t.Fatalf("rejected requests must not reach the network: %v", f.paths)
	}
}

func TestOCRErrorInsideOKBodyAndLimits(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		jsonReply(w, "\n\n"+`{"error":{"message":"Failed to recognize the file: the document has more than 1000 pages","type":"invalid_request_error","param":null,"code":"invalid_request_error"}}`)
	})
	p := newProvider(t, f)
	_, err := p.OCR(context.Background(), deepseek.OCRReq{Filename: "d.pdf", Data: []byte("x")})
	var le *llm.Error
	if !errors.As(err, &le) || le.StatusCode != 400 || !errors.Is(err, llm.ErrInvalidRequest) || !strings.Contains(le.Message, "1000 pages") {
		t.Fatalf("ocr error %v", err)
	}
	long := strings.Repeat("a", 10001)
	if _, err := p.Speech(context.Background(), llm.SpeechReq{Text: long}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("long text: %v", err)
	}
	if _, err := p.Transcribe(context.Background(), llm.TranscribeReq{Audio: make([]byte, 9<<20)}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("big audio: %v", err)
	}
	if len(f.paths) != 1 {
		t.Fatalf("only the OCR call may reach the network: %v", f.paths)
	}
}

func TestRawStreamErrorAndTextHelpers(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "event: message_start\ndata: {\"type\":\"message_start\"}\n\n")
		fmt.Fprint(w, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}\n\n")
		fmt.Fprint(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	})
	var seen []string
	var gotErr error
	for ev, err := range newProvider(t, f).MessagesStream(context.Background(), map[string]any{"model": "m"}, nil) {
		if err != nil {
			gotErr = err
			break
		}
		seen = append(seen, ev.Event)
	}
	var le *llm.Error
	if !errors.As(gotErr, &le) || le.Message != "busy" || le.Type != "overloaded_error" || len(seen) != 1 {
		t.Fatalf("stream error %v %v", gotErr, seen)
	}
	if got := deepseek.OutputText(json.RawMessage(`{"output":[{"type":"reasoning","content":[{"type":"reasoning_text","text":"hm"}]},{"type":"message","content":[{"type":"output_text","text":"Hi "},{"type":"output_text","text":"there"}]}]}`)); got != "Hi there" {
		t.Fatalf("OutputText %q", got)
	}
	if got := deepseek.MessageText(json.RawMessage(`{"content":[{"type":"thinking","thinking":"x"},{"type":"text","text":"Hello!"}]}`)); got != "Hello!" {
		t.Fatalf("MessageText %q", got)
	}
}
