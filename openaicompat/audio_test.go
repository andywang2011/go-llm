package openaicompat_test

import (
	"context"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"strings"
	"testing"

	llm "github.com/andywang2011/go-llm"
)

// form parses a recorded multipart request into fields and file names.
func form(t *testing.T, r recorded) (fields map[string]string, files map[string]string) {
	t.Helper()
	_, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		t.Fatal(err)
	}
	fields, files = map[string]string{}, map[string]string{}
	mr := multipart.NewReader(strings.NewReader(string(r.Body)), params["boundary"])
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			return fields, files
		}
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(part)
		if part.FileName() != "" {
			files[part.FormName()] = part.FileName()
			continue
		}
		fields[part.FormName()] += string(b)
	}
}

func TestSpeech(t *testing.T) {
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/audio/speech": func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "audio/mpeg")
			_, _ = w.Write([]byte("ID3-mp3-bytes"))
		},
	})
	c := newClient(t, newProvider(t, s, nil))
	resp, err := c.Speech(context.Background(), llm.SpeechReq{Model: "gpt-4o-mini-tts", Text: "Hello",
		Instructions: "warm and slow", Speed: 0.9})
	if err != nil {
		t.Fatal(err)
	}
	if string(resp.Audio) != "ID3-mp3-bytes" || resp.MIMEType != "audio/mpeg" || resp.Provider != "openaicompat" {
		t.Fatalf("resp %+v", resp)
	}
	b := s.last(t).json(t)
	if b["input"] != "Hello" || b["voice"] != "alloy" || b["response_format"] != "mp3" ||
		b["instructions"] != "warm and slow" || b["speed"] != 0.9 {
		t.Fatalf("body %v", b)
	}
}

func TestTranscribe(t *testing.T) {
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/audio/transcriptions": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"text": "hello there", "language": "english", "duration": 2.5,
				"segments": []any{map[string]any{"id": 0, "start": 0, "end": 1.2, "text": "hello", "avg_logprob": 0,
					"compression_ratio": 0, "no_speech_prob": 0, "seek": 0, "temperature": 0, "tokens": []int{}},
					map[string]any{"id": 1, "start": 1.2, "end": 2.5, "text": " there", "avg_logprob": 0,
						"compression_ratio": 0, "no_speech_prob": 0, "seek": 0, "temperature": 0, "tokens": []int{}}}})
		},
	})
	c := newClient(t, newProvider(t, s, nil))
	resp, err := c.Transcribe(context.Background(), llm.TranscribeReq{Model: "whisper-1", Audio: []byte("RIFF"),
		Filename: "call.wav", Language: "en", Prompt: "Acme Corp", Timestamps: true})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text != "hello there" || resp.Duration != 2.5 || len(resp.Segments) != 2 || resp.Segments[1].End != 2.5 {
		t.Fatalf("resp %+v", resp)
	}
	fields, files := form(t, s.last(t))
	if files["file"] != "call.wav" || fields["model"] != "whisper-1" || fields["language"] != "en" ||
		fields["prompt"] != "Acme Corp" || fields["response_format"] != "verbose_json" {
		t.Fatalf("fields %v files %v", fields, files)
	}
	if _, err := c.Transcribe(context.Background(), llm.TranscribeReq{Model: "whisper-1", URL: "https://x/a.mp3"}); err == nil {
		t.Fatal("URL-only audio must be rejected")
	}
}
