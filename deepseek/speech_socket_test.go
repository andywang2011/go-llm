package deepseek_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
	"github.com/coder/websocket"
)

// ttsServer speaks the DeepSeek TTS protocol: one audio frame per text event,
// then a finish message once finish_text arrives.
func ttsServer(t *testing.T, finishCode string, query *http.Request) *httptest.Server {
	t.Helper()
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer ds-key" {
			http.Error(w, "no", http.StatusUnauthorized)
			return
		}
		*query = *r.Clone(context.Background())
		c, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer c.CloseNow()
		ctx := r.Context()
		for {
			_, data, err := c.Read(ctx)
			if err != nil {
				return
			}
			var ev struct{ Event, Text string }
			_ = json.Unmarshal(data, &ev)
			switch ev.Event {
			case "text":
				_ = c.Write(ctx, websocket.MessageBinary, []byte("AUDIO:"+ev.Text))
			case "finish_text":
				msg := `{"event":"finish","code":"` + finishCode + `","message":"done"}`
				_ = c.Write(ctx, websocket.MessageText, []byte(msg))
				_ = c.Close(websocket.StatusNormalClosure, "")
				return
			}
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func socketProvider(t *testing.T, srv *httptest.Server) *deepseek.Provider {
	t.Helper()
	p, err := deepseek.New(deepseek.Config{APIKey: "ds-key", BaseURL: srv.URL, HTTPClient: srv.Client()})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestSpeechSocketSession(t *testing.T) {
	var seen http.Request
	p := socketProvider(t, ttsServer(t, "success", &seen))
	ctx := context.Background()
	s, err := p.SpeechSocket(ctx, deepseek.SpeechSocketOpts{Voice: deepseek.VoiceTide, KeepMarkdown: true})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if s.MIMEType() != "audio/pcm" {
		t.Fatalf("mime %s", s.MIMEType())
	}
	go func() {
		_ = s.Send(ctx, "Hello, ")
		_ = s.Send(ctx, "world")
		_ = s.Finish(ctx)
	}()
	var got []string
	for frame, err := range s.Audio(ctx) {
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, string(frame))
	}
	if !slices.Equal(got, []string{"AUDIO:Hello, ", "AUDIO:world"}) {
		t.Fatalf("frames %v", got)
	}
	q := seen.URL.Query()
	if seen.URL.Path != "/v1/tools/tts" || q.Get("voice_id") != "tide" || q.Get("format") != "pcm" || q.Get("filter_markdown") != "false" {
		t.Fatalf("handshake %s", seen.URL)
	}
}

func TestSpeechChunksFeedsAStream(t *testing.T) {
	var seen http.Request
	p := socketProvider(t, ttsServer(t, "success", &seen))
	texts := slices.Values([]string{"one ", "two ", "three"})
	var out []string
	for frame, err := range p.SpeechChunks(context.Background(), deepseek.SpeechSocketOpts{Format: "opus"}, texts) {
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, string(frame))
	}
	if strings.Join(out, "|") != "AUDIO:one |AUDIO:two |AUDIO:three" || seen.URL.Query().Get("format") != "opus" {
		t.Fatalf("%v %s", out, seen.URL)
	}
}

func TestSpeechSocketErrors(t *testing.T) {
	var seen http.Request
	p := socketProvider(t, ttsServer(t, "content_filter", &seen))
	var gotErr error
	for _, err := range p.SpeechChunks(context.Background(), deepseek.SpeechSocketOpts{}, slices.Values([]string{"x"})) {
		if err != nil {
			gotErr = err
		}
	}
	var le *llm.Error
	if !errors.As(gotErr, &le) || le.Code != "content_filter" || !errors.Is(gotErr, llm.ErrContentFiltered) {
		t.Fatalf("finish error %v", gotErr)
	}
	if _, err := p.SpeechSocket(context.Background(), deepseek.SpeechSocketOpts{Format: "mp3"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("format: %v", err)
	}
	srv := ttsServer(t, "success", &seen)
	wrong, err := deepseek.New(deepseek.Config{APIKey: "wrong", BaseURL: srv.URL, HTTPClient: srv.Client()})
	if err != nil {
		t.Fatal(err)
	}
	_, err = wrong.SpeechSocket(context.Background(), deepseek.SpeechSocketOpts{})
	if !errors.Is(err, llm.ErrAuth) {
		t.Fatalf("handshake: %v", err)
	}
}
