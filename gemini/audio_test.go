package gemini_test

import (
	"context"
	"encoding/base64"
	"errors"
	"net/http"
	"strings"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
)

func TestSpeechWrapsPCMInWAV(t *testing.T) {
	pcm := []byte{1, 0, 2, 0, 3, 0}
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :generateContent": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, candidate(map[string]any{"inlineData": map[string]any{
				"mimeType": "audio/L16;codec=pcm;rate=16000", "data": base64.StdEncoding.EncodeToString(pcm)}}))
		},
	})
	c, _ := newClient(t, f, nil)
	ctx := context.Background()
	resp, err := c.Speech(ctx, llm.SpeechReq{Model: "gemini-2.5-flash-preview-tts", Text: "Have a nice day",
		Instructions: "Say cheerfully", Voice: "Puck", Language: "en-US"})
	if err != nil {
		t.Fatal(err)
	}
	if resp.MIMEType != "audio/wav" || string(resp.Audio[:4]) != "RIFF" || len(resp.Audio) != 44+len(pcm) {
		t.Fatalf("resp %+v", resp)
	}
	if want := gemini.WAV(pcm, 16000, 1); string(want) != string(resp.Audio) {
		t.Fatal("sample rate not taken from the MIME type")
	}
	body := f.last(t).Body
	text := body["contents"].([]any)[0].(map[string]any)["parts"].([]any)[0].(map[string]any)["text"]
	gc := body["generationConfig"].(map[string]any)
	voice := gc["speechConfig"].(map[string]any)["voiceConfig"].(map[string]any)["prebuiltVoiceConfig"].(map[string]any)["voiceName"]
	if text != "Say cheerfully: Have a nice day" || voice != "Puck" || gc["responseModalities"].([]any)[0] != "AUDIO" {
		t.Fatalf("body %v", body)
	}
	raw, err := c.Speech(ctx, llm.SpeechReq{Model: "tts", Text: "x", Format: "pcm"})
	if err != nil || string(raw.Audio) != string(pcm) || !strings.HasPrefix(raw.MIMEType, "audio/pcm") {
		t.Fatalf("%v %+v", err, raw)
	}
	if _, err := c.Speech(ctx, llm.SpeechReq{Model: "tts", Text: "x", Format: "mp3"}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("mp3: %v", err)
	}
}

func TestTranscribe(t *testing.T) {
	calls := 0
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :generateContent": func(w http.ResponseWriter, _ *http.Request) {
			calls++
			if calls == 1 {
				writeJSON(w, 200, candidate(map[string]any{"text": " hello world \n"}))
				return
			}
			writeJSON(w, 200, candidate(map[string]any{"text": `{"segments":[{"start":0,"end":1,"text":"hello"},{"start":1,"end":2.4,"text":"world"}]}`}))
		},
	})
	c, _ := newClient(t, f, nil)
	ctx := context.Background()
	resp, err := c.Transcribe(ctx, llm.TranscribeReq{Model: "gemini-2.5-flash", Audio: []byte("ID3"), Filename: "a.mp3", Language: "en"})
	if err != nil || resp.Text != "hello world" {
		t.Fatalf("%v %+v", err, resp)
	}
	parts := f.last(t).Body["contents"].([]any)[0].(map[string]any)["parts"].([]any)
	if parts[0].(map[string]any)["inlineData"].(map[string]any)["mimeType"] != "audio/mpeg" ||
		!strings.Contains(parts[1].(map[string]any)["text"].(string), "The language is en") {
		t.Fatalf("parts %v", parts)
	}
	resp, err = c.Transcribe(ctx, llm.TranscribeReq{Model: "gemini-2.5-flash", Audio: []byte("ID3"), Timestamps: true})
	if err != nil || resp.Text != "hello world" || len(resp.Segments) != 2 || resp.Duration != 2.4 {
		t.Fatalf("%v %+v", err, resp)
	}
}
