package gemini_test

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
)

func interactionReply(mime string, chunks ...string) map[string]any {
	content := []any{}
	for _, c := range chunks {
		content = append(content, map[string]any{"type": "audio", "mime_type": mime, "data": base64.StdEncoding.EncodeToString([]byte(c))})
	}
	return map[string]any{"steps": []any{map[string]any{"type": "model_output", "content": content}},
		"usage": map[string]any{"total_input_tokens": 12, "total_output_tokens": 75, "total_tokens": 87}}
}

func TestSpeechGemini3UsesInteractions(t *testing.T) {
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST /interactions": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, interactionReply("audio/wav", "RIFFwav"))
		},
	})
	c, _ := newClient(t, f, nil)
	resp, err := c.Speech(context.Background(), llm.SpeechReq{Model: "gemini-3.8-flash-tts", Text: "Hello there.", Voice: "Puck", Instructions: "cheerful and friendly"})
	if err != nil || string(resp.Audio) != "RIFFwav" || resp.MIMEType != "audio/wav" || resp.Usage.TotalTokens != 87 {
		t.Fatalf("%v %+v", err, resp)
	}
	r := f.last(t)
	in := r.Body["input"].([]any)[0].(map[string]any)
	text := in["content"].([]any)[0].(map[string]any)
	meta := text["annotations"].([]any)[0].(map[string]any)
	rf := r.Body["response_format"].(map[string]any)
	sc := r.Body["generation_config"].(map[string]any)["speech_config"].([]any)[0].(map[string]any)
	if !strings.HasSuffix(r.Path, "/v1beta/interactions") || in["type"] != "user_input" || text["text"] != "Hello there." ||
		meta["type"] != "speech_metadata" || meta["style"] != "cheerful and friendly" || rf["type"] != "audio" || rf["mime_type"] != "audio/wav" ||
		sc["voice"] != "Puck" || r.Header.Get("X-Goog-Api-Key") == "" {
		t.Fatalf("request %s %v", r.Path, r.Body)
	}
	// raw PCM chunks are joined and tagged with the rate
	f2 := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST /interactions": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, interactionReply("audio/l16", "ab", "cd"))
		},
	})
	c2, _ := newClient(t, f2, nil)
	resp, err = c2.Speech(context.Background(), llm.SpeechReq{Model: "gemini-3.8-flash-tts", Text: "x", Format: llm.AudioPCM})
	if err != nil || string(resp.Audio) != "abcd" || resp.MIMEType != "audio/pcm;rate=24000" || f2.last(t).Body["response_format"].(map[string]any)["mime_type"] != "audio/l16" {
		t.Fatalf("%v %+v", err, resp)
	}
	if _, err := c2.Speech(context.Background(), llm.SpeechReq{Model: "gemini-3.8-flash-tts", Text: "x", Format: llm.AudioMP3}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("mp3: %v", err)
	}
}

func TestSpeechDialogue(t *testing.T) {
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST /interactions": func(w http.ResponseWriter, _ *http.Request) { writeJSON(w, 200, interactionReply("audio/wav", "WAV")) },
	})
	_, p := newClient(t, f, nil)
	ctx := context.Background()
	resp, err := p.SpeechDialogue(ctx, gemini.DialogueReq{Model: "gemini-3.8-flash-tts",
		Voices: map[string]string{"Joe": "Puck", "Jane": "Kore"},
		Turns:  []gemini.DialogueTurn{{Speaker: "Joe", Text: "How are you?"}, {Speaker: "Jane", Text: "Fine <laugh>", Style: "amused"}}})
	if err != nil || string(resp.Audio) != "WAV" {
		t.Fatalf("%v %+v", err, resp)
	}
	b := f.last(t).Body
	content := b["input"].([]any)[0].(map[string]any)["content"].([]any)
	speakers := b["generation_config"].(map[string]any)["speech_config"].(map[string]any)["speakers"].([]any)
	meta := content[1].(map[string]any)["annotations"].([]any)[0].(map[string]any)
	if len(content) != 2 || meta["speaker"] != "Jane" || meta["style"] != "amused" || len(speakers) != 2 {
		t.Fatalf("body %v", b)
	}
	bad := []gemini.DialogueReq{
		{Model: "gemini-3.8-flash-tts", Voices: map[string]string{"A": "Puck"}, Turns: []gemini.DialogueTurn{{Speaker: "B", Text: "x"}}},
		{Model: "gemini-3.8-flash-tts", Voices: map[string]string{"A": "a", "B": "b", "C": "c"}, Turns: []gemini.DialogueTurn{{Speaker: "A", Text: "x"}}},
	}
	for i, r := range bad {
		if _, err := p.SpeechDialogue(ctx, r); !errors.Is(err, llm.ErrInvalidRequest) {
			t.Fatalf("bad[%d]: %v", i, err)
		}
	}
	if _, err := p.SpeechDialogue(ctx, gemini.DialogueReq{Model: "gemini-2.5-flash-preview-tts", Voices: map[string]string{"A": "a"}, Turns: []gemini.DialogueTurn{{Speaker: "A", Text: "x"}}}); !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("2.5: %v", err)
	}
}

func TestSpeechStream(t *testing.T) {
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST /interactions": func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, c := range []string{"ab", "cd"} {
				fmt.Fprintf(w, "data: {\"event_type\":\"step.delta\",\"delta\":{\"type\":\"audio\",\"data\":%q}}\n\n", base64.StdEncoding.EncodeToString([]byte(c)))
			}
			fmt.Fprint(w, "data: {\"event_type\":\"interaction.complete\"}\n\n")
		},
	})
	_, p := newClient(t, f, nil)
	var got string
	for chunk, err := range p.SpeechStream(context.Background(), llm.SpeechReq{Model: "gemini-3.8-flash-tts", Text: "x"}) {
		if err != nil {
			t.Fatal(err)
		}
		got += string(chunk)
	}
	b := f.last(t).Body
	if got != "abcd" || b["stream"] != true || b["response_format"].(map[string]any)["mime_type"] != "audio/l16" {
		t.Fatalf("got %q body %v", got, b)
	}
	for _, err := range p.SpeechStream(context.Background(), llm.SpeechReq{Model: "gemini-2.5-flash-preview-tts", Text: "x"}) {
		if !errors.Is(err, llm.ErrUnsupported) {
			t.Fatalf("2.5 stream: %v", err)
		}
	}
}
