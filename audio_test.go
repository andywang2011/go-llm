package llm_test

import (
	"context"
	"errors"
	"testing"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/llmtest"
)

func TestSpeechTranscribeRoundTrip(t *testing.T) {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake")}})
	ctx := context.Background()
	sp, err := c.Speech(ctx, llm.SpeechReq{Model: "tts", Text: "hello world", Voice: "alloy"})
	if err != nil || sp.Provider != "fake" || sp.MIMEType != "audio/wav" {
		t.Fatalf("%v %+v", err, sp)
	}
	tr, err := c.Transcribe(ctx, llm.TranscribeReq{Model: "stt", Audio: sp.Audio, Filename: "a.wav", Timestamps: true})
	if err != nil || tr.Text != "hello world" || len(tr.Segments) != 1 {
		t.Fatalf("%v %+v", err, tr)
	}
	if !c.Supports("x", llm.CapSpeech) || !c.Supports("x", llm.CapTranscribe) {
		t.Fatal("fake supports audio")
	}
	for _, err := range []error{
		func() error { _, err := c.Speech(ctx, llm.SpeechReq{Model: "tts"}); return err }(),
		func() error { _, err := c.Speech(ctx, llm.SpeechReq{Text: "x"}); return err }(),
		func() error { _, err := c.Transcribe(ctx, llm.TranscribeReq{Model: "stt"}); return err }(),
		func() error { _, err := c.EditImage(ctx, llm.ImageReq{Model: "img", Prompt: "x"}); return err }(),
		func() error {
			_, err := c.GenerateImage(ctx, llm.ImageReq{Model: "img", Prompt: "x", Inputs: []llm.ImageInput{{}}})
			return err
		}(),
	} {
		if !errors.Is(err, llm.ErrInvalidRequest) {
			t.Fatalf("want invalid request, got %v", err)
		}
	}
	if llm.AudioMIMEType(".MP3") != "audio/mpeg" || llm.AudioMIMEType("xyz") != "" {
		t.Fatal("AudioMIMEType")
	}
}
