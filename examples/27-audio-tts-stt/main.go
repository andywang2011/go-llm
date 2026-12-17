// Text to speech and speech to text on every vendor that has them, with
// the same two calls: c.Speech and c.Transcribe.
//
//	OPENAI_API_KEY=... GEMINI_API_KEY=... DASHSCOPE_API_KEY=... go run ./27-audio-tts-stt [recording.mp3]
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
	"github.com/andywang2011/go-llm/openai"
	"github.com/andywang2011/go-llm/qwen"
)

func main() {
	oa, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	must(err)
	gm, err := gemini.New(gemini.Config{APIKey: os.Getenv("GEMINI_API_KEY")})
	must(err)
	qw, err := qwen.New(qwen.Config{APIKey: os.Getenv("DASHSCOPE_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{oa, gm, qw},
		Routes: []llm.Route{
			{Pattern: "gemini-*", Provider: "gemini"},
			{Pattern: "qwen*", Provider: "qwen"},
		},
		Default: "openai",
		// Business code asks for "tts" / "stt"; the mapping picks the vendor.
		Aliases: map[string]string{"tts": "gpt-4o-mini-tts", "stt": "gpt-4o-transcribe"},
	})
	must(err)
	ctx := context.Background()
	const text = "Your order has shipped and will arrive on Thursday."

	// Text to speech.
	speeches := []llm.SpeechReq{
		{Model: "tts", Text: text, Voice: "coral", Format: llm.AudioMP3, Instructions: "Friendly and calm."},
		{Model: "gemini-2.5-flash-preview-tts", Text: text, Voice: "Kore", Instructions: "Say warmly"}, // WAV
		{Model: "qwen3-tts-flash", Text: text, Voice: "Cherry", Language: "English"},                   // URL, downloaded
	}
	var sample []byte
	for _, req := range speeches {
		resp, err := c.Speech(ctx, req)
		if err != nil {
			log.Printf("%s: %v", req.Model, err)
			continue
		}
		name := fmt.Sprintf("speech-%s%s", resp.Provider, extension(resp.MIMEType))
		must(os.WriteFile(name, resp.Audio, 0o600))
		fmt.Printf("%-30s -> %s (%d bytes, %s)\n", req.Model, name, len(resp.Audio), resp.MIMEType)
		if sample == nil && resp.MIMEType == "audio/mpeg" {
			sample = resp.Audio
		}
	}

	// Speech to text: your own recording, or the speech just made.
	audio, filename := sample, "speech.mp3"
	if len(os.Args) > 1 {
		b, err := os.ReadFile(os.Args[1])
		must(err)
		audio, filename = b, filepath.Base(os.Args[1])
	}
	if audio == nil {
		log.Fatal("no audio to transcribe")
	}
	transcribes := []llm.TranscribeReq{
		{Model: "stt", Audio: audio, Filename: filename, Prompt: "Shipping notice"},
		{Model: "whisper-1", Audio: audio, Filename: filename, Timestamps: true}, // segments with times
		{Model: "gemini-2.5-flash", Audio: audio, Filename: filename},
		{Model: "qwen3-asr-flash", Audio: audio, Filename: filename},
	}
	for _, req := range transcribes {
		resp, err := c.Transcribe(ctx, req)
		if err != nil {
			log.Printf("%s: %v", req.Model, err)
			continue
		}
		fmt.Printf("%-18s %q\n", req.Model, resp.Text)
		for _, s := range resp.Segments {
			fmt.Printf("    %5.1fs-%5.1fs %s\n", s.Start, s.End, s.Text)
		}
	}

	// Audio as chat input: ask questions about a recording (gpt-4o-audio-preview,
	// gemini-2.5-flash, qwen-omni ...).
	resp, err := c.Chat(ctx, llm.ChatReq{Model: "gemini-2.5-flash", Messages: []llm.Message{
		llm.UserParts(llm.AudioData(audio, "audio/mpeg"), llm.Text("What is the tone of the speaker?")),
	}})
	if err == nil {
		fmt.Println("tone:", resp.Text())
	}
}

func extension(mime string) string {
	switch mime {
	case "audio/mpeg":
		return ".mp3"
	case "audio/wav":
		return ".wav"
	}
	return ".audio"
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
