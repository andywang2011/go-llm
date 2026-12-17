// DeepSeek files and tools: upload a PDF and ask about it, OCR, web search
// and fetch, speech and transcription, and the raw Messages API.
//
//	DEEPSEEK_API_KEY=... go run ./30-deepseek-tools report.pdf
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
)

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: 30-deepseek-tools report.pdf")
	}
	pdf, err := os.ReadFile(os.Args[1])
	if err != nil {
		log.Fatal(err)
	}
	p, err := deepseek.New(deepseek.Config{APIKey: os.Getenv("DEEPSEEK_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
		Routes: []llm.Route{{Pattern: "deepseek-*", Provider: "deepseek"}}})
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()
	ctx := context.Background()

	// 1. Upload once, ask many times. A PDF is uploaded for text recognition;
	// pass Purpose: deepseek.PurposeRichLayout to keep the images inside it.
	file, err := c.UploadFile(ctx, llm.FileUploadReq{
		Model: "deepseek-flash", Reader: bytes.NewReader(pdf), Filename: os.Args[1], MIMEType: "application/pdf",
	})
	if err != nil {
		log.Fatal(err)
	}
	defer c.DeleteFile(ctx, llm.FileRef{Model: "deepseek-flash", ID: file.ID})
	resp, err := c.Chat(ctx, llm.ChatReq{Model: "deepseek-flash", Messages: []llm.Message{
		llm.UserParts(llm.Text("Summarize this document in three bullets."), llm.FileRefPart(file))}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("summary:", resp.Text())

	// 2. OCR without storing the file: the text of every page.
	ocr, err := p.OCR(ctx, deepseek.OCRReq{Filename: os.Args[1], Data: pdf})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("ocr: %d pages, first page: %.80q\n", ocr.PageCount, ocr.Pages[0].Text)

	// 3. Search, then read the best hit as Markdown.
	hits, err := p.Search(ctx, deepseek.SearchReq{Query: "site:go.dev release notes", Count: 3})
	if err != nil || len(hits) == 0 {
		log.Fatal("search: ", err)
	}
	page, err := p.Fetch(ctx, hits[0].URL)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("search: %s (score %.1f)\nfetch: %q, %d bytes of Markdown\n", hits[0].Title, hits[0].RerankScore, page.Title, len(page.Content))

	// 4. Speech and transcription through the shared API.
	sp, err := c.Speech(ctx, llm.SpeechReq{Model: "deepseek-tts", Text: "The report is ready.", Voice: deepseek.VoiceTide})
	if err != nil {
		log.Fatal(err)
	}
	tr, err := c.Transcribe(ctx, llm.TranscribeReq{Model: "deepseek-asr", Audio: sp.Audio, Filename: "speech.wav"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("speech: %d bytes of %s; transcript: %q (%.1fs)\n", len(sp.Audio), sp.MIMEType, tr.Text, tr.Duration)

	// 5. Speech while the model is still writing: stream a chat answer into
	// the WebSocket text-to-speech and save the raw 24 kHz 16-bit mono PCM.
	words := func(yield func(string) bool) {
		for ev, err := range c.ChatStream(ctx, llm.ChatReq{Model: "deepseek-flash", Reasoning: &llm.Reasoning{Effort: llm.EffortNone},
			Messages: []llm.Message{llm.User("Give me a two sentence good-morning message.")}}) {
			if err != nil {
				log.Print(err)
				return
			}
			if ev.TextDelta != "" && !yield(ev.TextDelta) {
				return
			}
		}
	}
	var pcm bytes.Buffer
	for frame, err := range p.SpeechChunks(ctx, deepseek.SpeechSocketOpts{}, words) {
		if err != nil {
			log.Fatal(err)
		}
		pcm.Write(frame)
	}
	fmt.Println("streamed speech:", pcm.Len(), "bytes of PCM")

	// 6. The Anthropic-style Messages API as a raw call.
	raw, err := p.Messages(ctx, map[string]any{
		"model": "deepseek-flash", "max_tokens": 200,
		"messages": []any{map[string]any{"role": "user", "content": "Say hello in French."}},
		"thinking": map[string]any{"type": "disabled"},
	}, nil)
	if err != nil {
		log.Fatal(err)
	}
	var msg struct {
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(raw, &msg); err != nil || len(msg.Content) == 0 {
		log.Fatal("messages: ", err)
	}
	fmt.Println("messages:", msg.Content[0].Text)
}
