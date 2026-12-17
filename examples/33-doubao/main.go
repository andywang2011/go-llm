// Doubao on Volcengine Ark: thinking on and off, Seedream images (text to
// image and image to image), cross-modal embeddings, and a PDF through the
// Files API.
//
//	ARK_API_KEY=... go run ./33-doubao report.pdf
package main

import (
	"bytes"
	"context"
	"fmt"
	"log"
	"os"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/doubao"
)

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: 33-doubao report.pdf")
	}
	pdf, err := os.ReadFile(os.Args[1])
	if err != nil {
		log.Fatal(err)
	}
	p, err := doubao.New(doubao.Config{APIKey: os.Getenv("ARK_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
		Routes: []llm.Route{{Pattern: "doubao-*", Provider: "doubao"}}})
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()
	ctx := context.Background()

	// 1. Thinking off for quick answers, on for hard ones.
	for _, effort := range []llm.Effort{llm.EffortNone, llm.EffortHigh} {
		resp, err := c.Chat(ctx, llm.ChatReq{
			Model:     "doubao-seed-2-1-lite-260915",
			Messages:  []llm.Message{llm.User("Is 1001 prime? Answer in one sentence.")},
			Reasoning: &llm.Reasoning{Effort: effort},
		})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("effort %s: %s (reasoning tokens %d, cached %d)\n", effort, resp.Text(), resp.Usage.ReasoningTokens, resp.Usage.CachedInputTokens)
	}

	// 2. Seedream: text to image, then image to image with the first result.
	// Ark watermarks by default; switch it off through Extra.
	first, err := c.GenerateImage(ctx, llm.ImageReq{Model: "doubao-seedream-5-0-flash-260915",
		Prompt: "A paper boat on a quiet pond at dawn", Size: "2K", Extra: map[string]any{"watermark": false}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("image:", first.Images[0].URL)
	edited, err := c.EditImage(ctx, llm.ImageReq{Model: "doubao-seedream-5-0-flash-260915",
		Prompt: "Same scene at sunset, warm light", Inputs: []llm.ImageInput{{URL: first.Images[0].URL}},
		Extra: map[string]any{"watermark": false}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("edited:", edited.Images[0].URL)

	// 3. Cross-modal search: text and an image land in the same space.
	text, err := c.Embed(ctx, llm.EmbedReq{Model: "doubao-embedding-vision-251215", Inputs: []string{"a paper boat on a pond"}})
	if err != nil {
		log.Fatal(err)
	}
	image, err := p.EmbedParts(ctx, "doubao-embedding-vision-251215", []doubao.EmbedPart{{ImageURL: first.Images[0].URL}}, 0)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("text-image similarity: %.2f\n", llm.CosineSimilarity(text.Vectors[0], image))

	// 4. Files: upload, wait until active, ask about the PDF.
	file, err := c.UploadFile(ctx, llm.FileUploadReq{Model: "doubao-seed-2-1-lite-260915", Reader: bytes.NewReader(pdf),
		Filename: os.Args[1], MIMEType: "application/pdf"})
	if err != nil {
		log.Fatal(err)
	}
	defer c.DeleteFile(ctx, llm.FileRef{Model: "doubao-seed-2-1-lite-260915", ID: file.ID})
	if _, err := p.WaitFile(ctx, llm.FileRef{Model: "doubao-seed-2-1-lite-260915", ID: file.ID}, 2*time.Second); err != nil {
		log.Fatal(err)
	}
	resp, err := c.Chat(ctx, llm.ChatReq{Model: "doubao-seed-2-1-lite-260915", Messages: []llm.Message{
		llm.UserParts(llm.FileRefPart(file), llm.Text("Summarize this document in three bullets."))}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Text())
}
