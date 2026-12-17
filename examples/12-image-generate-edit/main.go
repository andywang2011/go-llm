// Generate an image, then edit it, with OpenAI (gpt-image-1) and Gemini
// image models through the same request type.
//
//	OPENAI_API_KEY=... GEMINI_API_KEY=... go run ./12-image-generate-edit
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
	"github.com/andywang2011/go-llm/openai"
)

func main() {
	oa, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	must(err)
	gm, err := gemini.New(gemini.Config{APIKey: os.Getenv("GEMINI_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{oa, gm},
		Routes:    []llm.Route{{Pattern: "gemini-*", Provider: "gemini"}},
		Default:   "openai",
	})
	must(err)
	ctx := context.Background()

	// 1. Text to image.
	resp, err := c.GenerateImage(ctx, llm.ImageReq{
		Model:   "gpt-image-1",
		Prompt:  "A minimalist poster of a lighthouse at dawn, flat colors",
		Size:    "1024x1536",
		Quality: "medium",
		Format:  "png",
	})
	must(err)
	must(os.WriteFile("lighthouse.png", resp.Images[0].Data, 0o600))
	fmt.Println("wrote lighthouse.png")

	// 2. Edit: the generated image is the input. Gemini image models take any
	// number of reference images and return text alongside the image.
	edit, err := c.GenerateImage(ctx, llm.ImageReq{
		Model:       "gemini-2.5-flash-image",
		Prompt:      "Make it a night scene with the lighthouse beam on",
		AspectRatio: "2:3",
		Inputs:      []llm.ImageInput{{Data: resp.Images[0].Data, MIMEType: resp.Images[0].MIMEType}},
	})
	must(err)
	must(os.WriteFile("lighthouse-night.png", edit.Images[0].Data, 0o600))
	fmt.Println("wrote lighthouse-night.png;", edit.Text)
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
