// Image generation and editing with OpenAI (gpt-image-1) and Gemini image
// models through the same request type:
//
//  1. generate: size, quality, format, transparent background, compression
//
//  2. edit one image with a prompt (input fidelity keeps faces and logos)
//
//  3. inpaint: edit only the area a mask leaves transparent
//
//  4. combine several reference images into one
//
//  5. inputs by URL (downloaded by the provider)
//
//  6. Gemini: edit with reference images, get text and image back
//
//     OPENAI_API_KEY=... GEMINI_API_KEY=... go run ./12-image-generate-edit [mask.png]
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

	// 1. Generate: a transparent sticker and a compressed webp poster.
	sticker, err := c.GenerateImage(ctx, llm.ImageReq{
		Model:      "gpt-image-1",
		Prompt:     "A cute paper-craft fox sticker, white outline",
		Size:       "1024x1024",
		Quality:    llm.ImageQualityHigh,
		Format:     llm.ImagePNG,
		Background: llm.BackgroundTransparent,
	})
	must(err)
	save("fox.png", sticker)
	poster, err := c.GenerateImage(ctx, llm.ImageReq{
		Model:       "gpt-image-1",
		Prompt:      "Minimalist travel poster of Kyoto in autumn",
		Size:        "1024x1536",
		Quality:     llm.ImageQualityMedium,
		Format:      llm.ImageWebP,
		Compression: 80,
		N:           2,
	})
	must(err)
	save("kyoto.webp", poster)

	// 2. Edit one image.
	hat, err := c.EditImage(ctx, llm.ImageReq{
		Model:         "gpt-image-1",
		Prompt:        "Give the fox a small red scarf; keep everything else the same",
		Inputs:        []llm.ImageInput{{Data: sticker.Images[0].Data, MIMEType: "image/png", Filename: "fox.png"}},
		InputFidelity: llm.FidelityHigh,
		Background:    llm.BackgroundTransparent,
	})
	must(err)
	save("fox-scarf.png", hat)

	// 3. Inpaint with a mask (same size as the image; transparent = editable).
	if len(os.Args) > 1 {
		mask, err := os.ReadFile(os.Args[1])
		must(err)
		inpaint, err := c.EditImage(ctx, llm.ImageReq{
			Model:  "gpt-image-1",
			Prompt: "Replace the masked area with a starry night sky",
			Inputs: []llm.ImageInput{{Data: poster.Images[0].Data, MIMEType: "image/webp"}},
			Mask:   &llm.ImageInput{Data: mask, MIMEType: "image/png"},
		})
		must(err)
		save("kyoto-night.png", inpaint)
	}

	// 4. Several references into one picture (product shot from parts).
	combo, err := c.EditImage(ctx, llm.ImageReq{
		Model:  "gpt-image-1",
		Prompt: "A gift box containing the fox sticker and a print of the poster, studio photo",
		Inputs: []llm.ImageInput{
			{Data: hat.Images[0].Data, MIMEType: "image/png"},
			{Data: poster.Images[0].Data, MIMEType: "image/webp"},
		},
	})
	must(err)
	save("gift.png", combo)

	// 5. Inputs by URL: the provider downloads them (no credentials sent).
	if u := os.Getenv("IMAGE_URL"); u != "" {
		byURL, err := c.EditImage(ctx, llm.ImageReq{Model: "gpt-image-1", Prompt: "Make it a watercolor painting",
			Inputs: []llm.ImageInput{{URL: u}}})
		must(err)
		save("watercolor.png", byURL)
	}

	// 6. Gemini image model: edits with references and returns text too.
	g, err := c.EditImage(ctx, llm.ImageReq{
		Model:       "gemini-2.5-flash-image",
		Prompt:      "Turn this sticker into a night scene with fireflies",
		AspectRatio: "1:1",
		Inputs:      []llm.ImageInput{{Data: sticker.Images[0].Data, MIMEType: "image/png"}},
	})
	must(err)
	save("fox-gemini.png", g)
	fmt.Println("gemini says:", g.Text)
}

func save(name string, resp *llm.ImageResp) {
	for i, img := range resp.Images {
		n := name
		if i > 0 {
			n = fmt.Sprintf("%d-%s", i, name)
		}
		must(os.WriteFile(n, img.Data, 0o600))
		fmt.Printf("wrote %s (%s, %d bytes) tokens=%d\n", n, img.MIMEType, len(img.Data), resp.Usage.TotalTokens)
	}
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
