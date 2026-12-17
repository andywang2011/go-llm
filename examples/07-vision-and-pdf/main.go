// Images and PDFs as input: by URL, as inline bytes, and as an uploaded file
// referenced by id. Gemini is used here because it accepts all three; OpenAI
// accepts images by URL/bytes and PDFs by bytes or file id.
//
//	GEMINI_API_KEY=... go run ./07-vision-and-pdf report.pdf photo.jpg
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
)

func main() {
	if len(os.Args) < 3 {
		log.Fatal("usage: 07-vision-and-pdf <file.pdf> <image.jpg>")
	}
	p, err := gemini.New(gemini.Config{APIKey: os.Getenv("GEMINI_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	const model = "gemini-2.5-flash"

	// 1. PDF inline (small files; the request carries the bytes).
	pdf, err := os.ReadFile(os.Args[1])
	if err != nil {
		log.Fatal(err)
	}
	resp, err := c.Chat(ctx, llm.ChatReq{Model: model, Messages: []llm.Message{
		llm.UserParts(llm.PDF(pdf, "report.pdf"), llm.Text("List the three key findings.")),
	}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("inline PDF:\n", resp.Text())

	// 2. Image bytes plus an image URL in one message.
	img, err := os.ReadFile(os.Args[2])
	if err != nil {
		log.Fatal(err)
	}
	resp, err = c.Chat(ctx, llm.ChatReq{Model: model, Messages: []llm.Message{
		llm.UserParts(
			llm.ImageData(img, "image/jpeg"),
			llm.Text("Describe this photo in one sentence."),
		),
	}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("image:", resp.Text())

	// 3. Upload once, reference many times (large files, repeated questions).
	f, err := os.Open(os.Args[1])
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	file, err := c.UploadFile(ctx, llm.FileUploadReq{Model: model, Reader: f, Filename: "report.pdf", MIMEType: "application/pdf"})
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = c.DeleteFile(ctx, llm.FileRef{Model: model, ID: file.ID}) }()
	for _, q := range []string{"Who is the author?", "What year is covered?"} {
		resp, err := c.Chat(ctx, llm.ChatReq{Model: model, Messages: []llm.Message{
			llm.UserParts(llm.FileRefPart(file), llm.Text(q)),
		}})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(q, "->", resp.Text())
	}
}
