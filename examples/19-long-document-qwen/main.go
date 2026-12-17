// Long documents with qwen-long: upload the file once (purpose
// file-extract), then ask questions that reference it. The provider turns
// the file reference into the "fileid://" system message DashScope expects.
//
//	DASHSCOPE_API_KEY=... go run ./19-long-document-qwen contract.pdf
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/qwen"
)

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: 19-long-document-qwen <file>")
	}
	p, err := qwen.New(qwen.Config{APIKey: os.Getenv("DASHSCOPE_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	const model = "qwen-long"

	f, err := os.Open(os.Args[1])
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	file, err := c.UploadFile(ctx, llm.FileUploadReq{
		Model: model, Reader: f, Filename: filepath.Base(os.Args[1]), Purpose: llm.PurposeFileExtract,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = c.DeleteFile(ctx, llm.FileRef{Model: model, ID: file.ID}) }()
	fmt.Println("uploaded", file.ID)

	for _, q := range []string{"Who are the parties?", "List the termination clauses."} {
		resp, err := c.Chat(ctx, llm.ChatReq{Model: model, Messages: []llm.Message{
			llm.System("You are a contract analyst."),
			llm.UserParts(llm.FileRefPart(file), llm.Text(q)),
		}})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("Q: %s\nA: %s\n\n", q, resp.Text())
	}
}
