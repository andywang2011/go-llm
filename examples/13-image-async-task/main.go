// Asynchronous image generation (Qwen / Wanx): submit returns a task id at
// once; a worker polls it later. GenerateImage does both in one blocking
// call when you do not need to persist the task.
//
//	DASHSCOPE_API_KEY=... go run ./13-image-async-task
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/qwen"
)

func main() {
	p, err := qwen.New(qwen.Config{APIKey: os.Getenv("DASHSCOPE_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()

	// A. Submit and keep the reference (store task.Ref() in your database).
	task, err := c.SubmitImage(ctx, llm.ImageReq{
		Model:          "wanx2.1-t2i-turbo",
		Prompt:         "A red paper lantern above a rainy alley, cinematic",
		NegativePrompt: "text, watermark",
		Size:           "1024x1024",
		N:              2,
		Extra:          map[string]any{"prompt_extend": true},
	})
	if err != nil {
		log.Fatal(err)
	}
	ref := task.Ref()
	fmt.Println("submitted", ref.ID)

	// B. Poll (normally a worker or cron job, using the stored ref).
	for !task.Status.Done() {
		time.Sleep(3 * time.Second)
		if task, err = c.GetImageTask(ctx, ref); err != nil {
			log.Fatal(err)
		}
		fmt.Println("status:", task.Status)
	}
	if task.Status != llm.TaskSucceeded {
		log.Fatalf("task failed: %v", task.Err)
	}
	for _, img := range task.Images {
		// URLs expire after about 24 hours: download and store them now.
		fmt.Println(img.URL)
	}

	// C. Or block until done (bounded by the context).
	ctx2, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	resp, err := c.GenerateImage(ctx2, llm.ImageReq{Model: "wanx2.1-t2i-turbo", Prompt: "a bamboo forest"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Images[0].URL)
}
