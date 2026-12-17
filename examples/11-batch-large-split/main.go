// Very large jobs: split items into several batches (vendors limit items and
// bytes per batch), submit them concurrently, wait for all, and merge the
// results by CustomID.
//
//	DASHSCOPE_API_KEY=... go run ./11-batch-large-split
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"sync"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/qwen"
)

const (
	model     = "qwen-plus"
	batchSize = 500 // keep each input file well under the vendor's size cap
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

	items := make([]llm.BatchItem, 1200)
	for i := range items {
		items[i] = llm.BatchItem{
			CustomID: fmt.Sprintf("product-%04d", i),
			Chat: llm.ChatReq{Messages: []llm.Message{
				llm.System("Write a 20-word product description."),
				llm.User(fmt.Sprintf("Product #%d: ceramic mug", i)),
			}, MaxTokens: 80},
		}
	}

	var refs []llm.BatchRef
	for _, part := range llm.Chunk(items, batchSize) {
		b, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: model, Items: part})
		if err != nil {
			log.Fatal(err) // in production: record what was submitted and resume
		}
		log.Printf("submitted %s with %d items", b.ID, len(part))
		refs = append(refs, b.Ref())
	}

	var (
		mu      sync.Mutex
		results = map[string]string{}
		usage   llm.Usage
		wg      sync.WaitGroup
	)
	for _, ref := range refs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := c.WaitBatch(ctx, ref, time.Minute); err != nil {
				log.Printf("%s: %v", ref.ID, err)
				return
			}
			for r, err := range c.BatchResults(ctx, ref) {
				if err != nil {
					log.Printf("%s: %v", ref.ID, err)
					return
				}
				mu.Lock()
				if r.Err != nil {
					results[r.CustomID] = "ERROR: " + r.Err.Message
				} else {
					results[r.CustomID] = r.Resp.Text()
					usage = usage.Add(r.Resp.Usage)
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	fmt.Printf("%d results, %d input + %d output tokens\n", len(results), usage.InputTokens, usage.OutputTokens)
	fmt.Println("product-0000:", results["product-0000"])
}
