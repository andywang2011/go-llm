package llm_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/llmtest"
)

// The examples use llmtest.Fake so they run without keys. In an application
// the providers come from the vendor modules, for example
// openai.New(openai.Config{APIKey: key}).

func ExampleNew() {
	openaiP, qwenP := llmtest.New("openai"), llmtest.New("qwen")
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{openaiP, qwenP},
		Routes: []llm.Route{
			{Pattern: "gpt-*", Provider: "openai"},
			{Pattern: "qwen-*", Provider: "qwen"},
		},
		Aliases: map[string]string{"pdf-parse": "qwen-plus", "seo": "gpt-4o-mini"},
	})
	if err != nil {
		panic(err)
	}
	defer c.Close()

	for _, model := range []string{"pdf-parse", "seo", "gpt-5"} {
		provider, resolved, _ := c.Resolve(model)
		fmt.Printf("%s -> %s on %s\n", model, resolved, provider)
	}
	// Output:
	// pdf-parse -> qwen-plus on qwen
	// seo -> gpt-4o-mini on openai
	// gpt-5 -> gpt-5 on openai
}

func ExampleClient_chat() {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake").ReplyText("Paris")}})
	resp, err := c.Chat(context.Background(), llm.ChatReq{
		Model: "gpt-4o-mini",
		Messages: []llm.Message{
			llm.System("Answer in one word."),
			llm.User("What is the capital of France?"),
		},
		Temperature: llm.Ptr(0.2),
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(resp.Text(), resp.FinishReason)
	// Output: Paris stop
}

func ExampleClient_chatStream() {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake").ReplyText("Hello from a stream")}})
	var acc llm.StreamAccumulator
	for ev, err := range c.ChatStream(context.Background(), llm.ChatReq{
		Model: "gpt-4o-mini", Messages: []llm.Message{llm.User("hi")},
	}) {
		if err != nil {
			panic(err)
		}
		fmt.Printf("[%s]", ev.TextDelta) // forward to the user as it arrives
		acc.Add(ev)
	}
	fmt.Println()
	fmt.Println(acc.Resp().Text())
	// Output:
	// [Hello ][from ][a ][stream][]
	// Hello from a stream
}

func ExampleChatResp_DecodeJSON() {
	fake := llmtest.New("fake").ReplyText("```json\n{\"title\":\"Q3 report\",\"tags\":[\"finance\"]}\n```")
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{fake}})
	resp, _ := c.Chat(context.Background(), llm.ChatReq{
		Model:    "gpt-4o-mini",
		Messages: []llm.Message{llm.User("Extract title and tags.")},
		ResponseFormat: llm.JSONSchema("doc", map[string]any{
			"type": "object",
			"properties": map[string]any{
				"title": map[string]any{"type": "string"},
				"tags":  map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
			},
			"required": []string{"title", "tags"},
		}),
	})
	var doc struct {
		Title string   `json:"title"`
		Tags  []string `json:"tags"`
	}
	if err := resp.DecodeJSON(&doc); err != nil {
		panic(err)
	}
	fmt.Println(doc.Title, doc.Tags)
	// Output: Q3 report [finance]
}

func ExampleToolResult() {
	fake := llmtest.New("fake").ReplyToolCall("get_weather", `{"city":"Tokyo"}`).ReplyText("It is sunny in Tokyo.")
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{fake}})
	ctx := context.Background()
	req := llm.ChatReq{
		Model:    "gpt-4o-mini",
		Messages: []llm.Message{llm.User("Weather in Tokyo?")},
		Tools: []llm.Tool{{
			Name:        "get_weather",
			Description: "Current weather for a city",
			Parameters: map[string]any{"type": "object",
				"properties": map[string]any{"city": map[string]any{"type": "string"}}, "required": []string{"city"}},
		}},
	}
	for {
		resp, err := c.Chat(ctx, req)
		if err != nil {
			panic(err)
		}
		if len(resp.ToolCalls()) == 0 {
			fmt.Println(resp.Text())
			return
		}
		req.Messages = append(req.Messages, resp.Message) // keep the assistant turn intact
		for _, call := range resp.ToolCalls() {
			var args struct{ City string }
			_ = call.Decode(&args)
			fmt.Println("calling", call.Name, args.City)
			req.Messages = append(req.Messages, llm.ToolResult(call, `{"sky":"sunny"}`))
		}
	}
	// Output:
	// calling get_weather Tokyo
	// It is sunny in Tokyo.
}

func ExampleClient_embed() {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake")}})
	docs := []string{"invoice payment terms", "holiday schedule", "late payment penalty"}
	resp, err := c.Embed(context.Background(), llm.EmbedReq{Model: "text-embedding-3-small", Inputs: docs})
	if err != nil {
		panic(err)
	}
	q, _ := c.Embed(context.Background(), llm.EmbedReq{Model: "text-embedding-3-small", Inputs: []string{"penalty for late payment"}})
	best, bestScore := "", -1.0
	for i, v := range resp.Vectors {
		if s := llm.CosineSimilarity(q.Vectors[0], v); s > bestScore {
			best, bestScore = docs[i], s
		}
	}
	fmt.Println(best)
	// Output: late payment penalty
}

func ExampleClient_createBatch() {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake")}})
	ctx := context.Background()

	// 1. Submit: one item per document; store b.ID and b.Model with your task row.
	items := []llm.BatchItem{
		{CustomID: "article-1", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("outline A")}}},
		{CustomID: "article-2", Chat: llm.ChatReq{Messages: []llm.Message{llm.User("outline B")}}},
	}
	b, err := c.CreateBatch(ctx, llm.BatchCreateReq{Model: "qwen-plus", Items: items, Metadata: map[string]string{"job": "pdf"}})
	if err != nil {
		panic(err)
	}

	// 2. Poll later (cron / script) with the stored reference.
	ref := llm.BatchRef{Model: b.Model, ID: b.ID}
	done, err := c.WaitBatch(ctx, ref, time.Minute)
	if err != nil {
		panic(err)
	}
	fmt.Println(done.Status, done.Total)

	// 3. Stream results; failures arrive as r.Err, not as a loop error.
	for r, err := range c.BatchResults(ctx, ref) {
		if err != nil {
			panic(err)
		}
		if r.Err != nil {
			fmt.Println(r.CustomID, "failed:", r.Err.Message)
			continue
		}
		fmt.Println(r.CustomID, r.Resp.Text())
	}
	// Output:
	// completed 2
	// article-1 outline A
	// article-2 outline B
}

func ExampleChunk() {
	items := make([]llm.BatchItem, 5)
	for i := range items {
		items[i] = llm.BatchItem{CustomID: fmt.Sprint(i), Chat: llm.ChatReq{Messages: []llm.Message{llm.User("x")}}}
	}
	for _, part := range llm.Chunk(items, 2) {
		fmt.Println(len(part)) // one CreateBatch per part
	}
	// Output:
	// 2
	// 2
	// 1
}

func ExampleClient_generateImage() {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake")}})
	resp, err := c.GenerateImage(context.Background(), llm.ImageReq{
		Model: "gpt-image-1", Prompt: "a watercolor fox", Size: "1024x1024", N: 2,
	})
	if err != nil {
		panic(err)
	}
	for i, img := range resp.Images {
		// os.WriteFile(fmt.Sprintf("fox-%d.png", i), img.Data, 0o600)
		fmt.Println(i, img.MIMEType, len(img.Data) > 0)
	}
	// Output:
	// 0 image/png true
	// 1 image/png true
}

func ExampleClient_submitImage() {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake")}})
	ctx := context.Background()
	task, err := c.SubmitImage(ctx, llm.ImageReq{Model: "wanx2.1-t2i-turbo", Prompt: "a red lantern"})
	if err != nil {
		panic(err)
	}
	// Store task.Ref() and poll from a worker.
	for !task.Status.Done() {
		if task, err = c.GetImageTask(ctx, task.Ref()); err != nil {
			panic(err)
		}
		fmt.Println(task.Status)
	}
	fmt.Println(len(task.Images))
	// Output:
	// running
	// succeeded
	// 1
}

func ExampleObserverFunc() {
	var total llm.Usage
	c, _ := llm.New(llm.Config{
		Providers: []llm.Provider{llmtest.New("fake")},
		Observer: llm.ObserverFunc(func(_ context.Context, info llm.CallInfo) {
			total = total.Add(info.Usage)
			fmt.Printf("%s %s/%s attempts=%d err=%v\n", info.Op, info.Provider, info.Model, info.Attempts, info.Err)
		}),
	})
	_, _ = c.Chat(context.Background(), llm.ChatReq{Model: "gpt-4o-mini", Messages: []llm.Message{llm.User("one two three")}})
	fmt.Println(total.InputTokens)
	// Output:
	// chat fake/gpt-4o-mini attempts=1 err=<nil>
	// 3
}

func ExampleError() {
	fake := llmtest.New("fake").Fail(&llm.Error{Provider: "fake", StatusCode: 400, Code: "context_length_exceeded", Message: "too long"})
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{fake}})
	_, err := c.Chat(context.Background(), llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User(strings.Repeat("x ", 10))}})
	switch {
	case errors.Is(err, llm.ErrContextTooLong):
		fmt.Println("shorten the prompt")
	case errors.Is(err, llm.ErrRateLimited):
		fmt.Println("back off")
	case errors.Is(err, llm.ErrUnsupported):
		fmt.Println("pick another model")
	}
	var e *llm.Error
	if errors.As(err, &e) {
		fmt.Println(e.Provider, e.StatusCode, e.Code)
	}
	// Output:
	// shorten the prompt
	// fake 400 context_length_exceeded
}

func ExampleChatJSON() {
	type Meta struct {
		Title    string   `json:"title" desc:"at most 12 words"`
		Tags     []string `json:"tags"`
		Language string   `json:"language" enum:"en,zh,ja"`
	}
	fake := llmtest.New("fake").ReplyText(`{"title":"Q3 retail report","tags":["retail"],"language":"en"}`)
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{fake}})

	// The JSON Schema is built from Meta; the answer is decoded into it.
	meta, resp, err := llm.ChatJSON[Meta](context.Background(), c, llm.ChatReq{
		Model:    "gpt-4o-mini",
		Messages: []llm.Message{llm.System("Extract metadata."), llm.User("...document text...")},
	})
	if err != nil {
		panic(err) // resp, when not nil, holds the raw answer for logging
	}
	fmt.Println(meta.Title, meta.Tags, meta.Language, resp.FinishReason)
	fmt.Println(fake.ChatRequests()[0].ResponseFormat.Type)
	// Output:
	// Q3 retail report [retail] en stop
	// json_schema
}

func ExampleSchemaFor() {
	type Item struct {
		Name   string  `json:"name" desc:"product name"`
		Price  float64 `json:"price"`
		Status *string `json:"status" enum:"new,used"`
	}
	s, _ := llm.SchemaFor[Item]()
	b, _ := json.Marshal(s)
	fmt.Println(string(b))
	// Output:
	// {"additionalProperties":false,"properties":{"name":{"description":"product name","type":"string"},"price":{"type":"number"},"status":{"enum":["new","used",null],"type":["string","null"]}},"required":["name","price","status"],"type":"object"}
}

func ExampleSchemaSetEnum() {
	type Meta struct {
		Tags []string `json:"tags"`
	}
	schema := llm.MustSchemaFor[Meta]()
	tagsFromDB := []string{"retail", "finance"} // known only at run time
	_ = llm.SchemaSetEnum(schema, "tags", tagsFromDB)
	b, _ := json.Marshal(schema["properties"])
	fmt.Println(string(b))
	// Output:
	// {"tags":{"items":{"enum":["retail","finance"],"type":"string"},"type":"array"}}
}

func ExampleClient_speech() {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake")}})
	ctx := context.Background()
	sp, err := c.Speech(ctx, llm.SpeechReq{Model: "gpt-4o-mini-tts", Text: "Your order has shipped", Voice: "coral", Format: llm.AudioMP3})
	if err != nil {
		panic(err)
	}
	// os.WriteFile("notice.mp3", sp.Audio, 0o600)
	tr, err := c.Transcribe(ctx, llm.TranscribeReq{Model: "gpt-4o-transcribe", Audio: sp.Audio, Filename: "notice.mp3"})
	if err != nil {
		panic(err)
	}
	fmt.Println(tr.Text)
	// Output: Your order has shipped
}

func ExampleClient_editImage() {
	fake := llmtest.New("fake")
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{fake}})
	photo := []byte("...png bytes...")
	resp, err := c.EditImage(context.Background(), llm.ImageReq{
		Model:         "gpt-image-1",
		Prompt:        "Add a red scarf; keep everything else",
		Inputs:        []llm.ImageInput{{Data: photo, MIMEType: "image/png"}},
		InputFidelity: llm.FidelityHigh,
		Background:    llm.BackgroundTransparent,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(len(resp.Images), fake.ImageRequests()[0].InputFidelity)
	// Output: 1 high
}

func ExampleClient_rerank() {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake")}})
	docs := []string{
		"Cats sleep most of the day",
		"How to request a refund for an order",
		"Shipping times for international orders",
	}
	// Retrieve candidates with Embed, then let a rerank model order them.
	resp, err := c.Rerank(context.Background(), llm.RerankReq{
		Model: "gte-rerank-v2", Query: "refund order", Documents: docs, TopN: 1, ReturnDocuments: true,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(resp.Results[0].Document)
	// Output: How to request a refund for an order
}

func ExampleClient_countTokens() {
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{llmtest.New("fake")}})
	n, err := c.CountTokens(context.Background(), llm.CountTokensReq{
		Model:    "claude-sonnet-4-5",
		Messages: []llm.Message{llm.System("Answer briefly."), llm.User("Why is the sky blue?")},
	})
	if err != nil {
		panic(err)
	}
	// Skip the call when the prompt would not fit.
	fmt.Println(n.InputTokens < 200_000)
	// Output: true
}
