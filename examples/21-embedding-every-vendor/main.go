// Embeddings from every vendor through one call. Each provider splits large
// requests to its own per-call limit (OpenAI 2048, Gemini 100, Qwen 10), so
// you can pass any number of inputs. DeepSeek has no embedding API: the
// client reports it as unsupported, and you route embeddings elsewhere.
//
//	OPENAI_API_KEY=... GEMINI_API_KEY=... DASHSCOPE_API_KEY=... DEEPSEEK_API_KEY=... go run ./21-embedding-every-vendor
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/deepseek"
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
	ds, err := deepseek.New(deepseek.Config{APIKey: os.Getenv("DEEPSEEK_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{
		Providers: []llm.Provider{oa, gm, qw, ds},
		Routes: []llm.Route{
			{Pattern: "text-embedding-3-*", Provider: "openai"},
			{Pattern: "gemini-*", Provider: "gemini"},
			{Pattern: "text-embedding-v*", Provider: "qwen"},
			{Pattern: "deepseek-*", Provider: "deepseek"},
		},
		// Business code asks for "embed"; switching vendor is a config change.
		// Vectors from different models are not comparable: re-embed stored
		// documents when you switch.
		Aliases: map[string]string{"embed": "text-embedding-v4"},
	})
	must(err)
	ctx := context.Background()

	texts := make([]string, 25) // more than Qwen's 10 per call: split automatically
	for i := range texts {
		texts[i] = fmt.Sprintf("product description number %d", i)
	}
	cases := []llm.EmbedReq{
		{Model: "text-embedding-3-small", Inputs: texts, Dimensions: 512},
		{Model: "gemini-embedding-001", Inputs: texts, Dimensions: 768, TaskType: llm.TaskRetrievalDocument},
		{Model: "text-embedding-v4", Inputs: texts, Dimensions: 1024},
		{Model: "embed", Inputs: texts[:2]},
		{Model: "deepseek-v4-flash", Inputs: texts[:1]},
	}
	for _, req := range cases {
		resp, err := c.Embed(ctx, req)
		if errors.Is(err, llm.ErrUnsupported) {
			fmt.Printf("%-24s not supported: route embeddings to another vendor\n", req.Model)
			continue
		}
		if err != nil {
			log.Printf("%s: %v", req.Model, err)
			continue
		}
		fmt.Printf("%-24s %s: %d vectors x %d dims, %d tokens\n",
			req.Model, resp.Provider, len(resp.Vectors), len(resp.Vectors[0]), resp.Usage.InputTokens)
	}
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
