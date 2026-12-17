// Parse a PDF into fixed-format JSON, the way a content pipeline does:
// a multilingual title, summary and tags, where tags must come from the
// site's own tag list (loaded at run time), plus a Markdown report in a
// second call. One live call per document; see 24-batch-pdf-to-json for the
// batch version.
//
//	OPENAI_API_KEY=... go run ./23-pdf-to-json report.pdf
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

// ArticleMeta is the fixed format. desc tags are instructions to the model.
type ArticleMeta struct {
	ZhTitle   string   `json:"zh_title" desc:"Simplified Chinese title, at most 30 characters"`
	ZhSummary string   `json:"zh_summary" desc:"Simplified Chinese summary, at most 200 characters"`
	ZhTags    []string `json:"zh_tags" desc:"1 to 5 tags from the allowed list"`
	EnTitle   string   `json:"en_title" desc:"English title, at most 15 words"`
	EnSummary string   `json:"en_summary" desc:"English summary, at most 80 words"`
	EnTags    []string `json:"en_tags" desc:"1 to 5 tags from the allowed list"`
	JaTitle   string   `json:"ja_title" desc:"Japanese title"`
	JaSummary string   `json:"ja_summary" desc:"Japanese summary"`
	JaTags    []string `json:"ja_tags" desc:"1 to 5 tags from the allowed list"`
	Industry  string   `json:"industry" enum:"retail,finance,technology,healthcare,other"`
	PageCount *int     `json:"page_count" desc:"null when unknown"`
}

// loadTags stands in for a database query of the channel's tags in each
// language. The demo values are placeholders; a real tag table returns the
// Chinese and Japanese names for zh and ja.
func loadTags() (zh, en, ja []string) {
	en = []string{"Retail", "Consumer insight", "Digital marketing"}
	for _, t := range en {
		zh = append(zh, t+" (zh)")
		ja = append(ja, t+" (ja)")
	}
	return zh, en, ja
}

const outlinePrompt = `Turn the document into a detailed Markdown report in Simplified Chinese.
Use headings, lists and bold text. Output Markdown only: no code fences, no horizontal rules, no commentary.`

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: 23-pdf-to-json <file.pdf>")
	}
	pdf, err := os.ReadFile(os.Args[1])
	must(err)
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	must(err)
	ctx := context.Background()
	doc := llm.PDF(pdf, filepath.Base(os.Args[1]))

	// Schema from the struct, then restrict the tag fields to today's list.
	schema, err := llm.SchemaFor[ArticleMeta]()
	must(err)
	zh, en, ja := loadTags()
	must(llm.SchemaSetEnum(schema, "zh_tags", zh))
	must(llm.SchemaSetEnum(schema, "en_tags", en))
	must(llm.SchemaSetEnum(schema, "ja_tags", ja))

	meta, resp, err := llm.ChatJSON[ArticleMeta](ctx, c, llm.ChatReq{
		Model: "gpt-4o-mini",
		Messages: []llm.Message{
			llm.System("You are an editor. Read the document and fill in every field."),
			llm.UserParts(doc, llm.Text("Allowed tags:\n"+strings.Join(append(append(zh, en...), ja...), ", "))),
		},
		ResponseFormat: llm.JSONSchema("article_meta", schema),
		MaxTokens:      2000,
	})
	if err != nil {
		if resp != nil {
			log.Printf("raw: %s", resp.Text())
		}
		log.Fatal(err)
	}
	fmt.Printf("zh: %s %v\nen: %s %v\nja: %s %v\nindustry: %s\n",
		meta.ZhTitle, meta.ZhTags, meta.EnTitle, meta.EnTags, meta.JaTitle, meta.JaTags, meta.Industry)
	fmt.Printf("usage: %d in / %d out tokens\n", resp.Usage.InputTokens, resp.Usage.OutputTokens)

	// Second call: free-form Markdown, no JSON.
	out, err := c.Chat(ctx, llm.ChatReq{
		Model:     "gpt-4o-mini",
		Messages:  []llm.Message{llm.System(outlinePrompt), llm.UserParts(doc)},
		MaxTokens: 16000,
	})
	must(err)
	md := llm.StripCodeFence(out.Text()) // in case the model adds a fence anyway
	must(os.WriteFile("report.md", []byte(md), 0o600))
	fmt.Println("wrote report.md,", len(md), "bytes")
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
