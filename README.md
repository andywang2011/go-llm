[![Go Reference](https://pkg.go.dev/badge/github.com/andywang2011/go-llm.svg)](https://pkg.go.dev/github.com/andywang2011/go-llm)
[![test](https://github.com/andywang2011/go-llm/actions/workflows/test.yml/badge.svg)](https://github.com/andywang2011/go-llm/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

One Go client for many LLM vendors: chat (streaming and not), tool calling,
structured output from Go types, reasoning, embeddings, batch jobs, files,
image generation and editing, speech and transcription, with model-name routing, aliases, retries and an observer for
usage and metrics. Vendors are separate modules built on their official SDKs,
so you only download the SDKs you use.

| Module | Vendor | Capabilities |
|---|---|---|
| `github.com/andywang2011/go-llm` | core: `Client`, routing, types, `llmtest` fake | |
| `github.com/andywang2011/go-llm/openaicompat` | Shared OpenAI-protocol engine: any OpenAI-compatible API (vLLM, Moonshot, gateways) | chat, embed, image, speech, transcribe, batch, file (as far as the vendor supports) |
| `github.com/andywang2011/go-llm/openai` | OpenAI | chat, embed, image (generate, edit, mask), speech, transcribe, batch, file |
| `github.com/andywang2011/go-llm/gemini` | Google Gemini Developer API | chat, embed, token counting, image, speech, transcribe, batch, file |
| `github.com/andywang2011/go-llm/qwen` | Qwen AI platform | chat, embed, rerank, image (async), speech, transcribe, batch, file |
| `github.com/andywang2011/go-llm/claude` | Anthropic Claude | chat, thinking, token counting, batch, file (no embedding, image or audio API exists) |
| `github.com/andywang2011/go-llm/doubao` | Doubao on Volcengine Ark | chat, embed (text and multimodal), image (Seedream), video (Seedance), file |
| `github.com/andywang2011/go-llm/deepseek` | DeepSeek | chat, files, speech, transcription, FIM, search, fetch, OCR, models, balance (no embedding API exists) |

## Install

```bash
go get github.com/andywang2011/go-llm@v0.1.0
go get github.com/andywang2011/go-llm/openai@v0.1.0   # and/or openaicompat, gemini, qwen, claude, doubao, deepseek
```

## Quick start

```go
oa, err := openai.New(openai.Config{APIKey: openaiKey})
// handle err
qw, err := qwen.New(qwen.Config{APIKey: qwenKey})
// handle err

c, err := llm.New(llm.Config{
    Providers: []llm.Provider{oa, qw},
    Routes:    []llm.Route{{Pattern: "qwen*", Provider: "qwen"}},
    Default:   "openai",
    Aliases:   map[string]string{"summary": "qwen-plus"},
})
// handle err
defer c.Close()

resp, err := c.Chat(ctx, llm.ChatReq{
    Model:    "summary", // alias -> qwen-plus -> qwen provider
    Messages: []llm.Message{llm.System("Be brief."), llm.User("What is a batch API?")},
})
// handle err
fmt.Println(resp.Text(), resp.Usage.TotalTokens)

for ev, err := range c.ChatStream(ctx, llm.ChatReq{Model: "gpt-4o-mini", Messages: msgs}) {
    // handle err; print ev.TextDelta
}

type Meta struct {
    Title string   `json:"title"`
    Tags  []string `json:"tags" enum:"retail,finance,tech"`
}
meta, _, err := llm.ChatJSON[Meta](ctx, c, llm.ChatReq{Model: "summary", Messages: msgs})
```

## Examples

Runnable programs, one scenario each, are in [examples/](examples): quickstart,
multiple vendors, AI gateway (Higress), SSE streaming, tool calling,
structured output, vision and PDF input, reasoning models, embedding search,
batch PDF parsing, large split batches, image generation and editing,
asynchronous image tasks, errors and retries, observer and billing, native
SDK escape hatches, custom providers, unit tests with `llmtest.Fake`,
long documents with qwen-long, DeepSeek thinking and tools, every DeepSeek
option (logprobs, web search, prefix, FIM, balance), DeepSeek files and tools, embeddings
from every vendor, JSON output (JSON mode, PDF to JSON live and in batches,
one struct on every vendor, nested extraction), speech and transcription,
meeting recordings to structured minutes, failover between models, and the
same chat and fixed-schema JSON code running direct to the vendors or through
a company gateway. Short compiled examples are in
[example_test.go](example_test.go); design notes are in
[docs/DESIGN.md](docs/DESIGN.md).

## License

[MIT](LICENSE)
