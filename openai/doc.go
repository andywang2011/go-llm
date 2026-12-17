// Package openai is the go-llm provider for the OpenAI API.
//
//	p, err := openai.New(openai.Config{APIKey: key})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
//
// It configures the shared OpenAI-protocol engine (module openaicompat) with
// OpenAI's dialect: chat and streaming, embeddings, image generation and
// editing, speech, transcription, batches and files. Other vendors that
// speak the same protocol (vLLM, Moonshot, gateways) use openaicompat
// directly, or their own module (deepseek, qwen, doubao).
//
// The SDK's environment defaults (OPENAI_API_KEY, ...) are never read.
// [Provider.SDK] exposes the configured official SDK services for areas this
// library does not wrap.
//
// # API documentation
//
//   - OpenAI API reference: https://platform.openai.com/docs/api-reference
package openai
