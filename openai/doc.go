// Package openai is the go-llm provider for the OpenAI API and for any
// OpenAI-compatible endpoint (DeepSeek, Doubao/Volcengine Ark, Moonshot,
// self-hosted vLLM, AI gateways such as Higress), built on the official
// github.com/openai/openai-go SDK.
//
//	p, err := openai.New(openai.Config{APIKey: key})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
//
// For a compatible endpoint, set BaseURL and pass [Compatible] (or a custom
// [Dialect]) so request and response quirks are handled:
//
//	p, err := openai.New(openai.Config{
//		Name: "deepseek", BaseURL: "https://api.deepseek.com/v1", APIKey: key,
//		Dialect: openai.Compatible(),
//	})
//
// # Capabilities
//
// Chat and streaming (Chat Completions API), embeddings, image generation and
// editing (with mask, several input images, transparent background,
// compression, input fidelity; inputs by bytes or URL), speech
// (/audio/speech), transcription (/audio/transcriptions, segments with
// whisper-1), batches (JSONL upload + Batch API) and files. Dialect
// JSONObjectOnly turns JSON Schema requests into JSON mode for vendors
// without JSON Schema. Text, image, PDF
// (inline bytes or file id) and audio inputs are supported; PDF by URL is not
// (download it and pass the bytes).
//
// # Design constraints
//
//   - The SDK's environment defaults (OPENAI_API_KEY, OPENAI_BASE_URL,
//     OPENAI_ORG_ID, ...) are never read: the provider builds the SDK
//     services directly from [Config].
//   - SDK retries are disabled; [llm.Client] retries.
//   - [Config.HeaderFunc] runs on every request, including batch and file
//     calls, so a gateway that routes on a model header works for batches too.
//   - [Provider.SDK] exposes the configured SDK services for API areas this
//     package does not wrap; per-call headers are then the caller's job.
package openai
