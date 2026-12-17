// Package openaicompat is the shared engine behind every go-llm provider whose
// vendor speaks the OpenAI wire protocol: OpenAI itself (see the openai
// module), DeepSeek, Qwen, Doubao, Moonshot, self-hosted vLLM and AI
// gateways such as Higress. It is built on the official
// github.com/openai/openai-go SDK.
//
// Vendor modules wrap it and add their own parameters; use it directly for
// an endpoint that has no module of its own. A [Dialect] describes how the
// vendor differs from OpenAI:
//
//	p, err := openaicompat.New(openaicompat.Config{
//		Name: "moonshot", BaseURL: "https://api.moonshot.cn/v1", APIKey: key,
//		Dialect: openaicompat.Compatible(),
//	})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
//
// # Capabilities
//
// Chat and streaming (Chat Completions API), embeddings, image generation and
// editing (with mask, several input images, transparent background,
// compression, input fidelity; inputs by bytes or URL), speech
// (/audio/speech), transcription (/audio/transcriptions, segments with
// whisper-1), batches (JSONL upload + Batch API) and files. A vendor that
// lacks an area fails the call with its own error. Dialect JSONObjectOnly
// turns JSON Schema requests into JSON mode for vendors without JSON Schema.
// Text, image, PDF (inline bytes or file id) and audio inputs are supported;
// PDF by URL is not (download it and pass the bytes).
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
//
// # API documentation
//
//   - OpenAI API reference (the protocol): https://platform.openai.com/docs/api-reference
package openaicompat
