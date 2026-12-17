// Package qwen is the go-llm provider for Alibaba Cloud Model Studio
// (DashScope): Qwen chat, embeddings, batches and files through the
// OpenAI-compatible mode (via the go-llm/openai provider), plus the native
// asynchronous image API (Wanx / Qwen image models), which has no
// OpenAI-compatible form.
//
//	p, err := qwen.New(qwen.Config{APIKey: key})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
//		Routes: []llm.Route{{Pattern: "qwen*", Provider: "qwen"}, {Pattern: "wan*", Provider: "qwen"}}})
//
// For the international site use [IntlBaseURL] and [IntlNativeBaseURL].
//
// # Dialect
//
// llm.Reasoning maps to enable_thinking / thinking_budget; reasoning text is
// read from reasoning_content; MaxTokens is sent as max_tokens.
//
// # Long documents
//
// Upload a document with llm.PurposeFileExtract and reference it with
// llm.FileRefPart in a user message: the provider moves it into a
// "fileid://..." system message, which is how qwen-long reads files.
//
// # Images
//
// GenerateImage submits a task and polls it every [Config.ImagePollInterval]
// until it finishes or ctx ends. SubmitImage and GetImageTask expose the two
// steps for applications that poll elsewhere. Results are URLs that expire
// (about 24 hours): download and store them promptly. Without Inputs the
// text-to-image endpoint is used; with Inputs the image-to-image endpoint,
// where Extra["function"] names the edit function and Inputs and Mask must be
// URLs. Other Extra keys are sent as parameters.
//
// # Audio
//
// Speech uses the native Qwen-TTS API (qwen3-tts-flash) and downloads the
// returned URL. Transcribe uses Qwen-ASR (qwen3-asr-flash) through the
// compatible chat API with an input_audio part. Both follow the DashScope
// documentation of December 2026.
//
// # Structured output
//
// JSON Schema works on the qwen-plus and qwen-max families in non-thinking
// mode. For other models set [Config.JSONObjectOnly] to send JSON mode with
// the schema in a system message.
//
// # Design constraints
//
// Same as go-llm/openai: no environment reads, retries in llm.Client,
// HeaderFunc on every request (native image calls included).
//
// # API documentation
//
//   - Base URLs: https://www.alibabacloud.com/help/en/model-studio/base-url
//   - Rerank: https://www.alibabacloud.com/help/en/model-studio/text-rerank-api
//   - Qwen-TTS: https://www.alibabacloud.com/help/en/model-studio/qwen-tts
package qwen
