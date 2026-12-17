// Package gemini is the go-llm provider for the Google Gemini Developer API,
// built on the official google.golang.org/genai SDK.
//
//	p, err := gemini.New(gemini.Config{APIKey: key})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
//		Routes: []llm.Route{{Pattern: "gemini-*", Provider: "gemini"}}})
//
// # Capabilities
//
// Chat and streaming (generateContent), embeddings (embedContent), image
// generation and editing with Gemini image models (generateContent with image
// output; Imagen is not offered by the SDK on the Gemini Developer API),
// speech with TTS models (WAV or raw PCM), transcription with any audio model,
// batches (inline batchGenerateContent) and files (upload, get, delete).
//
// Inputs: text, images, PDFs and audio as inline bytes, as file URIs from
// [Provider.UploadFile] (use llm.FileRefPart), or as URLs the API accepts.
// Thought summaries are returned as reasoning parts and their signatures are
// sent back on later turns, which Gemini requires for multi-turn tool use.
//
// # Limits
//
//   - Batches are created inline, which the API caps at about 20 MB of
//     requests; split larger jobs with llm.Chunk. Batch windows are fixed by
//     Google (llm.BatchCreateReq.Window is ignored).
//   - Uploaded files cannot be downloaded again: FileContent returns
//     llm.ErrUnsupported.
//
// # Design constraints
//
//   - The SDK's environment fallbacks (GEMINI_API_KEY, GOOGLE_API_KEY,
//     GOOGLE_GEMINI_BASE_URL, GOOGLE_GENAI_USE_VERTEXAI, ...) are never used:
//     every client field is set explicitly from [Config].
//   - SDK retries stay off; llm.Client retries.
//   - [Config.HeaderFunc] runs on every request, for gateways.
//   - [Provider.SDK] returns the configured *genai.Client for API areas this
//     package does not wrap.
//
// # API documentation
//
//   - Gemini API reference: https://ai.google.dev/api
//   - Text generation: https://ai.google.dev/api/generate-content
//   - Embeddings: https://ai.google.dev/api/embeddings
package gemini
