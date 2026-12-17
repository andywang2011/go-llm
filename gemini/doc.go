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
// output) and with Imagen models (text to image, predict endpoint),
// speech with TTS models, transcription with any audio model,
// batches (inline batchGenerateContent) and files (upload, get, delete).
//
// Inputs: text, images, PDFs and audio as inline bytes, as file URIs from
// [Provider.UploadFile] (use llm.FileRefPart), or as URLs the API accepts.
// Thought summaries are returned as reasoning parts and their signatures are
// sent back on later turns, which Gemini requires for multi-turn tool use.
//
// # Speech
//
// Gemini 2.5 TTS models (gemini-2.5-*-tts) run through generateContent and
// return WAV or raw PCM. Gemini 3 TTS models (gemini-3.*-tts) run through the
// Interactions API: Speech takes Instructions as the turn's delivery style and
// Format wav, pcm, mulaw or alaw; [Provider.SpeechDialogue] reads a script of
// up to two speakers; [Provider.SpeechStream] yields raw 24 kHz PCM chunks as
// they are produced. Inline tags such as <short pause> and <laugh> in the text
// control delivery. The Interactions wire format follows the documentation
// and has not been run against a live key.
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
