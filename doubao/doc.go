// Package doubao is the go-llm provider for Doubao on Volcengine Ark
// (ark.cn-beijing.volces.com), built on the go-llm/openaicompat engine for chat
// and on Ark's own endpoints for embeddings, images and files.
//
//	p, err := doubao.New(doubao.Config{APIKey: key})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
//		Routes: []llm.Route{{Pattern: "doubao-*", Provider: "doubao"}}})
//
// The model of a call is a model name (doubao-seed-2-1-lite-260915, with its date
// suffix) or an inference endpoint id (ep-...); route endpoint ids with an
// alias or a "ep-*" pattern.
//
// # Capabilities
//
// [Provider.Models] lists the platform's models with their endpoints, token
// limits and effort levels. A model must be activated in the Ark console: an
// inactive one fails with the "ModelNotOpen" error code.
//
// Chat and streaming, embeddings (text and multimodal), image generation,
// video generation (provider methods, not part of llm.Client) and files. Ark's batch
// inference runs on object storage with signed control-plane calls, and its
// voice APIs use other protocols: neither is covered, and llm.Client returns
// llm.ErrUnsupported for batches, speech and transcription. Ark has no rerank
// or token counting endpoint that fits the shared API.
//
// # Thinking
//
// llm.Reasoning maps to the "thinking" switch and reasoning_effort: Effort
// "none" turns thinking off; any other effort turns it on and is sent as
// reasoning_effort (minimal, low, medium, high, xhigh, max, ultra; a model
// accepts the tiers it supports); an empty effort turns thinking on.
// BudgetTokens is ignored. Reasoning text comes back as a reasoning part and
// is sent back on later turns in reasoning_content. Newer models also return
// encrypted_content that must be echoed on tool-call turns: that field is
// not modelled, so use Extra or the Compat SDK for those models.
// ChatReq.MaxTokens is sent as max_completion_tokens, which caps the thinking
// as well as the answer.
//
// # Structured output
//
// json_schema output is native on models that support it. For the others set
// Config.JSONObjectOnly: a JSON Schema request is then sent as JSON mode with
// the schema in a system message, as llm.ChatJSON expects.
//
// # Embeddings
//
// Text models (doubao-embedding, ...) use /embeddings with a batch of inputs,
// split at Config.MaxEmbedInputs. Multimodal models (doubao-embedding-vision,
// detected by "vision" in the name) use /embeddings/multimodal, where a call
// returns one vector, so Embed makes one call per input, at most
// Config.EmbedConcurrency at a time; Dimensions is then 1024 or 2048.
// EmbedParts embeds text, images and video together into one vector for
// cross-modal search.
//
// # Video
//
// CreateVideo starts a Seedance task and returns its id; GetVideo, WaitVideo,
// ListVideos and CancelVideo manage it. Options (ratio, fps, duration) go into
// the prompt text as flags: "a fox runs --ratio 16:9 --fps 24 --dur 5". The
// result is a temporary video URL: download it.
//
// # Images
//
// GenerateImage and EditImage use Seedream (doubao-seedream-*): a prompt,
// optional reference images, Size "2K", "4K" or "WIDTHxHEIGHT", N above 1 for
// a group of related images. Results are download URLs valid for about a day.
// Ark watermarks images by default; pass Extra {"watermark": false} to turn
// that off.
//
// # Files
//
// UploadFile stores a file for seven days (UploadFileExpiring sets 1 to 30
// days). New files are "processing": WaitFile polls until they are active.
// Reference documents with llm.FileRefPart and images with an image part that
// carries FileID. Uploaded files cannot be downloaded again.
//
// # Notes
//
// The wire formats follow Volcengine's documentation. The image, embedding
// and video endpoints have not been run against a live key: check the first
// call and report differences.
//
// # API documentation
//
//   - Chat API: https://www.volcengine.com/docs/82379/1298454
//   - Text and multimodal embeddings, video tasks (apifox mirror):
//     https://doubao.apifox.cn/265901295e0, https://doubao.apifox.cn/265905075e0,
//     https://doubao.apifox.cn/265914813e0, https://doubao.apifox.cn/265919615e0,
//     https://doubao.apifox.cn/265934148e0, https://doubao.apifox.cn/265939476e0
package doubao
