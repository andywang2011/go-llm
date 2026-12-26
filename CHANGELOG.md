# Changelog

## Unreleased

- `openaicompat`: `Dialect.ThoughtSignatures` keeps the thought signature of Gemini tool calls (`extra_content.google.thought_signature`) in `ToolCall.Signature`, also in streams, and sends it back. Gemini 3 models refuse a tool result without it. Off by default.

- `llm`: failover. `Config.Fallbacks` lists, per model or alias, other models to try when the provider fails (outage, overload, rate limit, quota, bad key); `Config.Breaker` skips a provider that keeps failing. Chat, streaming (before the first event), embeddings, rerank, images, speech, transcription, batch creation and file upload fail over; polling, results and files stay with the provider in the reference. Fallbacks on another vendor do not receive `Extra`. `CallInfo.Failed` reports the targets given up on.

- `qwen`: realtime WebSocket sessions (`Realtime`, `RealtimeSession`, `RealtimeEvent`) for the omni, qwen-audio realtime, TTS realtime and ASR realtime models. `github.com/coder/websocket` becomes a direct dependency of the qwen module (it was already in its graph and is used by `deepseek`).

- `qwen`: native DashScope chat (`ChatNative`, `ChatNativeStream`, `NativeOptions`), streaming speech (`SpeechStream`), MiniMax speech models through `Speech`, audio tagging (`TagAudio`), a dedicated `file.go` with the file endpoints, and `ChatOptions` for forced search, search extension, tool usage, sources and citations, code interpreter, tool streaming, thinking display and penalties. `llm.Reasoning.Effort` is sent as `reasoning_effort` when no token budget is set. The retired gte-rerank-v2 is no longer mentioned.

- `qwen`: batches from an uploaded file (`CreateBatchFromFile`, embedding batches, name, description and callback), `GetBatchInfo` and `ListBatches` with the output and error file ids, `ListFiles`, audio generation (`GenerateAudio`) and music (`GenerateMusic`).

- `qwen`: native OCR (`OCR`, `OCRTask` constants), audio understanding (`UnderstandAudio`), multimodal embeddings (`EmbedMultimodal`), the SpeechSynthesizer endpoint for `qwen-audio-*` and `cosyvoice-*` speech models (format, rate, instruction, language hints), and `Path3D` for Tripo 3D tasks through `SubmitTask`. All Alibaba Cloud Model Studio references are removed: `IntlBaseURL`, `IntlNativeBaseURL`, `LegacyBaseURL` and `LegacyNativeBaseURL` are gone, and the API reference links point at platform.qianwenai.com.

- `qwen`: Responses and Conversations APIs, custom voices (`CreateVoice`, `ListVoices`, `DeleteVoice`), generic async tasks (`SubmitTask`, `GetTask`, `WaitTask`, `CancelTask`, `ListTasks`) for every other DashScope task service, `Partial` messages, and `ChatOptions` for preserved thinking, prompt cache and translation options; the default hosts are now the Qwen AI platform (`PlatformBaseURL`, `PlatformNativeBaseURL`). Verified live against the platform: chat, thinking, streaming, tools, JSON schema, partial mode, qwen-mt, web search (streaming), embeddings, rerank, Qwen-Image, TTS, files, Responses, Conversations, voices, task list, video submit.

- `qwen`: Qwen-Image models (`qwen-image*`) generate and edit images synchronously through the multimodal endpoint (one to three input images); Wan video tasks (`CreateVideo`, `GetVideo`, `WaitVideo`, media type constants); `ChatOptions` for web search (`enable_search`, `agent` and `agent_max` strategies), `top_k`, `repetition_penalty` and high-resolution vision input.

- `claude`: server tools (`WebSearch`, `WebFetch`, `CodeExecution`, `NewServerTool`) through `ChatOptions`, with the reply's raw blocks kept in `Message.Extra` and sent back unchanged (needed for `pause_turn`, citations and encrypted content); prompt caching (`Cached`, `CacheControl`, `ChatOptions.CacheTTL`); `ChatOptions` also covers `Citations`, `ServiceTier`, `InferenceGeo` and `Speed`; new `Models`, `GetModel`, `ListFiles`, `ListBatches` and `DeleteBatch`.

- `gemini`: Gemini 3 TTS models (`gemini-3.*-tts`) use the Interactions API:
  `Speech` (style from `Instructions`; wav, pcm, mulaw, alaw),
  `SpeechDialogue` (two speakers) and `SpeechStream` (raw PCM chunks).
  `llm.AudioMuLaw` and `llm.AudioALaw` added.

- `doubao`: checked against the live API: chat (effort levels, reasoning text,
  tools, JSON Schema, streaming) and files work. New `Provider.Models` lists
  models with endpoints, limits and effort levels. `Embed` reports the real
  error instead of a cancellation when several inputs fail together.
  Examples use current model names.

- `gemini`: Imagen models (`imagen-*`) are supported for text to image
  through the predict endpoint (the SDK offers it only on the enterprise
  backend, so the provider calls it over HTTP). Gemini image models already
  covered text to image and image plus text to image.

- New module `openaicompat`: the shared OpenAI-protocol engine (`Provider`,
  `Config`, `Dialect`, `Compatible`) that used to live in `openai`. `openai`
  is now a thin module that configures it with OpenAI's dialect
  (`openai.Config` has no `Dialect`; `openai.Provider` is an alias of
  `openaicompat.Provider`). `qwen`, `deepseek` and `doubao` depend on
  `openaicompat`, not on `openai`. `openaicompat.Config.BaseURL` is required.
  Use `openaicompat` for any other OpenAI-compatible endpoint. Tag
  `openaicompat/` before `openai/`, `qwen/`, `deepseek/` and `doubao/`.

- `deepseek`: checked against the live API and the current docs. Model names
  are `deepseek-flash` and `deepseek-v4-pro` (examples used a stale name).
  Web tool steps (`server_tool_calls`) are now kept on `resp.Message`, so
  appending it to the history echoes them back as the API requires. Logprobs
  together with SafetyHigh, Title or the web tools is rejected locally, as the
  API does.

- Enum-valued request fields are typed with named constants instead of bare
  strings: `Effort` (`EffortNone` ... `EffortMax`), `ToolChoiceMode`
  (`ToolModeAuto` ...), `ResponseFormatType` (`FormatJSONSchema` ...),
  `ImageQuality`, `ImageFormat`, `ImageBackground`, `ImageModeration`,
  `ImageStyle`, `InputFidelity`, `AudioFormat` and `EmbedTaskType`. String
  literals still compile where a constant is expected; code that stored these
  fields in a `string` variable needs a conversion.

## v0.1.0

First release. Core module `github.com/andywang2011/go-llm` and provider
modules `openaicompat`, `openai`, `gemini`, `qwen`, `claude`, `doubao` and `deepseek` share the version number.

### Added

- `llm.Client` with model routing (aliases, exact names, wildcard patterns,
  default provider, explicit `Provider` override), retries with backoff and
  Retry-After, and an `Observer` that sees usage, attempts and errors but no
  content.
- Capabilities: chat, streaming (`iter.Seq2`), tool calling, structured
  output, reasoning, multimodal input (images, PDFs, audio, file references),
  embeddings, image generation and editing, asynchronous image tasks, batch
  jobs (create, get, cancel, wait, streamed results) and files.
- `*llm.Error` with sentinels (`ErrRateLimited`, `ErrAuth`,
  `ErrContextTooLong`, ...), `Retryable` and `RetryAfter`.
- Gateway support: `HeaderFunc`, `HigressHeaders`.
- `llmtest.Fake`: in-memory provider with scripted replies and recorded
  requests.
- `openai`: OpenAI on openai-go v4, with the shared `openaicompat` engine
  (`Dialect` for vendor differences).
- `gemini`: Gemini Developer API on google.golang.org/genai (inline batches).
- `qwen`: DashScope compatible mode plus native asynchronous image tasks and
  qwen-long `fileid://` handling.
- Rerank (`Client.Rerank`, `llm.RerankProvider`): qwen via the native text
  rerank API (qwen3-rerank, gte-rerank-v2).
- `Client.CountTokens` (`llm.CountTokensProvider`): claude and gemini. The Developer API
  takes no system prompt or tools there, so they are counted as plain text.
- `doubao`: Doubao on Volcengine Ark: chat with the thinking switch and
  reasoning_effort, text and multimodal embeddings (`Embed`, `EmbedParts`),
  Seedream images, Seedance video tasks (`CreateVideo`, `GetVideo`,
  `WaitVideo`, `ListVideos`, `CancelVideo`) and the Files API (`WaitFile`). Batch inference and voice are not
  covered.
- `claude`: Claude on anthropic-sdk-go: chat, streaming, extended and adaptive
  thinking with signature round-trip, native JSON Schema output, PDF and image
  parts, token counting, Message Batches and the Files API.
- `deepseek`: DeepSeek chat and streaming with the thinking switch,
  reasoning_effort, reasoning echo for tool calls and cache-hit usage;
  `ChatOptions` (thinking, logprobs, safety_check, title, user_id, web search
  and link reading tools), `Details` for the DeepSeek-only reply fields,
  chat prefix completion (`Prefix`), strict tools on the beta endpoint, FIM
  completion (`Complete`, `CompleteStream`), `Models` and `Balance`.
  Files (`UploadFile`, `UploadFileExpiring`, `GetFile`, `DeleteFile`,
  `ListFiles`; documents are uploaded for text recognition), `Speech`,
  `SpeechStream` and `Transcribe` through the tools endpoints, `Search`,
  `Fetch` and `OCR`, raw `Messages` / `Responses` calls with SSE streams
  (`OutputText`, `MessageText`), `LatestReminder`, and streaming
  text-to-speech over WebSocket (`SpeechSocket`, `SpeechChunks`; the
  `deepseek` module now depends on github.com/coder/websocket, already part
  of openai-go's dependency graph).
- `llm.Role` accepts vendor-defined values; `openai.Dialect.ExtraRoles`
  declares which ones an OpenAI-compatible provider sends.
- `llm.Message.Extra`: per-message vendor fields for OpenAI-compatible
  providers (assistant messages).
- Embeddings split large requests to each vendor's per-call limit
  (`MaxEmbedInputs`: OpenAI 2048, Gemini 100, Qwen 10); `llm.EmbedInChunks`
  does the same for custom providers.
- Audio: `Client.Speech` (text to speech) and `Client.Transcribe` (speech to
  text) on OpenAI, Gemini and Qwen; `llmtest.Fake` round-trips them.
- Structured output: `SchemaFor` / `MustSchemaFor` build JSON Schema from Go
  types (`json`, `desc`, `enum` tags; pointers are nullable), `ChatJSON`
  returns a typed result, `SchemaSetEnum` sets run-time enums,
  `SchemaInstruction` and `openai.Dialect.JSONObjectOnly` fall back to JSON
  mode (DeepSeek; Qwen with `Config.JSONObjectOnly`).
- Images: `Client.EditImage`; `ImageReq` gains `Background`, `Compression`,
  `Moderation`, `Style` and `InputFidelity`; OpenAI edit inputs and masks may
  be URLs (downloaded without credentials).
- `openai.Dialect.EchoReasoning` sends earlier reasoning back in the
  dialect's reasoning field.

### Known limits

- openai-go v4 refuses to send an API key over plain HTTP to a non-loopback
  host: gateways must use HTTPS.
- Gemini batches are inline only (about 20 MB per job) and `FileContent` is
  not supported; Imagen models are not available on the Gemini Developer API.
- DeepSeek has no embedding, image or batch API and cannot return file
  bodies. Messages and Responses are raw JSON calls, not mapped onto
  `ChatReq`. DeepSeek's wire details follow its documentation and are not
  verified against a live key. Streamed chat chunks
  do not carry logprobs, title or annotations.
- Qwen image endpoints follow the DashScope documentation; field names for
  image editing functions vary by model and go through `Extra`.
