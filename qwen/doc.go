// Package qwen is the go-llm provider for the Qwen AI platform
// (platform.qianwenai.com): Qwen chat, embeddings, batches and files through the
// OpenAI-compatible mode (via the go-llm/openaicompat engine), plus the native
// asynchronous image API (Wanx / Qwen image models), which has no
// OpenAI-compatible form.
//
//	p, err := qwen.New(qwen.Config{APIKey: key})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
//		Routes: []llm.Route{{Pattern: "qwen*", Provider: "qwen"}, {Pattern: "wan*", Provider: "qwen"}}})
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
// Models named qwen-image* (Qwen-Image text to image and editing) use the
// synchronous multimodal endpoint instead: GenerateImage returns the URLs at
// once, editing takes one to three Inputs and no Mask, and SubmitImage returns
// llm.ErrUnsupported for them.
//
// # Video
//
// [Provider.CreateVideo], [Provider.GetVideo] and [Provider.WaitVideo] drive
// the Wan 2.7 video models: text to video, first frame, first and last frame,
// clip continuation, reference to video and video editing, selected by the
// model and the [VideoMedia] types. Video URLs expire after about 24 hours.
//
// # Chat options
//
// [ChatOptions] sets web search, top_k, repetition penalty, high-resolution
// vision input, preserved thinking, prompt caching and qwen-mt translation
// options. [Partial] builds a partial-mode (prefix continuation) message.
//
// # Chat
//
// Chat and ChatStream use the OpenAI-compatible API. [Provider.ChatNative] and
// [Provider.ChatNativeStream] use the native DashScope API with the same
// llm.ChatReq: tools, JSON mode, reasoning, partial mode and [ChatOptions]
// work in both, and the native calls add the AI security guardrail
// ([NativeOptions]) and search sources and citations. [NativeAuto] sends Qwen
// 3.5 and later, vision and omni models to the multimodal endpoint and the
// rest to the text endpoint. Omni audio output is not wrapped.
//
// # Batches and files
//
// CreateBatch, GetBatch, CancelBatch, BatchResults and the file methods come
// from the shared OpenAI-compatible engine. [Provider.CreateBatchFromFile]
// takes an uploaded JSONL file and also serves embedding batches,
// [Provider.GetBatchInfo] and [Provider.ListBatches] return the output and
// error file ids, and [Provider.ListFiles] lists uploads. Pass ds_name,
// ds_description and the finish callback through [BatchFileReq].
//
// # Audio generation
//
// [Provider.GenerateAudio] (qwen-audio-3.1-tts-next: a text prompt with up to
// three reference voices) and [Provider.GenerateMusic] (Fun-Music) return the
// audio downloaded from the 24-hour result URL. [Provider.SpeechStream] streams
// speech chunks, MiniMax speech models work through Speech, and
// [Provider.TagAudio] tags sounds and speech in a recording.
//
// # Realtime
//
// [Provider.Realtime] opens the realtime WebSocket shared by the omni models
// (voice and video conversation), qwen-audio-3.x-realtime (voice
// conversation), qwen3-tts-flash-realtime (text to speech) and
// qwen3-asr-flash-realtime (speech recognition). Configure the session with
// Update, send audio, images or text, and read Events: audio deltas arrive
// decoded, transcripts as deltas, tool calls whole, errors with Err set. The
// WebRTC and AOQ transports and the other realtime families (qwen-audio-tts
// and cosyvoice WebSocket, Fun-ASR, live translation) are not wrapped.
//
// # Other services
//
// [Provider.Responses] and [Provider.GetResponse] call the Responses API,
// [Provider.CreateConversation] and friends the Conversations API, and
// [Provider.CreateVoice], [Provider.ListVoices] and [Provider.DeleteVoice]
// manage cloned voices. [Provider.SubmitTask], [Provider.GetTask],
// [Provider.WaitTask], [Provider.CancelTask] and [Provider.ListTasks] cover
// every other asynchronous service (image editing, outpainting, virtual
// try-on, image translation, qwen-mt-uni, file transcription): pass the path
// constants such as [PathImageEdit] and read the results from Task.Raw.
// Not wrapped: the Anthropic-compatible endpoint, the decision model, and the Agent infrastructure APIs (managed
// agents, knowledge base, memory, sandbox, MCP, skills).
//
// # Hosts
//
// The defaults are [PlatformBaseURL] and [PlatformNativeBaseURL]
// (maas.qianwenaiapi.com). Set Config.BaseURL and Config.NativeBaseURL to use
// a gateway or another host.
//
// # Design constraints
//
// Same as go-llm/openaicompat: no environment reads, retries in llm.Client,
// HeaderFunc on every request (native image calls included).
//
// # API documentation
//
//   - Index and OpenAPI specs: https://platform.qianwenai.com/docs/llms.txt
//   - Chat: https://platform.qianwenai.com/docs/openapi-openai-chat.json
//   - Rerank: https://platform.qianwenai.com/docs/openapi-reranking.json
//   - Qwen-TTS: https://platform.qianwenai.com/docs/api-reference/speech-synthesis/qwen-tts.md
//   - Qwen-Image: https://platform.qianwenai.com/docs/openapi-qwen-image.json
//   - Video: https://platform.qianwenai.com/docs/developer-guides/video-generation/text-to-video.md
package qwen
