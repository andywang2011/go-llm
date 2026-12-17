// Package deepseek is the go-llm provider for the DeepSeek API
// (api.deepseek.com), built on the go-llm/openaicompat engine with DeepSeek's
// dialect.
//
//	p, err := deepseek.New(deepseek.Config{APIKey: key})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
//		Routes: []llm.Route{{Pattern: "deepseek-*", Provider: "deepseek"}}})
//
// # Capabilities
//
// Chat, streaming, files, speech and transcription through llm.Client. The
// DeepSeek API has no embeddings, image or batch endpoints, so the provider does not implement those interfaces and
// llm.Client returns llm.ErrUnsupported for them. Route embeddings to another
// vendor (OpenAI, Gemini or Qwen) by model name.
//
// # Thinking
//
// Thinking is on by default on current models. llm.Reasoning maps to the
// "thinking" switch and reasoning_effort: Effort "none" turns thinking off;
// "low" and "minimal" send low, "medium", "high" and "xhigh" send high (DeepSeek's
// own mapping), "max" sends max. BudgetTokens is ignored. Reasoning text is returned as
// a reasoning part and, when the assistant message is sent back in a later
// turn, it is echoed in reasoning_content, which DeepSeek requires for tool
// calls in thinking mode. Keep resp.Message unchanged when you append it.
//
// # DeepSeek-only parameters
//
// ChatOptions covers what llm.ChatReq does not model: an explicit thinking
// switch, logprobs and top_logprobs, safety_check, title, user_id, and the
// web search and link reading tools. Apply writes them into req.Extra, and
// Details reads the DeepSeek-only reply fields (logprobs, title,
// annotations, server tool calls, cache and safety token counts) from
// resp.Raw. ChatReq.User is sent as user_id. Temperature, TopP, Stop,
// MaxTokens, Tools, ToolChoice and ResponseFormat use the shared fields.
//
// # Beta features
//
// Chat prefix completion (deepseek.Prefix), strict tools (llm.Tool.Strict)
// and FIM completion use Config.BetaBaseURL (default BaseURL + "/beta");
// the provider picks the endpoint itself. FIM and the account endpoints are
// methods of the provider, not of llm.Client: Complete, CompleteStream,
// Models and Balance. They are not retried.
//
// # Files
//
// llm.Client.UploadFile, GetFile and DeleteFile work, and a file part made
// with llm.FileRefPart goes into chat as file_id. A PDF, Word or PowerPoint
// file uploaded with the default purpose is sent as text_recognition (DeepSeek
// rejects user_data for documents); pass PurposeRichLayout to keep the images
// inside it. UploadFileExpiring sets a lifetime, ListFiles pages the account's
// files. DeepSeek cannot return file bodies, so FileContent is unsupported.
//
// # Audio
//
// llm.Client.Speech and Transcribe use the text-to-speech and speech
// recognition tools. Voices are VoiceStella and VoiceTide, formats wav and
// pcm (24 kHz, 16-bit, mono); SpeechStream returns the audio while it is
// synthesized. Transcribe takes 16-bit PCM WAV or Ogg Opus bytes and returns
// text and duration, without timestamps. SpeechSocket opens the streaming
// WebSocket mode (Send, Finish, Audio, Close) and SpeechChunks wires a stream
// of text, such as a chat answer, to a stream of audio frames; frames are raw
// 24 kHz 16-bit mono PCM or Opus packets. Limits are checked before sending:
// speech text up to 10000 billable characters (a CJK character counts 2),
// audio up to 8 MiB (and 120 seconds). The Model field only routes the call.
//
// # Tools and raw endpoints
//
// Search, Fetch and OCR wrap the search, web fetch and OCR tools. Messages,
// MessagesStream, Responses and ResponsesStream call the Anthropic-style
// and OpenAI Responses endpoints with a body you build (map, struct or
// json.RawMessage) and return raw JSON or SSE events, because their content
// blocks and items do not map onto llm.ChatReq. OutputText and MessageText
// read the answer text of their replies; "error" events in a stream become
// *llm.Error. OCR failures that DeepSeek reports inside a 200 reply also
// become *llm.Error. None of the provider methods outside the llm interfaces
// are retried. Files uploaded with UploadFile are referenced in Responses as
// {"type": "input_file", "file_id": id} and in Messages as a document block
// with the header "anthropic-beta: files-api-2025-04-14".
//
// LatestReminder builds the per-turn date, place, platform and language
// message (role latest_reminder) for chat and Messages.
//
// # Not covered
//
// The Anthropic-style Files API (the same files are available through
// UploadFile), and echoing server_tool_calls back on a later chat turn. Web
// search and link reading cannot be combined with SafetyHigh or Title; the
// provider rejects that before sending. Streamed
// chat chunks carry text, reasoning, tool calls and usage only: logprobs,
// title and annotations need a non-streaming call.
//
// # Structured output
//
// DeepSeek has JSON mode but not JSON Schema: a JSON Schema request (for
// example from llm.ChatJSON) is sent as JSON mode with the schema in a
// system message, so the same code works; check values the schema cannot
// enforce.
//
// # Usage
//
// Cache hits (prompt_cache_hit_tokens) are reported as
// llm.Usage.CachedInputTokens on non-streaming calls.
//
// # Design constraints
//
// Same as go-llm/openaicompat: no environment reads, retries in llm.Client,
// HeaderFunc on every request.
//
// # API documentation
//
//   - API overview: https://api-docs.deepseek.com/zh-cn/api/
//   - Error codes: https://api-docs.deepseek.com/zh-cn/quick_start/error_codes/
//   - Responses guide: https://api-docs.deepseek.com/zh-cn/guides/responses_api/
//   - Anthropic-compatible API guide: https://api-docs.deepseek.com/zh-cn/guides/anthropic_api
//   - Web tools: https://api-docs.deepseek.com/zh-cn/guides/web_tools/
package deepseek
