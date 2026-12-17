// Package claude is the go-llm provider for Claude (the Anthropic Messages
// API), built on github.com/anthropics/anthropic-sdk-go.
//
//	p, err := claude.New(claude.Config{APIKey: key})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
//		Routes: []llm.Route{{Pattern: "claude-*", Provider: "claude"}}})
//
// # Capabilities
//
// Chat and streaming, token counting (llm.Client.CountTokens), Message
// Batches (half price, results within 24 hours) and the Files API. The
// Anthropic API has no embedding, image or audio endpoints, so those return
// llm.ErrUnsupported; route them to another vendor by model name.
//
// # Server tools, caching and options
//
// [ChatOptions] adds server tools ([WebSearch], [WebFetch], [CodeExecution],
// [NewServerTool]), citations, service tier, inference geography and speed.
// A reply that used server tools keeps its raw content blocks in
// Message.Extra: append resp.Message to the history unchanged, which also
// continues a turn that stopped with "pause_turn". [Cached] marks a message as
// a prompt cache breakpoint; ChatOptions.CacheTTL caches the whole prefix.
// [Provider.Models], [Provider.GetModel], [Provider.ListFiles],
// [Provider.ListBatches] and [Provider.DeleteBatch] cover the listing
// endpoints. Admin, Skills and Managed Agents APIs are not wrapped; use
// [Provider.SDK] for them.
//
// # Requests
//
// The Messages API requires max_tokens: ChatReq.MaxTokens, else
// Config.DefaultMaxTokens (4096). System messages are joined into the system
// prompt. Consecutive tool results are sent as one user message, as the API
// requires. User parts: text, images (bytes, URL or file id) and documents
// (PDF bytes, URL or file id; text/* bytes as plain text). Audio parts are
// rejected. ChatReq.User becomes metadata.user_id; Seed is ignored. Extra is
// merged into the request body, so any documented field works.
//
// # Thinking
//
// llm.Reasoning.BudgetTokens turns on extended thinking with that budget (at
// least 1024). Effort alone uses adaptive thinking, where the model decides
// how long to think, steered by output_config.effort ("low" to "max"; minimal
// is low); Effort "none" turns thinking off; Exclude omits the thinking text.
// Thinking blocks come back as reasoning parts carrying their signature, and
// redacted blocks as reasoning parts with an empty text. Keep resp.Message
// unchanged when you append it to the history: Claude requires the signed
// thinking blocks of a tool-use turn to be sent back. Thinking and
// temperature settings interact; the API reports conflicts.
//
// # Structured output
//
// A JSON Schema response format (llm.ChatJSON, llm.JSONSchema) uses the
// native output_config.format, so the answer always matches the schema.
// JSON mode (llm.JSONObject) has no native equivalent and is sent as an
// instruction in the system prompt.
//
// # Usage
//
// Claude reports input tokens without cache hits; the provider adds the
// cache-read and cache-write tokens, so llm.Usage.InputTokens is the whole
// prompt and CachedInputTokens the cache-read part.
//
// # Batches and files
//
// CreateBatch sends one request per item; results arrive in any order, so
// match them by CustomID. Canceled and expired requests are errors. A file
// part made with llm.FileRefPart(file) references an uploaded image or PDF.
//
// # Design constraints
//
// Same as go-llm/openaicompat: no environment reads (the SDK's ANTHROPIC_*
// fallbacks are bypassed), retries in llm.Client, HeaderFunc on every
// request. Config.AuthToken sends a bearer token for gateways that do not
// take x-api-key.
//
// # API documentation
//
//   - Messages API: https://platform.claude.com/docs/en/api/messages
//   - Batch processing: https://platform.claude.com/docs/en/build-with-claude/batch-processing
//   - Files: https://platform.claude.com/docs/en/build-with-claude/files
//   - Token counting: https://platform.claude.com/docs/en/build-with-claude/token-counting
package claude
