// Package deepseek is the go-llm provider for the DeepSeek API
// (api.deepseek.com), built on the go-llm/openai provider with DeepSeek's
// dialect.
//
//	p, err := deepseek.New(deepseek.Config{APIKey: key})
//	c, err := llm.New(llm.Config{Providers: []llm.Provider{p},
//		Routes: []llm.Route{{Pattern: "deepseek-*", Provider: "deepseek"}}})
//
// # Capabilities
//
// Chat and streaming through llm.Client. The DeepSeek API has no embeddings,
// image or batch endpoints, so the provider does not implement those interfaces and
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
// # Not covered
//
// The Responses and Messages (Anthropic style) endpoints, the Files, OCR,
// speech and web fetch tool endpoints, the latest_reminder role and echoing
// server_tool_calls back on a later turn are not modelled. Streamed chunks
// carry text, reasoning, tool calls and usage only: logprobs, title and
// annotations need a non-streaming call. Use Compat().SDK() or Extra for the rest.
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
// Same as go-llm/openai: no environment reads, retries in llm.Client,
// HeaderFunc on every request.
package deepseek
