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
// Chat and streaming only: the DeepSeek API has no embeddings, image, batch
// or file endpoints, so the provider does not implement those interfaces and
// llm.Client returns llm.ErrUnsupported for them. Route embeddings to another
// vendor (OpenAI, Gemini or Qwen) by model name.
//
// # Thinking
//
// Thinking is on by default on current models. llm.Reasoning maps to the
// "thinking" switch and reasoning_effort: Effort "none" turns thinking off;
// "low" and "minimal" send low, "medium" and "high" send high, "max" and
// "xhigh" send max. BudgetTokens is ignored. Reasoning text is returned as
// a reasoning part and, when the assistant message is sent back in a later
// turn, it is echoed in reasoning_content, which DeepSeek requires for tool
// calls in thinking mode. Keep resp.Message unchanged when you append it.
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
