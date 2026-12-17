package deepseek

import (
	"encoding/json"
	"errors"

	llm "github.com/andywang2011/go-llm"
)

// TokenLogprob is the log probability of one generated token.
type TokenLogprob struct {
	Token string `json:"token"`
	// Logprob is -9999 when the token is outside the top 20.
	Logprob     float64 `json:"logprob"`
	Bytes       []int   `json:"bytes"`
	TopLogprobs []struct {
		Token   string  `json:"token"`
		Logprob float64 `json:"logprob"`
		Bytes   []int   `json:"bytes"`
	} `json:"top_logprobs"`
}

// Logprobs are the per-token probabilities of the answer and, in thinking
// mode, of the reasoning text.
type Logprobs struct {
	Content          []TokenLogprob `json:"content"`
	ReasoningContent []TokenLogprob `json:"reasoning_content"`
}

// ServerToolUse counts the web tool calls DeepSeek ran for the request.
type ServerToolUse struct {
	ToolSearch      int64 `json:"tool_search"`
	ToolFetch       int64 `json:"tool_fetch"`
	ToolImageSearch int64 `json:"tool_image_search"`
}

// ResponseDetails are the DeepSeek-only fields of a non-streaming reply.
type ResponseDetails struct {
	SystemFingerprint string
	// Title is set when ChatOptions.Title was on.
	Title string
	// Refusal names a blocked input, for example an image.
	Refusal string
	// Logprobs is set when ChatOptions.Logprobs was on.
	Logprobs *Logprobs
	// Annotations are citations from the web tools, as returned.
	Annotations []json.RawMessage
	// ServerToolCalls are the web tool calls DeepSeek made, as returned.
	ServerToolCalls []json.RawMessage
	// CacheHitTokens and CacheMissTokens split the prompt tokens.
	CacheHitTokens  int64
	CacheMissTokens int64
	// SafetyTokens are the output tokens spent on risk control (SafetyHigh).
	SafetyTokens  int64
	ServerToolUse ServerToolUse
}

// Details extracts the DeepSeek-only fields from resp.Raw. Streaming replies
// do not carry Raw; use the stream events for text, reasoning and usage.
func Details(resp *llm.ChatResp) (*ResponseDetails, error) {
	if resp == nil || len(resp.Raw) == 0 {
		return nil, errors.New("deepseek: response has no raw body (streamed replies have none)")
	}
	var raw struct {
		SystemFingerprint string `json:"system_fingerprint"`
		Choices           []struct {
			Logprobs *Logprobs `json:"logprobs"`
			Message  struct {
				Title           string            `json:"title"`
				Refusal         string            `json:"refusal"`
				Annotations     []json.RawMessage `json:"annotations"`
				ServerToolCalls []json.RawMessage `json:"server_tool_calls"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptCacheHitTokens  int64 `json:"prompt_cache_hit_tokens"`
			PromptCacheMissTokens int64 `json:"prompt_cache_miss_tokens"`
			CompletionDetails     struct {
				SafetyTokens int64 `json:"safety_tokens"`
			} `json:"completion_tokens_details"`
			ServerToolUse ServerToolUse `json:"server_tool_use"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(resp.Raw, &raw); err != nil {
		return nil, err
	}
	d := &ResponseDetails{
		SystemFingerprint: raw.SystemFingerprint,
		CacheHitTokens:    raw.Usage.PromptCacheHitTokens,
		CacheMissTokens:   raw.Usage.PromptCacheMissTokens,
		SafetyTokens:      raw.Usage.CompletionDetails.SafetyTokens,
		ServerToolUse:     raw.Usage.ServerToolUse,
	}
	if len(raw.Choices) > 0 {
		c := raw.Choices[0]
		d.Logprobs = c.Logprobs
		d.Title, d.Refusal = c.Message.Title, c.Message.Refusal
		d.Annotations, d.ServerToolCalls = c.Message.Annotations, c.Message.ServerToolCalls
	}
	return d, nil
}
