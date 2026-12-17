package deepseek

import (
	"maps"
	"strings"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// webToolsKey carries the requested web tools from [ChatOptions.Apply] to the
// provider, which removes it before the request is sent.
const webToolsKey = "go-llm.deepseek.web_tools"

// ChatOptions are the DeepSeek-only chat parameters that llm.ChatReq does not
// model. The shared parameters (Temperature, TopP, Stop, MaxTokens, Tools,
// ToolChoice, ResponseFormat, Reasoning, User) stay on llm.ChatReq.
//
//	opts := deepseek.ChatOptions{Logprobs: true, TopLogprobs: 3, Title: true}
//	opts.Apply(&req)
type ChatOptions struct {
	// Thinking forces the thinking switch on or off. Nil leaves it to
	// ChatReq.Reasoning, and if that is nil too, to the model default (on).
	// An explicit value wins over reasoning_effort.
	Thinking *bool
	// ReasoningEffort is sent as-is ("none", "low", "high", "max") and wins
	// over ChatReq.Reasoning.
	ReasoningEffort string
	// Logprobs returns per-token log probabilities; read them with [Details].
	// The API rejects it together with SafetyHigh, Title, WebSearch and ReadURL.
	Logprobs bool
	// TopLogprobs is how many alternatives per token (0 to 20); needs Logprobs.
	TopLogprobs int
	// SafetyHigh turns on basic risk control for input and output
	// (safety_check level "high").
	SafetyHigh bool
	// Title asks for a short conversation title; read it with [Details].
	Title bool
	// UserID isolates cache and scheduling per end user. Letters, digits,
	// "_" and "-", at most 512 bytes. ChatReq.User is sent here as well.
	UserID string
	// WebSearch adds DeepSeek's web search tool.
	WebSearch bool
	// ReadURL adds the tool that reads links in the last user message.
	ReadURL bool
}

// Apply writes the options into req.Extra. Call it after setting the other
// fields; it never modifies the caller's map.
func (o ChatOptions) Apply(req *llm.ChatReq) {
	extra := maps.Clone(req.Extra)
	if extra == nil {
		extra = map[string]any{}
	}
	if o.Thinking != nil {
		typ := "disabled"
		if *o.Thinking {
			typ = "enabled"
		}
		extra["thinking"] = map[string]any{"type": typ}
	}
	if o.ReasoningEffort != "" {
		extra["reasoning_effort"] = o.ReasoningEffort
	}
	if o.Logprobs {
		extra["logprobs"] = true
		if o.TopLogprobs > 0 {
			extra["top_logprobs"] = o.TopLogprobs
		}
	}
	if o.SafetyHigh {
		extra["safety_check"] = map[string]any{"level": "high"}
	}
	if o.Title {
		extra["title"] = map[string]any{"enabled": true}
	}
	if o.UserID != "" {
		extra["user_id"] = o.UserID
	}
	var web []string
	if o.WebSearch {
		web = append(web, "deepseek_web_search")
	}
	if o.ReadURL {
		web = append(web, "deepseek_read_url")
	}
	if len(web) > 0 {
		extra[webToolsKey] = web
	}
	req.Extra = extra
}

// Prefix builds the final assistant message of a chat prefix completion: the
// model continues from text instead of starting fresh (force a format, or a
// code block opening). It must be the last message; the provider then uses
// the beta endpoint.
func Prefix(text string) llm.Message {
	m := llm.Assistant(text)
	m.Extra = map[string]any{"prefix": true}
	return m
}

// PrefixWithReasoning is [Prefix] for thinking mode: reasoning is the chain
// of thought the model continues from.
func PrefixWithReasoning(text, reasoning string) llm.Message {
	m := Prefix(text)
	m.Parts = append([]llm.Part{{Type: llm.PartReasoning, Text: reasoning}}, m.Parts...)
	return m
}

// RoleLatestReminder is DeepSeek's per-turn context message.
const RoleLatestReminder llm.Role = "latest_reminder"

// LatestReminder builds the message that tells the model the date, place,
// platform and language of a turn, as the DeepSeek web app does. Put it
// immediately before the user message it belongs to, and keep earlier turns'
// reminders in the history (dropping them lowers cache hits). It works in
// chat and in the Messages API, not in Responses.
//
// weekday is written in the language of the conversation ("Monday"); empty
// means the English name of date. location may be empty. platform is "App"
// or "Web". language is the language's own name ("English").
func LatestReminder(date time.Time, weekday, location, platform, language string) llm.Message {
	if weekday == "" {
		weekday = date.Weekday().String()
	}
	text := strings.Join([]string{date.Format("2006-01-02"), weekday, location, platform, language}, ",")
	return llm.Message{Role: RoleLatestReminder, Parts: []llm.Part{llm.Text(text)}}
}

// mergeTools turns ChatReq.Tools plus the requested web tools into one
// "tools" array, because the request-level "tools" extra replaces the
// modelled list.
func mergeTools(req *llm.ChatReq, web []string) error {
	var tools []any
	for _, t := range req.Tools {
		schema, err := llm.SchemaMap(t.Parameters)
		if err != nil {
			return llm.InvalidRequest("tool %q: %v", t.Name, err)
		}
		fn := map[string]any{"name": t.Name}
		if t.Description != "" {
			fn["description"] = t.Description
		}
		if schema != nil {
			fn["parameters"] = schema
		}
		if t.Strict {
			fn["strict"] = true
		}
		tools = append(tools, map[string]any{"type": "function", "function": fn})
	}
	for _, w := range web {
		tools = append(tools, map[string]any{"type": w})
	}
	req.Tools = nil
	req.Extra["tools"] = tools
	return nil
}
