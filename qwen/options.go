package qwen

import (
	"maps"

	llm "github.com/andywang2011/go-llm"
)

// Web search strategies for [ChatOptions.SearchStrategy].
const (
	// SearchTurbo is the default: one fast search.
	SearchTurbo = "turbo"
	// SearchMax searches more thoroughly than SearchTurbo.
	SearchMax = "max"
	// SearchAgent lets the model search several times.
	SearchAgent = "agent"
	// SearchAgentMax searches more deeply than SearchAgent.
	SearchAgentMax = "agent_max"
)

// ChatOptions are Qwen-only chat parameters. Apply writes them into
// req.Extra; shared fields stay on llm.ChatReq, and any other documented
// parameter can be put in Extra directly.
//
//	qwen.ChatOptions{EnableSearch: true, SearchStrategy: qwen.SearchAgent}.Apply(&req)
type ChatOptions struct {
	// EnableSearch lets the model search the web (enable_search). Models that
	// take images or video require streaming for it; in live tests search also
	// took effect reliably only with ChatStream.
	EnableSearch bool
	// SearchStrategy is SearchAgent or SearchAgentMax; empty keeps the default.
	SearchStrategy string
	// TopK limits sampling to the k most likely tokens.
	TopK int
	// RepetitionPenalty above 1 discourages repetition.
	RepetitionPenalty float64
	// HighResolutionImages lifts the pixel cap of vision models
	// (vl_high_resolution_images) at a higher token cost.
	HighResolutionImages bool
	// ForcedSearch searches on every request instead of leaving it to the model.
	ForcedSearch bool
	// SearchExtension turns on vertical-domain search enhancement.
	SearchExtension bool
	// IncludeToolUsage returns how many searches ran (usage.x_tools).
	IncludeToolUsage bool
	// SearchSources returns the search sources and Citations adds [1]-style
	// markers to the text. Both exist only on the native API: use them with
	// ChatNative, not Chat.
	SearchSources, Citations bool
	// CodeInterpreter lets the model run code (enable_code_interpreter).
	CodeInterpreter bool
	// ToolStream streams complex tool arguments as they are produced.
	ToolStream bool
	// ThinkingDisplay "summarized" returns a reasoning summary (qwen4-max).
	ThinkingDisplay string
	// PresencePenalty and FrequencyPenalty discourage repeated topics and
	// tokens; zero leaves the model default.
	PresencePenalty, FrequencyPenalty float64
	// PreserveThinking sends earlier reasoning back to the model (preserve_thinking).
	PreserveThinking bool
	// PromptCache turns on prompt caching for models that support it.
	PromptCache *PromptCache
	// Translation configures qwen-mt models.
	Translation *Translation
}

// Apply writes the options into req.Extra without modifying the caller's map.
//
// API reference: https://platform.qianwenai.com/docs/openapi-openai-chat.json
func (o ChatOptions) Apply(req *llm.ChatReq) {
	extra := maps.Clone(req.Extra)
	if extra == nil {
		extra = map[string]any{}
	}
	if o.EnableSearch {
		extra["enable_search"] = true
		so := map[string]any{}
		if o.SearchStrategy != "" {
			so["search_strategy"] = o.SearchStrategy
		}
		if o.ForcedSearch {
			so["forced_search"] = true
		}
		if o.SearchExtension {
			so["enable_search_extension"] = true
		}
		if o.SearchSources || o.Citations {
			so["enable_source"] = true
		}
		if o.Citations {
			so["enable_citation"] = true
		}
		if len(so) > 0 {
			extra["search_options"] = so
		}
	}
	if o.IncludeToolUsage {
		extra["include_tool_usage"] = true
	}
	if o.CodeInterpreter {
		extra["enable_code_interpreter"] = true
	}
	if o.ToolStream {
		extra["tool_stream"] = true
	}
	if o.ThinkingDisplay != "" {
		extra["thinking_display"] = o.ThinkingDisplay
	}
	if o.PresencePenalty != 0 {
		extra["presence_penalty"] = o.PresencePenalty
	}
	if o.FrequencyPenalty != 0 {
		extra["frequency_penalty"] = o.FrequencyPenalty
	}
	if o.TopK > 0 {
		extra["top_k"] = o.TopK
	}
	if o.RepetitionPenalty > 0 {
		extra["repetition_penalty"] = o.RepetitionPenalty
	}
	if o.HighResolutionImages {
		extra["vl_high_resolution_images"] = true
	}
	if o.PreserveThinking {
		extra["preserve_thinking"] = true
	}
	if c := o.PromptCache; c != nil {
		pc := map[string]any{"mode": c.Mode}
		if c.TTL != "" {
			pc["ttl"] = c.TTL
		}
		extra["prompt_cache_options"] = pc
	}
	if o.Translation != nil {
		extra["translation_options"] = o.Translation.wire()
	}
	req.Extra = extra
}

// Partial builds the last message of a partial-mode (prefix continuation)
// request: the model continues text from the given prefix. It is not
// available in thinking mode; the prefix counts as input tokens.
//
// API reference: https://platform.qianwenai.com/docs/developer-guides/text-generation/partial-mode
func Partial(prefix string) llm.Message {
	m := llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{llm.Text(prefix)}}
	m.Extra = map[string]any{"partial": true}
	return m
}

// Prompt cache modes for [PromptCache].
const (
	CacheImplicit = "implicit"
	CacheExplicit = "explicit"
)

// PromptCache is the prompt_cache_options value; TTL is "5m" or "1h". Only
// some models take it (the documentation names qwen4-max and qwen4-35b-a3b).
type PromptCache struct {
	Mode string
	TTL  string
}

// Translation configures the qwen-mt models (translation_options).
type Translation struct {
	// SourceLang is a language name or "auto"; TargetLang is required.
	SourceLang, TargetLang string
	// Terms is a glossary; TM is a translation memory of known pairs.
	Terms, TM []TermPair
	// Domain describes the text's field, in English.
	Domain string
}

// TermPair is one source and target phrase.
type TermPair struct{ Source, Target string }

func (t Translation) wire() map[string]any {
	m := map[string]any{"source_lang": t.SourceLang, "target_lang": t.TargetLang}
	if t.SourceLang == "" {
		m["source_lang"] = "auto"
	}
	pairs := func(in []TermPair) []any {
		out := make([]any, len(in))
		for i, p := range in {
			out[i] = map[string]any{"source": p.Source, "target": p.Target}
		}
		return out
	}
	if len(t.Terms) > 0 {
		m["terms"] = pairs(t.Terms)
	}
	if len(t.TM) > 0 {
		m["tm_list"] = pairs(t.TM)
	}
	if t.Domain != "" {
		m["domains"] = t.Domain
	}
	return m
}
