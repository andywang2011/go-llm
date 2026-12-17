package qwen

import (
	"maps"

	llm "github.com/andywang2011/go-llm"
)

// Web search strategies for [ChatOptions.SearchStrategy].
const (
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
	// take images or video require streaming for it.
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
}

// Apply writes the options into req.Extra without modifying the caller's map.
//
// API reference: https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions
func (o ChatOptions) Apply(req *llm.ChatReq) {
	extra := maps.Clone(req.Extra)
	if extra == nil {
		extra = map[string]any{}
	}
	if o.EnableSearch {
		extra["enable_search"] = true
		if o.SearchStrategy != "" {
			extra["search_options"] = map[string]any{"search_strategy": o.SearchStrategy}
		}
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
	req.Extra = extra
}
