package claude

import (
	"maps"
	"time"

	llm "github.com/andywang2011/go-llm"
)

const (
	// serverToolsKey and citationsKey carry [ChatOptions] from Apply to the
	// request builder, which removes them before the request is sent.
	serverToolsKey = "go-llm.claude.server_tools"
	citationsKey   = "go-llm.claude.citations"
)

// Service tiers for [ChatOptions.ServiceTier].
const (
	// ServiceTierAuto uses priority capacity when the account has it.
	ServiceTierAuto = "auto"
	// ServiceTierStandardOnly never uses priority capacity.
	ServiceTierStandardOnly = "standard_only"
)

// ServerTool is a tool Anthropic runs for you: web search, web fetch, code
// execution. The reply then contains the tool's steps and results; append
// resp.Message to the history unchanged so they go back with the next turn.
// A reply with FinishReason FinishOther and RawFinishReason "pause_turn" means
// the turn paused: send the history, with that reply last, to continue it.
type ServerTool struct {
	// Type is the versioned tool type, for example "web_search_20250305".
	Type string
	// Name is the tool name the model sees, for example "web_search".
	Name string
	// Params are further tool fields (max_uses, allowed_domains, user_location).
	Params map[string]any
}

func (t ServerTool) wire() map[string]any {
	m := map[string]any{"type": t.Type, "name": t.Name}
	maps.Copy(m, t.Params)
	return m
}

// NewServerTool builds a server tool of any type, for versions and tools this
// package has no constructor for.
func NewServerTool(typ, name string, params map[string]any) ServerTool {
	return ServerTool{Type: typ, Name: name, Params: params}
}

// WebSearch lets Claude search the web. maxUses limits searches per request
// (0 leaves the default); domains, when not empty, restricts the sources.
//
// API reference: https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference
func WebSearch(maxUses int, allowedDomains ...string) ServerTool {
	params := map[string]any{}
	if maxUses > 0 {
		params["max_uses"] = maxUses
	}
	if len(allowedDomains) > 0 {
		params["allowed_domains"] = allowedDomains
	}
	return ServerTool{Type: "web_search_20250305", Name: "web_search", Params: params}
}

// WebFetch lets Claude fetch the pages and PDFs at URLs that appear in the
// conversation. maxUses limits fetches per request (0 leaves the default).
func WebFetch(maxUses int) ServerTool {
	params := map[string]any{}
	if maxUses > 0 {
		params["max_uses"] = maxUses
	}
	return ServerTool{Type: "web_fetch_20250910", Name: "web_fetch", Params: params}
}

// CodeExecution lets Claude run code in a sandbox, for calculations, data
// analysis and file generation.
func CodeExecution() ServerTool {
	return ServerTool{Type: "code_execution_20250825", Name: "code_execution"}
}

// ChatOptions are Claude-only parameters that llm.ChatReq does not model. The
// shared ones (Tools, ToolChoice, Reasoning, ResponseFormat, ...) stay on
// llm.ChatReq. Anything else documented for the Messages API, such as
// "container", "context_management" or "mcp_servers", goes in ChatReq.Extra.
//
//	opts := claude.ChatOptions{ServerTools: []claude.ServerTool{claude.WebSearch(3)}}
//	opts.Apply(&req)
type ChatOptions struct {
	// ServerTools are added to ChatReq.Tools.
	ServerTools []ServerTool
	// Citations turns on citations for every document in the request: the
	// reply's text then carries references to the passages it used.
	Citations bool
	// CacheTTL, when not zero, caches the whole request prefix automatically
	// (a top-level cache_control): CacheFiveMinutes or CacheOneHour. For finer
	// control mark messages with [Cached].
	CacheTTL time.Duration
	// ServiceTier is ServiceTierAuto or ServiceTierStandardOnly.
	ServiceTier string
	// InferenceGeo pins where inference runs, for example "us".
	InferenceGeo string
	// Speed is "standard" or "fast" (faster output on supported models at a
	// higher price).
	Speed string
}

// Apply writes the options into req.Extra. Call it after setting the other
// fields; it never modifies the caller's map.
func (o ChatOptions) Apply(req *llm.ChatReq) {
	extra := maps.Clone(req.Extra)
	if extra == nil {
		extra = map[string]any{}
	}
	if len(o.ServerTools) > 0 {
		extra[serverToolsKey] = o.ServerTools
	}
	if o.Citations {
		extra[citationsKey] = true
	}
	if o.CacheTTL != 0 {
		extra["cache_control"] = CacheControl(o.CacheTTL)
	}
	if o.ServiceTier != "" {
		extra["service_tier"] = o.ServiceTier
	}
	if o.InferenceGeo != "" {
		extra["inference_geo"] = o.InferenceGeo
	}
	if o.Speed != "" {
		extra["speed"] = o.Speed
	}
	req.Extra = extra
}

// enableCitations turns on citations for every document block of user messages.
func enableCitations(msgs []any) {
	for _, m := range msgs {
		mm, _ := m.(map[string]any)
		blocks, _ := mm["content"].([]any)
		for _, b := range blocks {
			if bm, ok := b.(map[string]any); ok && bm["type"] == "document" {
				bm["citations"] = map[string]any{"enabled": true}
			}
		}
	}
}
