package claude

import (
	"time"

	llm "github.com/andywang2011/go-llm"
)

// contentKey carries the raw content blocks of a reply that used server tools
// (web search, web fetch, code execution) on llm.Message.Extra. Append the
// reply to the history unchanged: those blocks, with their encrypted content
// and citations, must be sent back as received.
const contentKey = "claude.content"

// cacheKey is the llm.Message.Extra key that marks a cache breakpoint.
const cacheKey = "cache_control"

// Cache lifetimes accepted by Claude prompt caching.
const (
	CacheFiveMinutes = 5 * time.Minute
	CacheOneHour     = time.Hour
)

// CacheControl is the "cache_control" value for a block: an ephemeral
// breakpoint that lasts ttl (CacheFiveMinutes by default, or CacheOneHour).
// Everything up to and including the block is cached.
func CacheControl(ttl time.Duration) map[string]any {
	c := map[string]any{"type": "ephemeral"}
	switch ttl {
	case 0, CacheFiveMinutes:
	case CacheOneHour:
		c["ttl"] = "1h"
	default:
		c["ttl"] = ttl.String()
	}
	return c
}

// Cached marks m as a prompt cache breakpoint: the request is cached up to the
// last content block of m. A system message is marked on its text block, a tool
// result on its result block. Reads show in llm.Usage.CachedInputTokens.
//
//	req.Messages = []llm.Message{
//		claude.Cached(llm.System(longInstructions), claude.CacheOneHour),
//		llm.User("question"),
//	}
func Cached(m llm.Message, ttl time.Duration) llm.Message {
	extra := make(map[string]any, len(m.Extra)+1)
	for k, v := range m.Extra {
		extra[k] = v
	}
	extra[cacheKey] = CacheControl(ttl)
	m.Extra = extra
	return m
}

// applyCache sets cache_control on one block when the message asks for it.
func applyCache(block map[string]any, extra map[string]any) {
	if cc, ok := extra[cacheKey]; ok {
		block["cache_control"] = cc
	}
}

// applyCacheLast sets cache_control on the last content block.
func applyCacheLast(blocks []any, extra map[string]any) {
	if len(blocks) == 0 {
		return
	}
	if b, ok := blocks[len(blocks)-1].(map[string]any); ok {
		applyCache(b, extra)
	}
}
