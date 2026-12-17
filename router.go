package llm

import (
	"fmt"
	"strings"
)

// router resolves a model name to a provider. It is immutable after New.
type router struct {
	providers map[string]Provider
	order     []Provider
	exact     map[string]string
	wildcards []Route // sorted: longest literal text first, then config order
	def       string
	aliases   map[string]string
}

func newRouter(cfg Config) *router {
	r := &router{
		providers: make(map[string]Provider, len(cfg.Providers)),
		order:     cfg.Providers,
		exact:     map[string]string{},
		def:       cfg.Default,
		aliases:   cfg.Aliases,
	}
	for _, p := range cfg.Providers {
		r.providers[p.Name()] = p
	}
	if r.def == "" {
		r.def = cfg.Providers[0].Name()
	}
	for _, rt := range cfg.Routes {
		if strings.Contains(rt.Pattern, "*") {
			r.wildcards = append(r.wildcards, rt)
			continue
		}
		if _, dup := r.exact[rt.Pattern]; !dup {
			r.exact[rt.Pattern] = rt.Provider
		}
	}
	// Stable insertion sort by literal length, longest first.
	for i := 1; i < len(r.wildcards); i++ {
		for j := i; j > 0 && literalLen(r.wildcards[j].Pattern) > literalLen(r.wildcards[j-1].Pattern); j-- {
			r.wildcards[j], r.wildcards[j-1] = r.wildcards[j-1], r.wildcards[j]
		}
	}
	return r
}

// alias follows the alias chain (Validate rejects cycles).
func (r *router) alias(model string) string {
	for i := 0; i < 16; i++ {
		to, ok := r.aliases[model]
		if !ok {
			break
		}
		model = to
	}
	return model
}

// resolve returns the provider for a request and the model name to send.
// explicit, when non-empty, bypasses routing.
func (r *router) resolve(model, explicit string) (Provider, string, error) {
	model = r.alias(model)
	if explicit != "" {
		p, ok := r.providers[explicit]
		if !ok {
			return nil, model, fmt.Errorf("%w: unknown provider %q", ErrNoProvider, explicit)
		}
		return p, model, nil
	}
	if name, ok := r.exact[model]; ok {
		return r.providers[name], model, nil
	}
	for _, rt := range r.wildcards {
		if matchWildcard(rt.Pattern, model) {
			return r.providers[rt.Provider], model, nil
		}
	}
	p, ok := r.providers[r.def]
	if !ok {
		return nil, model, fmt.Errorf("%w: %q", ErrNoProvider, model)
	}
	return p, model, nil
}

func literalLen(pattern string) int { return len(pattern) - strings.Count(pattern, "*") }

// matchWildcard matches s against pattern where '*' matches any run of
// characters, including '/' (model names such as "meta-llama/x" contain it).
func matchWildcard(pattern, s string) bool {
	parts := strings.Split(pattern, "*")
	if len(parts) == 1 {
		return pattern == s
	}
	if !strings.HasPrefix(s, parts[0]) {
		return false
	}
	s = s[len(parts[0]):]
	last := parts[len(parts)-1]
	for _, mid := range parts[1 : len(parts)-1] {
		i := strings.Index(s, mid)
		if i < 0 {
			return false
		}
		s = s[i+len(mid):]
	}
	return strings.HasSuffix(s, last)
}
