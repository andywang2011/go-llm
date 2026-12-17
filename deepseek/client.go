package deepseek

import (
	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

// Provider is the DeepSeek provider. It implements llm.ChatProvider only.
type Provider struct {
	inner *openai.Provider
	cfg   Config
}

var _ llm.ChatProvider = (*Provider)(nil)

// Dialect is DeepSeek's OpenAI-compatible dialect.
func Dialect() openai.Dialect {
	d := openai.Compatible()
	d.EchoReasoning = true
	d.JSONObjectOnly = true // DeepSeek has JSON mode, not JSON Schema
	d.Reasoning = reasoning
	return d
}

func reasoning(r llm.Reasoning) map[string]any {
	if r.Effort == "none" {
		return map[string]any{"thinking": map[string]any{"type": "disabled"}}
	}
	m := map[string]any{"thinking": map[string]any{"type": "enabled"}}
	switch r.Effort {
	case "":
	case "minimal", "low":
		m["reasoning_effort"] = "low"
	case "medium", "high":
		m["reasoning_effort"] = "high"
	case "xhigh", "max":
		m["reasoning_effort"] = "max"
	default:
		m["reasoning_effort"] = r.Effort
	}
	return m
}

// New builds a provider from cfg.
func New(cfg Config) (*Provider, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	inner, err := openai.New(openai.Config{
		Name:       cfg.Name,
		BaseURL:    cfg.BaseURL,
		APIKey:     cfg.APIKey,
		Headers:    cfg.Headers,
		HeaderFunc: cfg.HeaderFunc,
		Timeout:    cfg.Timeout,
		HTTPClient: cfg.HTTPClient,
		Dialect:    Dialect(),
	})
	if err != nil {
		return nil, err
	}
	return &Provider{inner: inner, cfg: cfg}, nil
}

// Name implements llm.Provider.
func (p *Provider) Name() string { return p.cfg.Name }

// String redacts credentials.
func (p *Provider) String() string { return p.cfg.String() }

// Compat returns the underlying OpenAI-compatible provider, for its SDK()
// and RequestOptions escape hatches (for example the FIM completions or
// balance endpoints).
func (p *Provider) Compat() *openai.Provider { return p.inner }
