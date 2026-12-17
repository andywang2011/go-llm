package doubao

import (
	"net/http"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openaicompat"
)

// Provider is the Doubao (Volcengine Ark) provider. Chat runs on the
// OpenAI-compatible endpoint; embeddings, images and files use Ark's own
// endpoints. It implements llm.ChatProvider, llm.EmbedProvider,
// llm.ImageProvider and llm.FileProvider. Ark's batch inference (object
// storage and signed control-plane calls) and its voice APIs are different
// protocols and are not covered.
type Provider struct {
	inner *openaicompat.Provider
	hc    *http.Client
	cfg   Config
}

var (
	_ llm.ChatProvider  = (*Provider)(nil)
	_ llm.EmbedProvider = (*Provider)(nil)
	_ llm.ImageProvider = (*Provider)(nil)
	_ llm.FileProvider  = (*Provider)(nil)
)

// Dialect is Ark's OpenAI-compatible dialect: reasoning text in
// reasoning_content (echoed back on later turns), max_completion_tokens
// (it caps the thinking too), and llm.Reasoning mapped to the thinking switch
// plus reasoning_effort.
func Dialect(jsonObjectOnly bool) openaicompat.Dialect {
	d := openaicompat.Compatible()
	d.MaxTokensField = "max_completion_tokens"
	d.EchoReasoning = true
	d.JSONObjectOnly = jsonObjectOnly
	d.Reasoning = reasoning
	return d
}

// reasoning maps llm.Reasoning: Effort "none" switches thinking off, any other
// effort switches it on and sets reasoning_effort (minimal, low, medium, high,
// xhigh, max, ultra; models accept the tiers they support). BudgetTokens has
// no Ark equivalent and is ignored.
func reasoning(r llm.Reasoning) map[string]any {
	switch r.Effort {
	case llm.EffortNone:
		return map[string]any{"thinking": map[string]any{"type": "disabled"}}
	case "":
		return map[string]any{"thinking": map[string]any{"type": "enabled"}}
	}
	return map[string]any{"thinking": map[string]any{"type": "enabled"}, "reasoning_effort": string(r.Effort)}
}

// New builds a provider from cfg.
func New(cfg Config) (*Provider, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	hc := cfg.HTTPClient
	if hc == nil {
		hc = &http.Client{}
	}
	inner, err := openaicompat.New(openaicompat.Config{
		Name:           cfg.Name,
		BaseURL:        cfg.BaseURL,
		APIKey:         cfg.APIKey,
		Headers:        cfg.Headers,
		HeaderFunc:     cfg.HeaderFunc,
		Timeout:        cfg.Timeout,
		HTTPClient:     hc,
		Dialect:        Dialect(cfg.JSONObjectOnly),
		MaxEmbedInputs: cfg.MaxEmbedInputs,
	})
	if err != nil {
		return nil, err
	}
	return &Provider{inner: inner, hc: hc, cfg: cfg}, nil
}

// Name implements llm.Provider.
func (p *Provider) Name() string { return p.cfg.Name }

// String redacts credentials.
func (p *Provider) String() string { return p.cfg.String() }

// Compat returns the underlying OpenAI-compatible provider, for its SDK()
// and RequestOptions escape hatches.
func (p *Provider) Compat() *openaicompat.Provider { return p.inner }
