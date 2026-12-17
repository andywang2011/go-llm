package gemini

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

// Provider is the Gemini provider. It implements llm.ChatProvider,
// llm.EmbedProvider, llm.ImageProvider, llm.BatchProvider and llm.FileProvider.
type Provider struct {
	cfg    Config
	client *genai.Client
	hc     *http.Client // for the endpoints the SDK does not cover (Imagen)
}

var (
	_ llm.ChatProvider  = (*Provider)(nil)
	_ llm.EmbedProvider = (*Provider)(nil)
	_ llm.ImageProvider = (*Provider)(nil)
	_ llm.BatchProvider = (*Provider)(nil)
	_ llm.FileProvider  = (*Provider)(nil)
)

// New builds a provider from cfg. It performs no network I/O.
func New(cfg Config) (*Provider, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	hc := cfg.HTTPClient
	if hc == nil {
		hc = &http.Client{}
	}
	// Every field is explicit so the SDK never falls back to environment
	// variables (API key, base URL, Vertex backend, API version).
	c, err := genai.NewClient(context.Background(), &genai.ClientConfig{
		APIKey:     cfg.APIKey,
		Backend:    genai.BackendGeminiAPI,
		HTTPClient: hc,
		HTTPOptions: genai.HTTPOptions{
			BaseURL:    cfg.BaseURL,
			APIVersion: cfg.APIVersion,
			Headers:    cfg.Headers.Clone(),
		},
	})
	if err != nil {
		return nil, fmt.Errorf("gemini: %w", err)
	}
	return &Provider{cfg: cfg, client: c, hc: hc}, nil
}

// Name implements llm.Provider.
func (p *Provider) Name() string { return p.cfg.Name }

// String redacts credentials.
func (p *Provider) String() string { return p.cfg.String() }

// SDK returns the configured genai client, for API areas this package does
// not wrap. Per-model headers are not applied automatically: pass
// [Provider.HTTPOptions] in the call's config.
func (p *Provider) SDK() *genai.Client { return p.client }

// HTTPOptions returns the per-call options the provider itself uses for
// model: HeaderFunc headers plus extra, and the request timeout.
func (p *Provider) HTTPOptions(model string, extra http.Header) *genai.HTTPOptions {
	return p.httpOptions(model, extra, true, nil)
}

func (p *Provider) httpOptions(model string, extra http.Header, timed bool, body map[string]any) *genai.HTTPOptions {
	o := &genai.HTTPOptions{Headers: llm.MergeHeaders(nil, p.cfg.HeaderFunc, model, extra)}
	if timed {
		t := p.cfg.Timeout
		o.Timeout = &t
	}
	if len(body) > 0 {
		o.ExtraBody = body
	}
	return o
}

// wrapErr converts SDK errors into *llm.Error.
func (p *Provider) wrapErr(model string, err error) error {
	if err == nil {
		return nil
	}
	var apiErr genai.APIError
	if errors.As(err, &apiErr) {
		return &llm.Error{
			Provider:   p.cfg.Name,
			Model:      model,
			StatusCode: apiErr.Code,
			Code:       apiErr.Status,
			Message:    truncate(apiErr.Message, 500),
			Err:        err,
		}
	}
	var ptr *genai.APIError
	if errors.As(err, &ptr) && ptr != nil {
		return p.wrapErr(model, *ptr)
	}
	return err
}

func truncate(s string, n int) string {
	s = strings.TrimSpace(s)
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
