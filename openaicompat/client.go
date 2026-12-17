package openaicompat

import (
	"errors"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
)

// Provider is the OpenAI (or OpenAI-compatible) provider. It implements
// llm.ChatProvider, llm.EmbedProvider, llm.ImageProvider, llm.BatchProvider,
// llm.FileProvider, llm.SpeechProvider and llm.TranscribeProvider.
type Provider struct {
	cfg        Config
	hc         *http.Client
	audio      sdk.AudioService
	chat       sdk.ChatCompletionService
	embeddings sdk.EmbeddingService
	images     sdk.ImageService
	files      sdk.FileService
	batches    sdk.BatchService
}

var (
	_ llm.ChatProvider       = (*Provider)(nil)
	_ llm.EmbedProvider      = (*Provider)(nil)
	_ llm.ImageProvider      = (*Provider)(nil)
	_ llm.BatchProvider      = (*Provider)(nil)
	_ llm.FileProvider       = (*Provider)(nil)
	_ llm.SpeechProvider     = (*Provider)(nil)
	_ llm.TranscribeProvider = (*Provider)(nil)
)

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
	opts := []option.RequestOption{
		option.WithBaseURL(cfg.BaseURL + "/"),
		option.WithAPIKey(cfg.APIKey),
		option.WithHTTPClient(hc),
		option.WithMaxRetries(0),
	}
	if cfg.Organization != "" {
		opts = append(opts, option.WithOrganization(cfg.Organization))
	}
	if cfg.Project != "" {
		opts = append(opts, option.WithProject(cfg.Project))
	}
	// The services are built directly instead of through sdk.NewClient,
	// which would read OPENAI_* environment variables.
	return &Provider{
		cfg:        cfg,
		hc:         hc,
		audio:      sdk.NewAudioService(opts...),
		chat:       sdk.NewChatService(opts...).Completions,
		embeddings: sdk.NewEmbeddingService(opts...),
		images:     sdk.NewImageService(opts...),
		files:      sdk.NewFileService(opts...),
		batches:    sdk.NewBatchService(opts...),
	}, nil
}

// Name implements llm.Provider.
func (p *Provider) Name() string { return p.cfg.Name }

// String redacts credentials.
func (p *Provider) String() string { return p.cfg.String() }

// SDKServices are the configured openai-go services, for API areas this
// package does not wrap.
type SDKServices struct {
	Chat       sdk.ChatCompletionService
	Embeddings sdk.EmbeddingService
	Images     sdk.ImageService
	Files      sdk.FileService
	Batches    sdk.BatchService
	Audio      sdk.AudioService
}

// SDK returns the underlying openai-go services, already configured with the
// base URL, key and HTTP client. Per-model headers ([Config.HeaderFunc]) are
// not applied automatically: pass [Provider.RequestOptions].
// The returned value is a copy: changing it does not affect the provider.
func (p *Provider) SDK() *SDKServices {
	return &SDKServices{Chat: p.chat, Embeddings: p.embeddings, Images: p.images, Files: p.files, Batches: p.batches, Audio: p.audio}
}

// RequestOptions returns the per-call options the provider itself uses for
// model: configured headers, HeaderFunc headers and the extra headers.
func (p *Provider) RequestOptions(model string, extra http.Header) []option.RequestOption {
	h := llm.MergeHeaders(p.cfg.Headers, p.cfg.HeaderFunc, model, extra)
	opts := make([]option.RequestOption, 0, len(h))
	for k, vs := range h {
		for i, v := range vs {
			if i == 0 {
				opts = append(opts, option.WithHeader(k, v))
			} else {
				opts = append(opts, option.WithHeaderAdd(k, v))
			}
		}
	}
	return opts
}

// timed adds the non-streaming request timeout.
func (p *Provider) timed(opts []option.RequestOption) []option.RequestOption {
	return append(opts, option.WithRequestTimeout(p.cfg.Timeout))
}

// wrapErr converts SDK errors into *llm.Error.
func (p *Provider) wrapErr(model string, err error) error {
	if err == nil {
		return nil
	}
	var apiErr *sdk.Error
	if !errors.As(err, &apiErr) {
		return err
	}
	e := &llm.Error{
		Provider:   p.cfg.Name,
		Model:      model,
		StatusCode: apiErr.StatusCode,
		Code:       apiErr.Code,
		Type:       apiErr.Type,
		Message:    apiErr.Message,
		Err:        err,
	}
	if e.Message == "" {
		e.Message = truncate(strings.TrimSpace(apiErr.RawJSON()), 300)
	}
	if r := apiErr.Response; r != nil {
		e.RequestID = firstHeader(r.Header, "X-Request-Id", "X-Dashscope-Request-Id", "Request-Id")
		e.RetryAfter = llm.RetryAfterHeader(r.Header)
	}
	return e
}

func firstHeader(h http.Header, names ...string) string {
	for _, n := range names {
		if v := h.Get(n); v != "" {
			return v
		}
	}
	return ""
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
