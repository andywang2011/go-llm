package claude

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
)

// Provider is the Claude (Anthropic) provider. It implements llm.ChatProvider,
// llm.CountTokensProvider, llm.BatchProvider and llm.FileProvider. The
// Anthropic API has no embedding, image or audio endpoints.
type Provider struct {
	cfg      Config
	messages sdk.MessageService
	batches  sdk.MessageBatchService
	files    sdk.FileService
	models   sdk.ModelService
}

var (
	_ llm.ChatProvider        = (*Provider)(nil)
	_ llm.CountTokensProvider = (*Provider)(nil)
	_ llm.BatchProvider       = (*Provider)(nil)
	_ llm.FileProvider        = (*Provider)(nil)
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
	// The services are built directly instead of through sdk.NewClient,
	// which would read ANTHROPIC_* environment variables.
	opts := []option.RequestOption{
		option.WithBaseURL(cfg.BaseURL + "/"),
		option.WithHTTPClient(hc),
		option.WithMaxRetries(0),
	}
	if cfg.APIKey != "" {
		opts = append(opts, option.WithAPIKey(cfg.APIKey))
	}
	if cfg.AuthToken != "" {
		opts = append(opts, option.WithAuthToken(cfg.AuthToken))
	}
	return &Provider{
		cfg:      cfg,
		messages: sdk.NewMessageService(opts...),
		batches:  sdk.NewMessageBatchService(opts...),
		files:    sdk.NewFileService(opts...),
		models:   sdk.NewModelService(opts...),
	}, nil
}

// Name implements llm.Provider.
func (p *Provider) Name() string { return p.cfg.Name }

// String redacts credentials.
func (p *Provider) String() string { return p.cfg.String() }

// SDKServices are the configured anthropic-sdk-go services, for API areas
// this package does not wrap.
type SDKServices struct {
	Messages sdk.MessageService
	Batches  sdk.MessageBatchService
	Files    sdk.FileService
	Models   sdk.ModelService
}

// SDK returns the underlying anthropic-sdk-go services, already configured
// with the base URL, credentials and HTTP client. Per-model headers
// ([Config.HeaderFunc]) are not applied automatically: pass
// [Provider.RequestOptions]. The returned value is a copy.
func (p *Provider) SDK() *SDKServices {
	return &SDKServices{Messages: p.messages, Batches: p.batches, Files: p.files, Models: p.models}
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
		RequestID:  apiErr.RequestID,
		Err:        err,
	}
	var body struct {
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal([]byte(apiErr.RawJSON()), &body) == nil {
		e.Type, e.Message = body.Error.Type, body.Error.Message
		e.Code = body.Error.Type
	}
	if e.Message == "" {
		e.Message = truncate(strings.TrimSpace(apiErr.RawJSON()), 300)
	}
	if r := apiErr.Response; r != nil {
		if e.RequestID == "" {
			e.RequestID = r.Header.Get("Request-Id")
		}
		e.RetryAfter = llm.RetryAfterHeader(r.Header)
	}
	return e
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
