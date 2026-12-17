package openai

import (
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openaicompat"
)

// Defaults.
const (
	DefaultName = "openai"
	// DefaultBaseURL is the OpenAI API root.
	DefaultBaseURL = "https://api.openai.com/v1"
	// DefaultTimeout bounds one non-streaming request. Streams, batch result
	// downloads and file content are bounded by the caller's context only.
	DefaultTimeout = 120 * time.Second
	// DefaultMaxEmbedInputs is OpenAI's limit of inputs per embeddings request.
	DefaultMaxEmbedInputs = 2048
)

// Config configures a [Provider].
type Config struct {
	// Name is the provider name used in routes; default "openai".
	Name string
	// BaseURL is the API root including the version path; default
	// https://api.openai.com/v1. Set it to reach OpenAI through a gateway or
	// a proxy; for another vendor's OpenAI-compatible endpoint use the
	// openaicompat module instead.
	BaseURL string
	// APIKey is sent as a Bearer token. Required.
	APIKey string
	// Organization and Project set the OpenAI-Organization / OpenAI-Project headers.
	Organization string
	Project      string
	// Headers are sent with every request.
	Headers http.Header
	// HeaderFunc adds per-model headers to every request (gateways); see
	// [llm.HigressHeaders].
	HeaderFunc llm.HeaderFunc
	// Timeout bounds one non-streaming request; zero means DefaultTimeout.
	Timeout time.Duration
	// HTTPClient replaces the default client (proxies, TLS, httptest).
	HTTPClient *http.Client
	// MaxEmbedInputs is the most inputs sent in one embeddings request;
	// Embed splits larger requests and joins the results. Zero means
	// DefaultMaxEmbedInputs.
	MaxEmbedInputs int
}

// ConfigDefault returns a Config with the defaults filled in; set APIKey.
func ConfigDefault() Config {
	return Config{Name: DefaultName, BaseURL: DefaultBaseURL, Timeout: DefaultTimeout, MaxEmbedInputs: DefaultMaxEmbedInputs}
}

// Validate reports missing or malformed fields.
func (c Config) Validate() error {
	if strings.TrimSpace(c.APIKey) == "" {
		return errors.New("openai: APIKey is required")
	}
	if c.BaseURL != "" && !strings.HasPrefix(c.BaseURL, "http://") && !strings.HasPrefix(c.BaseURL, "https://") {
		return fmt.Errorf("openai: BaseURL %q must start with http:// or https://", c.BaseURL)
	}
	if c.MaxEmbedInputs < 0 || c.Timeout < 0 {
		return errors.New("openai: MaxEmbedInputs and Timeout must not be negative")
	}
	return nil
}

func (c Config) compat() openaicompat.Config {
	if c.Name == "" {
		c.Name = DefaultName
	}
	if c.BaseURL == "" {
		c.BaseURL = DefaultBaseURL
	}
	if c.Timeout == 0 {
		c.Timeout = DefaultTimeout
	}
	if c.MaxEmbedInputs == 0 {
		c.MaxEmbedInputs = DefaultMaxEmbedInputs
	}
	return openaicompat.Config{
		Name: c.Name, BaseURL: c.BaseURL, APIKey: c.APIKey,
		Organization: c.Organization, Project: c.Project,
		Headers: c.Headers, HeaderFunc: c.HeaderFunc, Timeout: c.Timeout, HTTPClient: c.HTTPClient,
		Dialect: openaicompat.OpenAI(), MaxEmbedInputs: c.MaxEmbedInputs,
	}
}

// String redacts the API key.
func (c Config) String() string {
	return fmt.Sprintf("openai.Config{Name:%q BaseURL:%q APIKey:REDACTED Timeout:%s}", c.Name, c.BaseURL, c.Timeout)
}

// GoString redacts the API key for %#v.
func (c Config) GoString() string { return c.String() }

// LogValue implements slog.LogValuer with the API key redacted.
func (c Config) LogValue() slog.Value { return slog.StringValue(c.String()) }
