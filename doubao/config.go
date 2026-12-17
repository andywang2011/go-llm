package doubao

import (
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// Defaults.
const (
	DefaultName = "doubao"
	// DefaultBaseURL is the Volcengine Ark data plane (Beijing region).
	DefaultBaseURL = "https://ark.cn-beijing.volces.com/api/v3"
	DefaultTimeout = 300 * time.Second
	// DefaultEmbedConcurrency is how many embedding calls run at once.
	DefaultEmbedConcurrency = 4
	// DefaultMaxEmbedInputs is the default text embeddings batch size.
	DefaultMaxEmbedInputs = 256
)

// Config configures a [Provider].
type Config struct {
	// Name is the provider name used in routes; default "doubao".
	Name string
	// APIKey is the Ark API key, sent as a bearer token. Required.
	APIKey string
	// BaseURL is the API root including /api/v3; default DefaultBaseURL.
	BaseURL string
	// JSONObjectOnly sends JSON Schema requests as JSON mode with the schema
	// in a system message, for models without json_schema support.
	JSONObjectOnly bool
	// MaxEmbedInputs is the most inputs sent in one text embeddings request;
	// larger requests are split. Ark's limit is not documented on the pages
	// this library follows, so the default is conservative (DefaultMaxEmbedInputs).
	MaxEmbedInputs int
	// EmbedConcurrency bounds parallel embedding calls (the multimodal
	// endpoint returns one vector per call); default 4.
	EmbedConcurrency int
	// Headers are sent with every request.
	Headers http.Header
	// HeaderFunc adds per-model headers to every request (gateways).
	HeaderFunc llm.HeaderFunc
	// Timeout bounds one non-streaming request; zero means DefaultTimeout.
	Timeout time.Duration
	// HTTPClient replaces the default client.
	HTTPClient *http.Client
}

// ConfigDefault returns a Config with the defaults filled in; set APIKey.
func ConfigDefault() Config {
	return Config{Name: DefaultName, BaseURL: DefaultBaseURL, Timeout: DefaultTimeout, EmbedConcurrency: DefaultEmbedConcurrency, MaxEmbedInputs: DefaultMaxEmbedInputs}
}

// Validate reports missing or malformed fields.
func (c Config) Validate() error {
	if strings.TrimSpace(c.APIKey) == "" {
		return errors.New("doubao: APIKey is required")
	}
	if c.BaseURL != "" && !strings.HasPrefix(c.BaseURL, "http://") && !strings.HasPrefix(c.BaseURL, "https://") {
		return fmt.Errorf("doubao: BaseURL %q must start with http:// or https://", c.BaseURL)
	}
	if c.Timeout < 0 || c.EmbedConcurrency < 0 || c.MaxEmbedInputs < 0 {
		return errors.New("doubao: Timeout, EmbedConcurrency and MaxEmbedInputs must not be negative")
	}
	return nil
}

func (c Config) withDefaults() Config {
	if c.Name == "" {
		c.Name = DefaultName
	}
	if c.BaseURL == "" {
		c.BaseURL = DefaultBaseURL
	}
	c.BaseURL = strings.TrimRight(c.BaseURL, "/")
	if c.Timeout == 0 {
		c.Timeout = DefaultTimeout
	}
	if c.EmbedConcurrency == 0 {
		c.EmbedConcurrency = DefaultEmbedConcurrency
	}
	if c.MaxEmbedInputs == 0 {
		c.MaxEmbedInputs = DefaultMaxEmbedInputs
	}
	return c
}

// String redacts the API key.
func (c Config) String() string {
	return fmt.Sprintf("doubao.Config{Name:%q BaseURL:%q APIKey:REDACTED Timeout:%s}", c.Name, c.BaseURL, c.Timeout)
}

// GoString redacts the API key for %#v.
func (c Config) GoString() string { return c.String() }

// LogValue implements slog.LogValuer with the API key redacted.
func (c Config) LogValue() slog.Value { return slog.StringValue(c.String()) }
