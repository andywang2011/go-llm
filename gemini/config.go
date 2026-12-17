package gemini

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
	DefaultName       = "gemini"
	DefaultBaseURL    = "https://generativelanguage.googleapis.com/"
	DefaultAPIVersion = "v1beta"
	// DefaultTimeout bounds one non-streaming request.
	DefaultTimeout = 120 * time.Second
	// DefaultMaxEmbedInputs is the Gemini API limit of texts per
	// batchEmbedContents request.
	DefaultMaxEmbedInputs = 100
)

// Config configures a [Provider].
type Config struct {
	// Name is the provider name used in routes; default "gemini".
	Name string
	// APIKey is the Gemini API key. Required.
	APIKey string
	// BaseURL is the API host; default https://generativelanguage.googleapis.com/.
	// For a gateway, its Gemini-native root.
	BaseURL string
	// APIVersion is the path version; default "v1beta".
	APIVersion string
	// Headers are sent with every request.
	Headers http.Header
	// HeaderFunc adds per-model headers to every request (gateways); see
	// llm.HigressHeaders, used as llm.HigressHeaders("gemini").
	HeaderFunc llm.HeaderFunc
	// Timeout bounds one non-streaming request; zero means DefaultTimeout.
	Timeout time.Duration
	// HTTPClient replaces the default client (proxies, TLS, httptest).
	HTTPClient *http.Client
	// MaxEmbedInputs is the most inputs sent in one embedding request; Embed
	// splits larger requests. Zero means DefaultMaxEmbedInputs.
	MaxEmbedInputs int
}

// ConfigDefault returns a Config with the defaults filled in; set APIKey.
func ConfigDefault() Config {
	return Config{Name: DefaultName, BaseURL: DefaultBaseURL, APIVersion: DefaultAPIVersion, Timeout: DefaultTimeout}
}

// Validate reports missing or malformed fields.
func (c Config) Validate() error {
	if strings.TrimSpace(c.APIKey) == "" {
		return errors.New("gemini: APIKey is required")
	}
	if c.BaseURL != "" && !strings.HasPrefix(c.BaseURL, "http://") && !strings.HasPrefix(c.BaseURL, "https://") {
		return fmt.Errorf("gemini: BaseURL %q must start with http:// or https://", c.BaseURL)
	}
	if c.MaxEmbedInputs < 0 {
		return errors.New("gemini: MaxEmbedInputs must not be negative")
	}
	if c.Timeout < 0 {
		return errors.New("gemini: Timeout must not be negative")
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
	if !strings.HasSuffix(c.BaseURL, "/") {
		c.BaseURL += "/"
	}
	if c.APIVersion == "" {
		c.APIVersion = DefaultAPIVersion
	}
	if c.MaxEmbedInputs == 0 {
		c.MaxEmbedInputs = DefaultMaxEmbedInputs
	}
	if c.Timeout == 0 {
		c.Timeout = DefaultTimeout
	}
	return c
}

// String redacts the API key.
func (c Config) String() string {
	return fmt.Sprintf("gemini.Config{Name:%q BaseURL:%q APIVersion:%q APIKey:REDACTED Timeout:%s}",
		c.Name, c.BaseURL, c.APIVersion, c.Timeout)
}

// GoString redacts the API key for %#v.
func (c Config) GoString() string { return c.String() }

// LogValue implements slog.LogValuer with the API key redacted.
func (c Config) LogValue() slog.Value { return slog.StringValue(c.String()) }
