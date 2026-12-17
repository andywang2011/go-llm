package deepseek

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
	DefaultName    = "deepseek"
	DefaultBaseURL = "https://api.deepseek.com"
	// DefaultTimeout bounds one non-streaming request. Thinking answers can
	// take minutes, so it is longer than other providers'.
	DefaultTimeout = 300 * time.Second
)

// Config configures a [Provider].
type Config struct {
	// Name is the provider name used in routes; default "deepseek".
	Name string
	// APIKey is the DeepSeek API key. Required.
	APIKey string
	// BaseURL is the API root; default DefaultBaseURL.
	BaseURL string
	// BetaBaseURL is the root of DeepSeek's beta features: chat prefix
	// completion, strict tool calls and FIM completion. Default BaseURL +
	// "/beta".
	BetaBaseURL string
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
	return Config{Name: DefaultName, BaseURL: DefaultBaseURL, Timeout: DefaultTimeout}
}

// Validate reports missing or malformed fields.
func (c Config) Validate() error {
	if strings.TrimSpace(c.APIKey) == "" {
		return errors.New("deepseek: APIKey is required")
	}
	if c.BaseURL != "" && !strings.HasPrefix(c.BaseURL, "http://") && !strings.HasPrefix(c.BaseURL, "https://") {
		return fmt.Errorf("deepseek: BaseURL %q must start with http:// or https://", c.BaseURL)
	}
	if c.BetaBaseURL != "" && !strings.HasPrefix(c.BetaBaseURL, "http://") && !strings.HasPrefix(c.BetaBaseURL, "https://") {
		return fmt.Errorf("deepseek: BetaBaseURL %q must start with http:// or https://", c.BetaBaseURL)
	}
	if c.Timeout < 0 {
		return errors.New("deepseek: Timeout must not be negative")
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
	if c.BetaBaseURL == "" {
		c.BetaBaseURL = strings.TrimRight(c.BaseURL, "/") + "/beta"
	}
	if c.Timeout == 0 {
		c.Timeout = DefaultTimeout
	}
	return c
}

// String redacts the API key.
func (c Config) String() string {
	return fmt.Sprintf("deepseek.Config{Name:%q BaseURL:%q APIKey:REDACTED Timeout:%s}", c.Name, c.BaseURL, c.Timeout)
}

// GoString redacts the API key for %#v.
func (c Config) GoString() string { return c.String() }

// LogValue implements slog.LogValuer with the API key redacted.
func (c Config) LogValue() slog.Value { return slog.StringValue(c.String()) }
