package claude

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
	DefaultName    = "claude"
	DefaultBaseURL = "https://api.anthropic.com"
	// DefaultTimeout bounds one non-streaming request.
	DefaultTimeout = 300 * time.Second
	// DefaultMaxTokens is used when llm.ChatReq.MaxTokens is zero: the
	// Messages API requires max_tokens.
	DefaultMaxTokens = 4096
)

// Config configures a [Provider].
type Config struct {
	// Name is the provider name used in routes; default "claude".
	Name string
	// APIKey is the Anthropic API key, sent as x-api-key. Required unless
	// AuthToken is set.
	APIKey string
	// AuthToken is a bearer token, sent as "Authorization: Bearer" for
	// gateways that authenticate that way. Optional.
	AuthToken string
	// BaseURL is the API root without a version path; default DefaultBaseURL.
	BaseURL string
	// DefaultMaxTokens is the output cap when ChatReq.MaxTokens is zero;
	// default DefaultMaxTokens.
	DefaultMaxTokens int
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
	return Config{Name: DefaultName, BaseURL: DefaultBaseURL, Timeout: DefaultTimeout, DefaultMaxTokens: DefaultMaxTokens}
}

// Validate reports missing or malformed fields.
func (c Config) Validate() error {
	if strings.TrimSpace(c.APIKey) == "" && strings.TrimSpace(c.AuthToken) == "" {
		return errors.New("claude: APIKey or AuthToken is required")
	}
	if c.BaseURL != "" && !strings.HasPrefix(c.BaseURL, "http://") && !strings.HasPrefix(c.BaseURL, "https://") {
		return fmt.Errorf("claude: BaseURL %q must start with http:// or https://", c.BaseURL)
	}
	if c.Timeout < 0 {
		return errors.New("claude: Timeout must not be negative")
	}
	if c.DefaultMaxTokens < 0 {
		return errors.New("claude: DefaultMaxTokens must not be negative")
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
	if c.DefaultMaxTokens == 0 {
		c.DefaultMaxTokens = DefaultMaxTokens
	}
	return c
}

// String redacts credentials.
func (c Config) String() string {
	return fmt.Sprintf("claude.Config{Name:%q BaseURL:%q APIKey:REDACTED AuthToken:REDACTED Timeout:%s}", c.Name, c.BaseURL, c.Timeout)
}

// GoString redacts credentials for %#v.
func (c Config) GoString() string { return c.String() }

// LogValue implements slog.LogValuer with credentials redacted.
func (c Config) LogValue() slog.Value { return slog.StringValue(c.String()) }
