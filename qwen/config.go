package qwen

import (
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// Endpoints.
const (
	DefaultName = "qwen"
	// DefaultBaseURL is the OpenAI-compatible root of the Qwen AI platform.
	DefaultBaseURL = PlatformBaseURL
	// DefaultNativeBaseURL is the native API root of the Qwen AI platform.
	DefaultNativeBaseURL = PlatformNativeBaseURL
	// LegacyBaseURL and LegacyNativeBaseURL are the Alibaba Cloud Model Studio
	// (DashScope, Beijing) roots, for keys issued there.
	LegacyBaseURL       = "https://dashscope.aliyuncs.com/compatible-mode/v1"
	LegacyNativeBaseURL = "https://dashscope.aliyuncs.com/api/v1"
	// IntlBaseURL is the OpenAI-compatible root of the international site.
	IntlBaseURL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
	// PlatformBaseURL and PlatformNativeBaseURL are the OpenAI-compatible and
	// native roots of the Qwen AI platform (platform.qianwenai.com), the
	// defaults.
	PlatformBaseURL       = "https://maas.qianwenaiapi.com/compatible-mode/v1"
	PlatformNativeBaseURL = "https://maas.qianwenaiapi.com/api/v1"
	// IntlNativeBaseURL is the native root of the international site.
	IntlNativeBaseURL = "https://dashscope-intl.aliyuncs.com/api/v1"
	// DefaultTimeout bounds one non-streaming request.
	DefaultTimeout = 120 * time.Second
	// DefaultImagePollInterval is the wait between image task polls.
	DefaultImagePollInterval = 3 * time.Second
	// DefaultMaxEmbedInputs is the DashScope limit of texts per embedding
	// request (text-embedding-v3 and v4).
	DefaultMaxEmbedInputs = 10
)

// Config configures a [Provider].
type Config struct {
	// Name is the provider name used in routes; default "qwen".
	Name string
	// APIKey is the DashScope API key. Required.
	APIKey string
	// BaseURL is the OpenAI-compatible root; default DefaultBaseURL.
	BaseURL string
	// NativeBaseURL is the native API root used for image tasks; default
	// DefaultNativeBaseURL.
	NativeBaseURL string
	// Headers are sent with every request.
	Headers http.Header
	// HeaderFunc adds per-model headers to every request (gateways).
	HeaderFunc llm.HeaderFunc
	// Timeout bounds one non-streaming request; zero means DefaultTimeout.
	Timeout time.Duration
	// HTTPClient replaces the default client.
	HTTPClient *http.Client
	// ImagePollInterval is the wait between image task polls in
	// GenerateImage; zero means DefaultImagePollInterval.
	ImagePollInterval time.Duration
	// MaxEmbedInputs is the most inputs sent in one embedding request; Embed
	// splits larger requests. Zero means DefaultMaxEmbedInputs.
	MaxEmbedInputs int
	// JSONObjectOnly sends json_schema requests as JSON mode plus the schema
	// in a system message, for Qwen models without JSON Schema support (only
	// the qwen-plus and qwen-max families have it, in non-thinking mode).
	JSONObjectOnly bool
}

// ConfigDefault returns a Config with the defaults filled in; set APIKey.
func ConfigDefault() Config {
	return Config{Name: DefaultName, BaseURL: DefaultBaseURL, NativeBaseURL: DefaultNativeBaseURL,
		Timeout: DefaultTimeout, ImagePollInterval: DefaultImagePollInterval}
}

// Validate reports missing or malformed fields.
func (c Config) Validate() error {
	if strings.TrimSpace(c.APIKey) == "" {
		return errors.New("qwen: APIKey is required")
	}
	for _, u := range []string{c.BaseURL, c.NativeBaseURL} {
		if u != "" && !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
			return fmt.Errorf("qwen: base URL %q must start with http:// or https://", u)
		}
	}
	if c.Timeout < 0 || c.ImagePollInterval < 0 || c.MaxEmbedInputs < 0 {
		return errors.New("qwen: durations and MaxEmbedInputs must not be negative")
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
	if c.NativeBaseURL == "" {
		c.NativeBaseURL = DefaultNativeBaseURL
	}
	c.NativeBaseURL = strings.TrimRight(c.NativeBaseURL, "/")
	if c.Timeout == 0 {
		c.Timeout = DefaultTimeout
	}
	if c.MaxEmbedInputs == 0 {
		c.MaxEmbedInputs = DefaultMaxEmbedInputs
	}
	if c.ImagePollInterval == 0 {
		c.ImagePollInterval = DefaultImagePollInterval
	}
	return c
}

// String redacts the API key.
func (c Config) String() string {
	return fmt.Sprintf("qwen.Config{Name:%q BaseURL:%q NativeBaseURL:%q APIKey:REDACTED Timeout:%s}",
		c.Name, c.BaseURL, c.NativeBaseURL, c.Timeout)
}

// GoString redacts the API key for %#v.
func (c Config) GoString() string { return c.String() }

// LogValue implements slog.LogValuer with the API key redacted.
func (c Config) LogValue() slog.Value { return slog.StringValue(c.String()) }
