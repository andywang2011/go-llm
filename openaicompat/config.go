package openaicompat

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
	DefaultName = "openaicompat"
	// DefaultTimeout bounds one non-streaming request. Streams, batch result
	// downloads and file content are bounded by the caller's context only.
	DefaultTimeout = 120 * time.Second
	// DefaultMaxEmbedInputs is OpenAI's limit of inputs per embeddings request.
	DefaultMaxEmbedInputs = 2048
)

// Config configures a [Provider].
type Config struct {
	// Name is the provider name used in routes; default "openaicompat".
	Name string
	// BaseURL is the API root including the version path, for example
	// https://api.openai.com/v1 or https://api.deepseek.com. Required.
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
	// Dialect adapts to OpenAI-compatible vendors; the zero value is [OpenAI].
	Dialect Dialect
	// MaxEmbedInputs is the most inputs sent in one embeddings request;
	// Embed splits larger requests and joins the results. Zero means
	// DefaultMaxEmbedInputs.
	MaxEmbedInputs int
}

// Dialect describes how an OpenAI-compatible endpoint differs from OpenAI.
type Dialect struct {
	// MaxTokensField is the body field for llm.ChatReq.MaxTokens:
	// "max_completion_tokens" (OpenAI, required by reasoning models) or
	// "max_tokens" (most compatible vendors). Empty means "max_completion_tokens".
	MaxTokensField string
	// ReasoningField is the assistant message field that carries reasoning
	// text in responses and stream deltas ("reasoning_content" for DeepSeek,
	// Qwen, Doubao). Empty means the vendor returns none.
	ReasoningField string
	// Reasoning maps llm.Reasoning to extra body fields. Nil sends OpenAI's
	// reasoning_effort.
	Reasoning func(r llm.Reasoning) map[string]any
	// JSONObjectOnly marks vendors with JSON mode but no JSON Schema: a
	// json_schema ResponseFormat is sent as json_object, and a system message
	// carrying the schema (llm.SchemaInstruction) is put first. It also
	// satisfies vendors that require the word "json" in the prompt.
	JSONObjectOnly bool
	// ExtraRoles are vendor-defined message roles sent as {"role", "content"}
	// with the message text (DeepSeek's "latest_reminder").
	ExtraRoles []llm.Role
	// EchoReasoning sends the reasoning text of earlier assistant turns back
	// in ReasoningField. DeepSeek requires it in thinking mode with tools.
	EchoReasoning bool
	// ThoughtSignatures keeps the signature Gemini puts on a tool call
	// (extra_content.google.thought_signature) in llm.ToolCall.Signature and
	// sends it back with the call. Gemini 3 models refuse a tool result whose
	// call has lost it. Leave it off for other vendors: they may refuse the
	// unknown field.
	ThoughtSignatures bool
	// NoStreamUsage stops the provider from asking for usage in streams
	// (stream_options.include_usage), for endpoints that reject it.
	NoStreamUsage bool
}

// OpenAI is the dialect of api.openai.com.
func OpenAI() Dialect { return Dialect{MaxTokensField: "max_completion_tokens"} }

// Compatible is a dialect for typical OpenAI-compatible vendors: max_tokens
// and reasoning text in reasoning_content.
func Compatible() Dialect {
	return Dialect{MaxTokensField: "max_tokens", ReasoningField: "reasoning_content"}
}

// ConfigDefault returns a Config with the defaults filled in; set APIKey and
// BaseURL.
func ConfigDefault() Config {
	return Config{Name: DefaultName, Timeout: DefaultTimeout, Dialect: OpenAI()}
}

// Validate reports missing or malformed fields.
func (c Config) Validate() error {
	if strings.TrimSpace(c.APIKey) == "" {
		return errors.New("openaicompat: APIKey is required")
	}
	if strings.TrimSpace(c.BaseURL) == "" {
		return errors.New("openaicompat: BaseURL is required")
	}
	if !strings.HasPrefix(c.BaseURL, "http://") && !strings.HasPrefix(c.BaseURL, "https://") {
		return fmt.Errorf("openaicompat: BaseURL %q must start with http:// or https://", c.BaseURL)
	}
	if c.MaxEmbedInputs < 0 {
		return errors.New("openaicompat: MaxEmbedInputs must not be negative")
	}
	if c.Timeout < 0 {
		return errors.New("openaicompat: Timeout must not be negative")
	}
	return nil
}

func (c Config) withDefaults() Config {
	if c.Name == "" {
		c.Name = DefaultName
	}
	c.BaseURL = strings.TrimRight(c.BaseURL, "/")
	if c.Timeout == 0 {
		c.Timeout = DefaultTimeout
	}
	if c.MaxEmbedInputs == 0 {
		c.MaxEmbedInputs = DefaultMaxEmbedInputs
	}
	if c.Dialect.MaxTokensField == "" {
		c.Dialect.MaxTokensField = "max_completion_tokens"
	}
	return c
}

// String redacts the API key.
func (c Config) String() string {
	return fmt.Sprintf("openaicompat.Config{Name:%q BaseURL:%q APIKey:REDACTED Timeout:%s}", c.Name, c.BaseURL, c.Timeout)
}

// GoString redacts the API key for %#v.
func (c Config) GoString() string { return c.String() }

// LogValue implements slog.LogValuer with the API key redacted.
func (c Config) LogValue() slog.Value { return slog.StringValue(c.String()) }
