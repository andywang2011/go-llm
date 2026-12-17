package llm

import (
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"time"
)

// Defaults applied by [ConfigDefault] and by [New] for zero fields.
const (
	DefaultMaxAttempts = 3
	DefaultBaseDelay   = 500 * time.Millisecond
	DefaultMaxDelay    = 20 * time.Second
)

// Config configures a [Client].
type Config struct {
	// Providers are the configured vendor endpoints. At least one is required
	// and names must be unique.
	Providers []Provider
	// Routes map model names to provider names. A Pattern is either an exact
	// model name or contains '*' wildcards ("gpt-*", "*-image*").
	Routes []Route
	// Default is the provider used when no route matches. Empty means the
	// first entry of Providers.
	Default string
	// Aliases map a logical model name used by application code to a real
	// model name, resolved once before routing ("pdf-parse" -> "qwen-plus").
	Aliases map[string]string
	// Retry controls retries of failed calls; see [RetryConfig].
	Retry RetryConfig
	// Observer, when non-nil, is told about every call after it finishes.
	Observer Observer
	// Fallbacks maps a model or alias to the models to try, in order, when it
	// cannot be served; see the failover notes in failover.go. Each fallback
	// is routed like any model. Not used when a request names a Provider.
	Fallbacks map[string][]string
	// Breaker tunes the circuit breaker that skips a provider that keeps failing.
	Breaker BreakerConfig
}

// Route maps a model name pattern to a provider name.
type Route struct {
	// Pattern is an exact model name or a pattern with '*' wildcards.
	Pattern string
	// Provider is the [Provider.Name] that serves matching models.
	Provider string
}

// RetryConfig controls retries in [Client]. Provider modules disable their
// SDK's own retries so a call is retried at one layer only.
type RetryConfig struct {
	// MaxAttempts is the total number of attempts including the first.
	// Zero means DefaultMaxAttempts; 1 disables retries.
	MaxAttempts int
	// BaseDelay is the first backoff delay, doubled per attempt with jitter.
	// Zero means DefaultBaseDelay.
	BaseDelay time.Duration
	// MaxDelay caps one backoff delay, including a server Retry-After.
	// Zero means DefaultMaxDelay.
	MaxDelay time.Duration
}

// HeaderFunc returns extra HTTP headers for one call to model. Provider
// modules call it for every request, which lets a gateway route on a header.
// It may return nil.
type HeaderFunc func(model string) http.Header

// HigressHeaders is the [HeaderFunc] preset for the Higress AI gateway: it
// sets X-Higress-LLM-Model to the model and, when vendor is not empty,
// X-Higress-Llm-Provider to vendor (needed for native, non-OpenAI protocols
// such as Gemini's generateContent).
func HigressHeaders(vendor string) HeaderFunc {
	return func(model string) http.Header {
		h := http.Header{}
		if model != "" {
			h.Set("X-Higress-LLM-Model", model)
		}
		if vendor != "" {
			h.Set("X-Higress-Llm-Provider", vendor)
		}
		return h
	}
}

// MergeHeaders combines static headers with the per-model headers of fn and
// returns a new header; fn values win. Provider modules use it.
func MergeHeaders(static http.Header, fn HeaderFunc, model string, perCall http.Header) http.Header {
	out := http.Header{}
	for k, v := range static {
		out[k] = append([]string(nil), v...)
	}
	if fn != nil {
		for k, v := range fn(model) {
			out[k] = append([]string(nil), v...)
		}
	}
	for k, v := range perCall {
		out[k] = append([]string(nil), v...)
	}
	return out
}

// ConfigDefault returns a Config with the retry defaults filled in.
func ConfigDefault() Config {
	return Config{Retry: RetryConfig{
		MaxAttempts: DefaultMaxAttempts,
		BaseDelay:   DefaultBaseDelay,
		MaxDelay:    DefaultMaxDelay,
	}}
}

// Validate reports configuration errors: no providers, duplicate or empty
// provider names, routes or a default naming an unknown provider, empty
// patterns, and alias cycles.
func (c Config) Validate() error {
	if len(c.Providers) == 0 {
		return errors.New("llm: at least one provider is required")
	}
	names := make(map[string]bool, len(c.Providers))
	for i, p := range c.Providers {
		if p == nil {
			return fmt.Errorf("llm: Providers[%d] is nil", i)
		}
		n := p.Name()
		if strings.TrimSpace(n) == "" {
			return fmt.Errorf("llm: Providers[%d] has an empty name", i)
		}
		if names[n] {
			return fmt.Errorf("llm: duplicate provider name %q", n)
		}
		names[n] = true
	}
	if c.Default != "" && !names[c.Default] {
		return fmt.Errorf("llm: Default names unknown provider %q", c.Default)
	}
	for i, r := range c.Routes {
		if strings.TrimSpace(r.Pattern) == "" {
			return fmt.Errorf("llm: Routes[%d] has an empty pattern", i)
		}
		if !names[r.Provider] {
			return fmt.Errorf("llm: route %q names unknown provider %q", r.Pattern, r.Provider)
		}
	}
	for from := range c.Aliases {
		seen := map[string]bool{from: true}
		for to, ok := c.Aliases[from]; ok; to, ok = c.Aliases[to] {
			if seen[to] {
				return fmt.Errorf("llm: alias cycle at %q", from)
			}
			seen[to] = true
		}
	}
	for from, models := range c.Fallbacks {
		if strings.TrimSpace(from) == "" || len(models) == 0 {
			return errors.New("llm: Fallbacks needs a model and at least one fallback model")
		}
		for _, m := range models {
			if strings.TrimSpace(m) == "" {
				return fmt.Errorf("llm: Fallbacks[%q] has an empty model", from)
			}
		}
	}
	if c.Retry.MaxAttempts < 0 || c.Retry.BaseDelay < 0 || c.Retry.MaxDelay < 0 {
		return errors.New("llm: Retry values must not be negative")
	}
	return nil
}

func (c Config) withDefaults() Config {
	if c.Retry.MaxAttempts == 0 {
		c.Retry.MaxAttempts = DefaultMaxAttempts
	}
	if c.Retry.BaseDelay == 0 {
		c.Retry.BaseDelay = DefaultBaseDelay
	}
	if c.Retry.MaxDelay == 0 {
		c.Retry.MaxDelay = DefaultMaxDelay
	}
	if c.Breaker.Threshold == 0 {
		c.Breaker.Threshold = DefaultBreakerThreshold
	}
	if c.Breaker.Cooldown == 0 {
		c.Breaker.Cooldown = DefaultBreakerCooldown
	}
	return c
}

// String lists provider names and routes; providers print their own redacted form.
func (c Config) String() string {
	names := make([]string, 0, len(c.Providers))
	for _, p := range c.Providers {
		if p != nil {
			names = append(names, p.Name())
		}
	}
	return fmt.Sprintf("Config{Providers:%v Routes:%d Default:%q Aliases:%d Retry:%+v}",
		names, len(c.Routes), c.Default, len(c.Aliases), c.Retry)
}

// GoString is String, so %#v does not print provider internals.
func (c Config) GoString() string { return c.String() }

// LogValue implements slog.LogValuer with the same redacted view.
func (c Config) LogValue() slog.Value { return slog.StringValue(c.String()) }
