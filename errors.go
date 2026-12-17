package llm

import (
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// Sentinel errors. Match them with errors.Is; an [*Error] from a vendor
// matches the sentinel of its class.
var (
	// ErrUnsupported: the routed provider lacks the capability or option.
	ErrUnsupported = errors.New("llm: unsupported")
	// ErrNoProvider: no provider is configured for the model.
	ErrNoProvider = errors.New("llm: no provider for model")
	// ErrInvalidRequest: the request was rejected before or by the vendor (HTTP 400/422).
	ErrInvalidRequest = errors.New("llm: invalid request")
	// ErrAuth: credentials were rejected (HTTP 401/403).
	ErrAuth = errors.New("llm: authentication failed")
	// ErrNotFound: the model, file, batch or task does not exist (HTTP 404).
	ErrNotFound = errors.New("llm: not found")
	// ErrRateLimited: the vendor throttled the call (HTTP 429).
	ErrRateLimited = errors.New("llm: rate limited")
	// ErrContextTooLong: the prompt exceeds the model's context window.
	ErrContextTooLong = errors.New("llm: context length exceeded")
	// ErrContentFiltered: the vendor's safety system blocked the input or output.
	ErrContentFiltered = errors.New("llm: content filtered")
	// ErrServer: the vendor failed (HTTP 5xx).
	ErrServer = errors.New("llm: server error")
)

// Error is a failure reported by a vendor, normalised across providers.
type Error struct {
	// Provider is the provider name that produced the error.
	Provider string
	// Model is the model of the call, when known.
	Model string
	// StatusCode is the HTTP status, or 0 when the error did not come from HTTP.
	StatusCode int
	// Code is the vendor's error code ("context_length_exceeded", "RESOURCE_EXHAUSTED").
	Code string
	// Type is the vendor's error type or status string, when it has one.
	Type string
	// Message is the vendor's human-readable message.
	Message string
	// RequestID is the vendor request id, for support tickets.
	RequestID string
	// RetryAfter is the server's Retry-After hint, or zero.
	RetryAfter time.Duration
	// Err is the underlying SDK error, when there is one.
	Err error
}

// Error formats the error without request content.
func (e *Error) Error() string {
	var b strings.Builder
	b.WriteString("llm")
	if e.Provider != "" {
		b.WriteString(" ")
		b.WriteString(e.Provider)
	}
	if e.StatusCode != 0 {
		fmt.Fprintf(&b, " %d", e.StatusCode)
	}
	if e.Code != "" {
		fmt.Fprintf(&b, " %s", e.Code)
	}
	b.WriteString(": ")
	if e.Message != "" {
		b.WriteString(e.Message)
	} else {
		b.WriteString(http.StatusText(e.StatusCode))
	}
	if e.RequestID != "" {
		fmt.Fprintf(&b, " (request %s)", e.RequestID)
	}
	return b.String()
}

// Unwrap returns the underlying SDK error.
func (e *Error) Unwrap() error { return e.Err }

// Is matches the sentinel errors by status code and well-known codes.
func (e *Error) Is(target error) bool {
	code := strings.ToLower(e.Code + " " + e.Type)
	switch target {
	case ErrInvalidRequest:
		return e.StatusCode == http.StatusBadRequest || e.StatusCode == http.StatusUnprocessableEntity
	case ErrAuth:
		return e.StatusCode == http.StatusUnauthorized || e.StatusCode == http.StatusForbidden
	case ErrNotFound:
		return e.StatusCode == http.StatusNotFound
	case ErrRateLimited:
		return e.StatusCode == http.StatusTooManyRequests || strings.Contains(code, "rate_limit") ||
			strings.Contains(code, "resource_exhausted") || strings.Contains(code, "throttl")
	case ErrContextTooLong:
		return strings.Contains(code, "context_length") || strings.Contains(code, "context_window") ||
			strings.Contains(strings.ToLower(e.Message), "maximum context length") ||
			strings.Contains(strings.ToLower(e.Message), "prompt is too long")
	case ErrContentFiltered:
		return strings.Contains(code, "content_filter") || strings.Contains(code, "content_policy") ||
			strings.Contains(code, "safety") || strings.Contains(code, "data_inspection")
	case ErrServer:
		return e.StatusCode >= 500
	}
	return false
}

// Retryable reports whether repeating the same call may succeed: request
// timeouts, conflicts, throttling and server errors.
func (e *Error) Retryable() bool {
	switch {
	case e.StatusCode == http.StatusRequestTimeout, e.StatusCode == http.StatusConflict,
		e.StatusCode == http.StatusTooManyRequests, e.StatusCode >= 500:
		return true
	}
	return false
}

// RetryAfterHeader parses a Retry-After or retry-after-ms header; zero when absent.
// Provider modules use it when building an [Error].
func RetryAfterHeader(h http.Header) time.Duration {
	if h == nil {
		return 0
	}
	if v := h.Get("Retry-After-Ms"); v != "" {
		if ms, err := strconv.ParseFloat(v, 64); err == nil && ms > 0 {
			return time.Duration(ms * float64(time.Millisecond))
		}
	}
	v := h.Get("Retry-After")
	if v == "" {
		return 0
	}
	if s, err := strconv.Atoi(v); err == nil && s > 0 {
		return time.Duration(s) * time.Second
	}
	if t, err := http.ParseTime(v); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}

// Unsupported returns an error matching [ErrUnsupported] that names the
// provider and the missing capability or option.
func Unsupported(provider, what string) error {
	return fmt.Errorf("%w: provider %q does not support %s", ErrUnsupported, provider, what)
}

// InvalidRequest returns an error matching [ErrInvalidRequest].
func InvalidRequest(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrInvalidRequest, fmt.Sprintf(format, args...))
}
