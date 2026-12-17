package llm

import (
	"context"
	"errors"
	"io"
	"math/rand/v2"
	"net"
	"time"
)

// retryPolicy says which errors a call may retry.
type retryPolicy int

const (
	// retryAll: idempotent or side-effect-free calls; retry on any retryable error.
	retryAll retryPolicy = iota
	// retryThrottled: calls that create remote state; retry only when the
	// vendor refused the call before doing any work (429).
	retryThrottled
	// retryNever: the call cannot be repeated (for example a consumed body).
	retryNever
)

// shouldRetry reports whether err may be retried under policy.
func shouldRetry(err error, policy retryPolicy) bool {
	if err == nil || policy == retryNever || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var e *Error
	if errors.As(err, &e) {
		if policy == retryThrottled {
			return e.StatusCode == 429
		}
		return e.Retryable()
	}
	if policy == retryThrottled {
		return false
	}
	var ne net.Error
	if errors.As(err, &ne) {
		return true
	}
	return errors.Is(err, io.ErrUnexpectedEOF)
}

// backoff returns the wait before attempt n (1-based retry count).
func backoff(cfg RetryConfig, n int, err error) time.Duration {
	var e *Error
	if errors.As(err, &e) && e.RetryAfter > 0 {
		return min(e.RetryAfter, cfg.MaxDelay)
	}
	d := cfg.BaseDelay << (n - 1)
	if d <= 0 || d > cfg.MaxDelay {
		d = cfg.MaxDelay
	}
	// Full jitter in [d/2, d).
	half := d / 2
	if half > 0 {
		d = half + time.Duration(rand.Int64N(int64(half))) //nolint:gosec // jitter, not security
	}
	return d
}

// sleep waits d or until ctx ends.
func sleep(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
