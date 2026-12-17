package llm

import (
	"context"
	"errors"
	"net/http"
	"sync"
	"time"
)

// Failover moves a call to another model when the routed provider is down.
//
// Configure it with [Config.Fallbacks]: for a model (or alias) an ordered list
// of other models, each routed through the normal router, so a fallback may
// live on any configured provider. When the primary fails with a
// provider-side error (outage, overload, rate limit, exhausted quota, bad key)
// after its retries, the next model is tried. Only calls that create no state
// on the failed provider move: chat, streaming chat (before the first event),
// embeddings, rerank, token counting, images, speech, transcription, and
// creating a batch, an image task or a file. Calls on something that already
// exists at one provider (polling or cancelling a batch, reading results,
// files, image tasks) stay with the provider recorded in the reference, so
// keep Batch.Ref() (it names the provider that accepted the work) and keep
// that provider configured until its work is collected.

// BreakerConfig tunes the per-provider circuit breaker that makes failover
// immediate: after Threshold consecutive provider-side failures the provider
// is skipped for Cooldown (when a fallback exists), instead of spending the
// retries of every request on a provider that is down. A request is let
// through after the cooldown to test recovery.
type BreakerConfig struct {
	// Threshold is the number of consecutive failures that opens the breaker;
	// 0 means DefaultBreakerThreshold and a negative value disables it.
	Threshold int
	// Cooldown is how long an open breaker skips the provider; 0 means
	// DefaultBreakerCooldown.
	Cooldown time.Duration
}

// Breaker defaults.
const (
	DefaultBreakerThreshold = 5
	DefaultBreakerCooldown  = 30 * time.Second
)

// target is one provider and the model name to send it.
type target struct {
	p     Provider
	model string
}

func (t target) label() string { return t.p.Name() + "/" + t.model }

// canFailover reports whether op creates no state at the provider it fails on.
func canFailover(op Op) bool {
	switch op {
	case OpChat, OpChatStream, OpEmbed, OpRerank, OpCountTokens, OpImage, OpImageSubmit,
		OpSpeech, OpTranscribe, OpBatchCreate, OpFileUpload:
		return true
	}
	return false
}

// targets lists the providers to try, primary first. resolved is the primary
// model name after aliases. Only a primary that has no provider at all is an
// error when fallbacks could still serve the call; an explicit provider
// disables failover.
func (c *client) targets(model, explicit string, cp Capability, failover bool) ([]target, string, error) {
	p, resolved, err := c.route(model, explicit, cp)
	if explicit != "" || !failover || len(c.cfg.Fallbacks) == 0 {
		if err != nil {
			return nil, resolved, err
		}
		return []target{{p, resolved}}, resolved, nil
	}
	if err != nil && errors.Is(err, ErrNoProvider) {
		return nil, resolved, err
	}
	var out []target
	seen := map[string]bool{}
	add := func(t target) {
		if !seen[t.label()] {
			seen[t.label()] = true
			out = append(out, t)
		}
	}
	if err == nil {
		add(target{p, resolved})
	}
	fallbacks, ok := c.cfg.Fallbacks[model]
	if !ok {
		fallbacks = c.cfg.Fallbacks[resolved]
	}
	for _, fm := range fallbacks {
		if fp, fr, ferr := c.route(fm, "", cp); ferr == nil {
			add(target{fp, fr})
		}
	}
	if len(out) == 0 {
		return nil, resolved, err
	}
	return out, resolved, nil
}

// failoverable reports whether err says the provider cannot serve the call
// (as opposed to the call being wrong), so another provider may. Calls that
// create state (retryThrottled) move only on answers that mean nothing was
// created: throttling, 502/503/504 and credential or quota refusals; a
// timeout leaves the outcome unknown and never moves.
func failoverable(err error, policy retryPolicy) bool {
	if err == nil || policy == retryNever || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var e *Error
	if errors.As(err, &e) {
		switch e.StatusCode {
		case http.StatusUnauthorized, http.StatusPaymentRequired, http.StatusForbidden, http.StatusTooManyRequests,
			http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
			return true
		}
		if policy == retryThrottled {
			return false
		}
		return e.StatusCode == http.StatusRequestTimeout || e.StatusCode >= 500
	}
	return shouldRetry(err, policy)
}

// breaker is a per-provider circuit breaker.
type breaker struct {
	mu        sync.Mutex
	threshold int
	cooldown  time.Duration
	st        map[string]*breakerState
}

type breakerState struct {
	fails     int
	openUntil time.Time
}

func newBreaker(cfg BreakerConfig) *breaker {
	return &breaker{threshold: cfg.Threshold, cooldown: cfg.Cooldown, st: map[string]*breakerState{}}
}

// allow reports whether the provider should be tried now. After the cooldown
// one caller is let through (the others keep skipping) to test recovery.
func (b *breaker) allow(name string) bool {
	if b.threshold < 0 {
		return true
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	s := b.st[name]
	if s == nil || s.fails < b.threshold {
		return true
	}
	now := time.Now()
	if now.Before(s.openUntil) {
		return false
	}
	s.openUntil = now.Add(b.cooldown)
	return true
}

// record notes the outcome: healthy resets the count, a provider-side failure
// adds to it and opens the breaker at the threshold.
func (b *breaker) record(name string, healthy bool) {
	if b.threshold < 0 {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	s := b.st[name]
	if s == nil {
		s = &breakerState{}
		b.st[name] = s
	}
	if healthy {
		s.fails = 0
		return
	}
	s.fails++
	if s.fails >= b.threshold {
		s.openUntil = time.Now().Add(b.cooldown)
	}
}

// portable returns req without the vendor-specific parts (ChatReq.Extra and
// Message.Extra, which carry one vendor's parameters) when p is not the
// provider the request was routed to first, so a fallback vendor is not sent
// parameters it would reject. model and explicit are the routing key of the
// call. The caller's request is not modified.
func (c *client) portable(req ChatReq, model, explicit string, p Provider) ChatReq {
	primary, _, err := c.router.resolve(model, explicit)
	if err != nil || primary.Name() == p.Name() {
		return req
	}
	req.Extra = nil
	msgs := make([]Message, len(req.Messages))
	copy(msgs, req.Messages)
	for i := range msgs {
		msgs[i].Extra = nil
	}
	req.Messages = msgs
	return req
}
