package llm

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"
)

// client implements [Client].
type client struct {
	cfg     Config
	router  *router
	breaker *breaker
}

// New builds a [Client] from cfg. It validates cfg and fills retry defaults.
func New(cfg Config) (Client, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	c := &client{cfg: cfg, router: newRouter(cfg), breaker: newBreaker(cfg.Breaker)}
	for from, models := range cfg.Fallbacks {
		for _, m := range models {
			if _, _, err := c.router.resolve(m, ""); err != nil {
				return nil, fmt.Errorf("llm: fallback %q -> %q: %w", from, m, err)
			}
		}
	}
	return c, nil
}

// Resolve implements [Client].
func (c *client) Resolve(model string) (string, string, error) {
	p, m, err := c.router.resolve(model, "")
	if err != nil {
		return "", m, err
	}
	return p.Name(), m, nil
}

// Supports implements [Client].
func (c *client) Supports(model string, cp Capability) bool {
	p, _, err := c.router.resolve(model, "")
	return err == nil && Has(p, cp)
}

// Provider implements [Client].
func (c *client) Provider(name string) (Provider, bool) {
	p, ok := c.router.providers[name]
	return p, ok
}

// Close implements [Client].
func (c *client) Close() error {
	var errs []error
	for _, p := range c.router.order {
		if cl, ok := p.(io.Closer); ok {
			if err := cl.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	return errors.Join(errs...)
}

// route resolves the provider and checks the capability.
func (c *client) route(model, explicit string, cp Capability) (Provider, string, error) {
	p, resolved, err := c.router.resolve(model, explicit)
	if err != nil {
		return nil, resolved, err
	}
	if !Has(p, cp) {
		return nil, resolved, Unsupported(p.Name(), string(cp))
	}
	return p, resolved, nil
}

// observe reports a finished call.
func (c *client) observe(ctx context.Context, info CallInfo) {
	if c.cfg.Observer == nil {
		return
	}
	info.Duration = time.Since(info.Start)
	c.cfg.Observer.OnCall(ctx, info)
}

// invoke runs one routed call with retries, failover and observation. usage
// may be nil.
func invoke[R any](
	ctx context.Context, c *client, op Op, model, explicit string, cp Capability, policy retryPolicy,
	fn func(p Provider, model string) (R, error), usage func(R) Usage,
) (R, error) {
	var zero R
	info := CallInfo{Op: op, Start: time.Now()}
	targets, resolved, err := c.targets(model, explicit, cp, canFailover(op))
	info.Model = resolved
	if resolved != model {
		info.Alias = model
	}
	if err != nil {
		info.Err = err
		c.observe(ctx, info)
		return zero, err
	}
	var out R
	var errs []error
	for i, t := range targets {
		last := i == len(targets)-1
		if !last && !c.breaker.allow(t.p.Name()) {
			info.Failed = append(info.Failed, t.label()+" (circuit open)")
			continue
		}
		info.Provider, info.Model = t.p.Name(), t.model
		info.Alias = ""
		if t.model != model {
			info.Alias = model
		}
		out, err = attempts(ctx, c, &info, t, policy, fn)
		if err == nil || !failoverable(err, policy) {
			c.breaker.record(t.p.Name(), true)
			errs = append(errs[:0], err)
			break
		}
		c.breaker.record(t.p.Name(), false)
		errs = append(errs, err)
		if !last {
			info.Failed = append(info.Failed, t.label())
		}
	}
	err = errors.Join(errs...)
	if len(errs) == 1 {
		err = errs[0]
	}
	info.Err = err
	if err == nil && usage != nil {
		info.Usage = usage(out)
	}
	c.observe(ctx, info)
	if err != nil {
		return zero, err
	}
	return out, nil
}

// attempts runs fn against one target with the retry policy.
func attempts[R any](ctx context.Context, c *client, info *CallInfo, t target, policy retryPolicy,
	fn func(p Provider, model string) (R, error)) (R, error) {
	var out R
	var err error
	for attempt := 1; ; attempt++ {
		info.Attempts = attempt
		out, err = fn(t.p, t.model)
		if err == nil || attempt >= c.cfg.Retry.MaxAttempts || !shouldRetry(err, policy) {
			return out, err
		}
		if serr := sleep(ctx, backoff(c.cfg.Retry, attempt, err)); serr != nil {
			return out, errors.Join(err, serr)
		}
	}
}
