package deepseek

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
)

const maxBody = 32 << 20

// do sends one JSON request to root+path with the provider's credentials and
// returns the open response for 2xx replies. Non-2xx replies become
// *llm.Error. The caller closes the body and owns the context deadline.
func (p *Provider) do(ctx context.Context, method, root, path, model string, extra http.Header, body any) (*http.Response, error) {
	var rd io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, fmt.Errorf("deepseek: encode request: %w", err)
		}
		rd = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(root, "/")+path, rd)
	if err != nil {
		return nil, fmt.Errorf("deepseek: %w", err)
	}
	for k, v := range llm.MergeHeaders(p.cfg.Headers, p.cfg.HeaderFunc, model, extra) {
		req.Header[k] = v
	}
	req.Header.Set("Authorization", "Bearer "+p.cfg.APIKey)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := p.hc.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 300 {
		return resp, nil
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	var e struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Code    any    `json:"code"`
		} `json:"error"`
	}
	_ = json.Unmarshal(raw, &e)
	msg := e.Error.Message
	if msg == "" {
		msg = strings.TrimSpace(string(raw))
		if len(msg) > 300 {
			msg = msg[:300] + "..."
		}
	}
	code := ""
	if e.Error.Code != nil {
		code = fmt.Sprint(e.Error.Code)
	}
	return nil, &llm.Error{Provider: p.Name(), Model: model, StatusCode: resp.StatusCode, Code: code,
		Type: e.Error.Type, Message: msg, RetryAfter: llm.RetryAfterHeader(resp.Header)}
}

// doJSON is do plus reading and decoding the whole reply into out, under the
// configured timeout.
func (p *Provider) doJSON(ctx context.Context, method, root, path, model string, extra http.Header, body, out any) error {
	ctx, cancel := context.WithTimeout(ctx, p.cfg.Timeout)
	defer cancel()
	resp, err := p.do(ctx, method, root, path, model, extra, body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxBody))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return fmt.Errorf("deepseek: decode %s: %w", path, err)
	}
	return nil
}
