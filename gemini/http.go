package gemini

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

// maxReply caps a reply read into memory.
const maxReply = 64 << 20

// post sends a JSON request to {BaseURL}/{APIVersion}{path} for the endpoints
// the SDK does not cover (Imagen predict, the Interactions API). With
// timed bounds the call by Config.Timeout (not for streams).
func (p *Provider) post(ctx context.Context, path, model string, header http.Header, body any, timed bool) ([]byte, error) {
	resp, cancel, err := p.send(ctx, path, model, header, body, timed)
	if err != nil {
		return nil, err
	}
	defer cancel()
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxReply))
	if err != nil {
		return nil, p.wrapErr(model, err)
	}
	return raw, nil
}

// send performs the request and maps non-2xx replies to *llm.Error. The
// caller closes resp.Body and calls cancel.
func (p *Provider) send(ctx context.Context, path, model string, header http.Header, body any, timed bool) (*http.Response, context.CancelFunc, error) {
	b, err := json.Marshal(body)
	if err != nil {
		return nil, nil, err
	}
	cancel := context.CancelFunc(func() {})
	if timed {
		ctx, cancel = context.WithTimeout(ctx, p.cfg.Timeout)
	}
	url := strings.TrimRight(p.cfg.BaseURL, "/") + "/" + p.cfg.APIVersion + path
	hr, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(b))
	if err != nil {
		cancel()
		return nil, nil, err
	}
	hr.Header = llm.MergeHeaders(p.cfg.Headers.Clone(), p.cfg.HeaderFunc, model, header)
	hr.Header.Set("Content-Type", "application/json")
	hr.Header.Set("X-Goog-Api-Key", p.cfg.APIKey)
	resp, err := p.hc.Do(hr)
	if err != nil {
		cancel()
		return nil, nil, p.wrapErr(model, err)
	}
	if resp.StatusCode/100 != 2 {
		defer cancel()
		defer resp.Body.Close()
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		var e struct {
			Error struct {
				Message string `json:"message"`
				Status  string `json:"status"`
			} `json:"error"`
		}
		_ = json.Unmarshal(raw, &e)
		msg := e.Error.Message
		if msg == "" {
			msg = truncate(string(raw), 300)
		}
		return nil, nil, p.wrapErr(model, genai.APIError{Code: resp.StatusCode, Message: msg, Status: e.Error.Status})
	}
	return resp, cancel, nil
}
