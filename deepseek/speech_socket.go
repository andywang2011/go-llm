package deepseek

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"net/http"
	"net/url"
	"strings"
	"sync"

	llm "github.com/andywang2011/go-llm"
	"github.com/coder/websocket"
)

// SpeechSocketOpts configures a streaming text-to-speech session.
type SpeechSocketOpts struct {
	// Voice is VoiceStella (default) or VoiceTide.
	Voice string
	// Format is "pcm" (default; raw 24 kHz 16-bit mono) or "opus" (raw Opus
	// packets without a container: they cannot be saved as an Ogg file as is).
	Format string
	// KeepMarkdown reads Markdown syntax aloud instead of stripping it.
	KeepMarkdown bool
	Header       http.Header
}

// SpeechSession is one open text-to-speech WebSocket. Send text pieces while
// reading Audio, for example while a chat answer is still streaming; call
// Finish after the last piece. A session ends after 30 minutes, after 60
// seconds without text, or after 10000 billable characters. Send and Finish
// may run concurrently with Audio; Send and Finish must not run concurrently
// with each other.
type SpeechSession struct {
	p    *Provider
	conn *websocket.Conn
	mime string

	mu     sync.Mutex
	closed bool
}

// SpeechSocket opens a streaming session on /v1/tools/tts. Close it when done.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/tts/
func (p *Provider) SpeechSocket(ctx context.Context, opts SpeechSocketOpts) (*SpeechSession, error) {
	format := strings.ToLower(opts.Format)
	mime := ""
	switch format {
	case "", "pcm":
		format, mime = "pcm", "audio/pcm"
	case "opus":
		mime = "audio/opus"
	default:
		return nil, llm.InvalidRequest("deepseek: socket speech format %q not supported (use pcm or opus)", opts.Format)
	}
	u, err := url.Parse(strings.TrimRight(p.cfg.BaseURL, "/") + "/v1/tools/tts")
	if err != nil {
		return nil, fmt.Errorf("deepseek: %w", err)
	}
	switch u.Scheme {
	case "https":
		u.Scheme = "wss"
	case "http":
		u.Scheme = "ws"
	}
	q := url.Values{"format": {format}}
	if opts.Voice != "" {
		q.Set("voice_id", opts.Voice)
	}
	if opts.KeepMarkdown {
		q.Set("filter_markdown", "false")
	}
	u.RawQuery = q.Encode()

	h := http.Header{}
	for k, v := range llm.MergeHeaders(p.cfg.Headers, p.cfg.HeaderFunc, "", opts.Header) {
		h[k] = v
	}
	h.Set("Authorization", "Bearer "+p.cfg.APIKey)
	conn, resp, err := websocket.Dial(ctx, u.String(), &websocket.DialOptions{HTTPClient: p.hc, HTTPHeader: h})
	if err != nil {
		if resp != nil {
			status := resp.StatusCode
			return nil, &llm.Error{Provider: p.Name(), StatusCode: status, Message: "websocket handshake failed: " + resp.Status,
				RetryAfter: llm.RetryAfterHeader(resp.Header)}
		}
		return nil, err
	}
	conn.SetReadLimit(8 << 20)
	return &SpeechSession{p: p, conn: conn, mime: mime}, nil
}

// MIMEType describes the audio frames: "audio/pcm" or "audio/opus".
func (s *SpeechSession) MIMEType() string { return s.mime }

func (s *SpeechSession) event(ctx context.Context, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return s.conn.Write(ctx, websocket.MessageText, b)
}

// Send adds a piece of text to read. Pieces are joined in order.
func (s *SpeechSession) Send(ctx context.Context, text string) error {
	if text == "" {
		return nil
	}
	return s.event(ctx, map[string]string{"event": "text", "text": text})
}

// Finish tells the server no more text follows; Audio ends once the last
// audio has been delivered.
func (s *SpeechSession) Finish(ctx context.Context) error {
	return s.event(ctx, map[string]string{"event": "finish_text"})
}

// Audio yields the audio frames in order until the server's finish message.
// A finish code other than "success" is returned as *llm.Error
// (content_filter matches llm.ErrContentFiltered, invalid_input is a 400,
// input_timeout a 408, service_error a 500). The frames are only valid until
// the next iteration step.
func (s *SpeechSession) Audio(ctx context.Context) iter.Seq2[[]byte, error] {
	return func(yield func([]byte, error) bool) {
		for {
			typ, data, err := s.conn.Read(ctx)
			if err != nil {
				if s.isClosed() {
					return
				}
				yield(nil, err)
				return
			}
			if typ == websocket.MessageBinary {
				if !yield(data, nil) {
					return
				}
				continue
			}
			var fin struct {
				Event   string `json:"event"`
				Code    string `json:"code"`
				Message string `json:"message"`
			}
			if json.Unmarshal(data, &fin) != nil || fin.Event != "finish" {
				continue
			}
			if fin.Code != "" && fin.Code != "success" {
				yield(nil, s.finishError(fin.Code, fin.Message))
			}
			return
		}
	}
}

func (s *SpeechSession) finishError(code, msg string) error {
	status := http.StatusInternalServerError
	switch code {
	case "invalid_input", "content_filter":
		status = http.StatusBadRequest
	case "input_timeout":
		status = http.StatusRequestTimeout
	}
	return &llm.Error{Provider: s.p.Name(), StatusCode: status, Code: code, Message: msg}
}

func (s *SpeechSession) isClosed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

// Close ends the session. It is safe to call more than once.
func (s *SpeechSession) Close() error {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	return s.conn.Close(websocket.StatusNormalClosure, "")
}

// SpeechChunks reads texts aloud as they arrive and yields the audio: feed
// it the pieces of a streaming chat answer to get speech while the model is
// still writing. The session is opened, fed and closed for you.
//
//	for audio, err := range p.SpeechChunks(ctx, deepseek.SpeechSocketOpts{}, texts) { ... }
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/tts/
func (p *Provider) SpeechChunks(ctx context.Context, opts SpeechSocketOpts, texts iter.Seq[string]) iter.Seq2[[]byte, error] {
	return func(yield func([]byte, error) bool) {
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		s, err := p.SpeechSocket(ctx, opts)
		if err != nil {
			yield(nil, err)
			return
		}
		defer s.Close()
		sendErr := make(chan error, 1)
		go func() {
			for t := range texts {
				if err := s.Send(ctx, t); err != nil {
					sendErr <- err
					return
				}
			}
			sendErr <- s.Finish(ctx)
		}()
		for frame, err := range s.Audio(ctx) {
			if err != nil {
				yield(nil, err)
				return
			}
			if !yield(frame, nil) {
				return
			}
		}
		select {
		case err := <-sendErr:
			if err != nil && ctx.Err() == nil {
				yield(nil, err)
			}
		default:
		}
	}
}
