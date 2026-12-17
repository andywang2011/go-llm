package openaicompat

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"time"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/shared"
)

// batchChatURL is the per-line endpoint of a chat batch. OpenAI and
// DashScope both expect the OpenAI path here, whatever the base URL.
const batchChatURL = "/v1/chat/completions"

// batchLine is one line of the batch input file.
type batchLine struct {
	CustomID string                      `json:"custom_id"`
	Method   string                      `json:"method"`
	URL      string                      `json:"url"`
	Body     sdk.ChatCompletionNewParams `json:"body"`
}

// CreateBatch implements llm.BatchProvider: it writes the requests as JSONL,
// uploads the file with purpose "batch" and creates the batch. When batch
// creation fails the uploaded file is deleted.
//
// API reference: https://platform.openai.com/docs/api-reference/batch/create
func (p *Provider) CreateBatch(ctx context.Context, req llm.BatchCreateReq) (*llm.Batch, error) {
	window := "24h"
	if req.Window > 0 {
		if req.Window%time.Hour != 0 {
			return nil, llm.InvalidRequest("Window must be whole hours, got %s", req.Window)
		}
		window = fmt.Sprintf("%dh", int(req.Window.Hours()))
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	for i, it := range req.Items {
		chat := it.Chat
		chat.Model = req.Model
		params, err := p.chatParams(chat, false)
		if err != nil {
			return nil, fmt.Errorf("Items[%d]: %w", i, err)
		}
		if err := enc.Encode(batchLine{CustomID: it.CustomID, Method: "POST", URL: batchChatURL, Body: params}); err != nil {
			return nil, fmt.Errorf("Items[%d]: encode: %w", i, err)
		}
	}
	opts := p.RequestOptions(req.Model, req.Header)
	f, err := p.files.New(ctx, sdk.FileNewParams{
		File:    sdk.File(&buf, "batch.jsonl", "application/jsonl"),
		Purpose: sdk.FilePurposeBatch,
	}, opts...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	b, err := p.batches.New(ctx, sdk.BatchNewParams{
		InputFileID:      f.ID,
		Endpoint:         sdk.BatchNewParamsEndpointV1ChatCompletions,
		CompletionWindow: sdk.BatchNewParamsCompletionWindow(window),
		Metadata:         shared.Metadata(req.Metadata),
	}, p.timed(opts)...)
	if err != nil {
		cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		defer cancel()
		_, _ = p.files.Delete(cleanup, f.ID, opts...)
		return nil, p.wrapErr(req.Model, err)
	}
	return p.batch(req.Model, b), nil
}

// GetBatch implements llm.BatchProvider.
//
// API reference: https://platform.openai.com/docs/api-reference/batch/retrieve
func (p *Provider) GetBatch(ctx context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	b, err := p.batches.Get(ctx, ref.ID, p.timed(p.RequestOptions(ref.Model, nil))...)
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return p.batch(ref.Model, b), nil
}

// CancelBatch implements llm.BatchProvider.
//
// API reference: https://platform.openai.com/docs/api-reference/batch/cancel
func (p *Provider) CancelBatch(ctx context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	b, err := p.batches.Cancel(ctx, ref.ID, p.timed(p.RequestOptions(ref.Model, nil))...)
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return p.batch(ref.Model, b), nil
}

// BatchResults implements llm.BatchProvider: it streams the output file,
// then the error file.
//
// API reference: https://platform.openai.com/docs/api-reference/batch/retrieve
func (p *Provider) BatchResults(ctx context.Context, ref llm.BatchRef) iter.Seq2[*llm.BatchResult, error] {
	return func(yield func(*llm.BatchResult, error) bool) {
		opts := p.RequestOptions(ref.Model, nil)
		b, err := p.batches.Get(ctx, ref.ID, p.timed(opts)...)
		if err != nil {
			yield(nil, p.wrapErr(ref.Model, err))
			return
		}
		if b.OutputFileID == "" && b.ErrorFileID == "" {
			yield(nil, fmt.Errorf("llm: batch %s has no results yet (status %s)", ref.ID, b.Status))
			return
		}
		for _, fid := range []string{b.OutputFileID, b.ErrorFileID} {
			if fid == "" {
				continue
			}
			r, err := p.files.Content(ctx, fid, opts...)
			if err != nil {
				yield(nil, p.wrapErr(ref.Model, err))
				return
			}
			ok := p.readResults(r.Body, ref.Model, yield)
			_ = r.Body.Close()
			if !ok {
				return
			}
		}
	}
}

// batchOutLine is one line of a batch output or error file.
type batchOutLine struct {
	CustomID string `json:"custom_id"`
	Response *struct {
		StatusCode int             `json:"status_code"`
		RequestID  string          `json:"request_id"`
		Body       json.RawMessage `json:"body"`
	} `json:"response"`
	Error *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

// readResults parses JSONL from body and yields results; false means stop.
func (p *Provider) readResults(body io.Reader, model string, yield func(*llm.BatchResult, error) bool) bool {
	br := bufio.NewReaderSize(body, 1<<20)
	for {
		line, err := br.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			res, perr := p.parseResultLine(line, model)
			if perr != nil {
				return yield(nil, perr)
			}
			if !yield(res, nil) {
				return false
			}
		}
		if errors.Is(err, io.EOF) {
			return true
		}
		if err != nil {
			return yield(nil, err)
		}
	}
}

func (p *Provider) parseResultLine(line []byte, model string) (*llm.BatchResult, error) {
	var l batchOutLine
	if err := json.Unmarshal(line, &l); err != nil {
		return nil, fmt.Errorf("llm: malformed batch result line: %w", err)
	}
	res := &llm.BatchResult{CustomID: l.CustomID}
	if r := l.Response; r != nil && r.StatusCode == 200 {
		var c sdk.ChatCompletion
		if err := json.Unmarshal(r.Body, &c); err != nil {
			return nil, fmt.Errorf("llm: batch result %s: %w", l.CustomID, err)
		}
		res.Resp = p.chatResp(&c)
		return res, nil
	}
	e := &llm.Error{Provider: p.cfg.Name, Model: model}
	if r := l.Response; r != nil {
		e.StatusCode, e.RequestID = r.StatusCode, r.RequestID
		var body struct {
			Error struct {
				Code    any    `json:"code"`
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal(r.Body, &body) == nil {
			if body.Error.Code != nil {
				e.Code = fmt.Sprint(body.Error.Code)
			}
			e.Type, e.Message = body.Error.Type, body.Error.Message
		}
	}
	if l.Error != nil {
		if e.Code == "" {
			e.Code = l.Error.Code
		}
		if e.Message == "" {
			e.Message = l.Error.Message
		}
	}
	if e.Message == "" {
		e.Message = "batch request failed"
	}
	res.Err = e
	return res, nil
}

func (p *Provider) batch(model string, b *sdk.Batch) *llm.Batch {
	out := &llm.Batch{
		ID:        b.ID,
		Model:     model,
		Provider:  p.cfg.Name,
		Status:    llm.BatchStatus(b.Status),
		RawStatus: string(b.Status),
		Total:     b.RequestCounts.Total,
		Completed: b.RequestCounts.Completed,
		Failed:    b.RequestCounts.Failed,
		Metadata:  b.Metadata,
	}
	for _, e := range b.Errors.Data {
		msg := e.Message
		if e.Code != "" {
			msg = e.Code + ": " + msg
		}
		if e.Line > 0 {
			msg = fmt.Sprintf("line %d: %s", e.Line, msg)
		}
		out.Errors = append(out.Errors, msg)
	}
	out.CreatedAt = unix(b.CreatedAt)
	out.CompletedAt = unix(b.CompletedAt)
	out.ExpiresAt = unix(b.ExpiresAt)
	return out
}

func unix(s int64) time.Time {
	if s <= 0 {
		return time.Time{}
	}
	return time.Unix(s, 0)
}
