package claude

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/packages/param"
)

// CreateBatch implements llm.BatchProvider with the Message Batches API: up
// to 100000 requests or 256 MB per batch, results within 24 hours at half
// price. Window and Metadata are not supported and ignored.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/batch-processing
func (p *Provider) CreateBatch(ctx context.Context, req llm.BatchCreateReq) (*llm.Batch, error) {
	requests := make([]any, 0, len(req.Items))
	for i, it := range req.Items {
		chat := it.Chat
		chat.Model = req.Model
		body, err := p.body(chat)
		if err != nil {
			return nil, fmt.Errorf("Items[%d]: %w", i, err)
		}
		requests = append(requests, map[string]any{"custom_id": it.CustomID, "params": body})
	}
	b, err := p.batches.New(ctx, param.Override[sdk.MessageBatchNewParams](map[string]any{"requests": requests}),
		p.timed(p.RequestOptions(req.Model, req.Header))...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	return p.batch(req.Model, b), nil
}

// GetBatch implements llm.BatchProvider.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/batch-processing
func (p *Provider) GetBatch(ctx context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	b, err := p.batches.Get(ctx, ref.ID, sdk.MessageBatchGetParams{}, p.timed(p.RequestOptions(ref.Model, nil))...)
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return p.batch(ref.Model, b), nil
}

// CancelBatch implements llm.BatchProvider.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/batch-processing
func (p *Provider) CancelBatch(ctx context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	b, err := p.batches.Cancel(ctx, ref.ID, sdk.MessageBatchCancelParams{}, p.timed(p.RequestOptions(ref.Model, nil))...)
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return p.batch(ref.Model, b), nil
}

// BatchResults implements llm.BatchProvider. Results are not in request
// order; match them by CustomID. Canceled and expired requests are reported
// as errors.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/batch-processing
func (p *Provider) BatchResults(ctx context.Context, ref llm.BatchRef) iter.Seq2[*llm.BatchResult, error] {
	return func(yield func(*llm.BatchResult, error) bool) {
		stream := p.batches.ResultsStreaming(ctx, ref.ID, sdk.MessageBatchResultsParams{}, p.RequestOptions(ref.Model, nil)...)
		defer stream.Close()
		for stream.Next() {
			line := stream.Current()
			res := &llm.BatchResult{CustomID: line.CustomID}
			switch line.Result.Type {
			case "succeeded":
				msg := line.Result.Message
				res.Resp = p.chatResp(&msg)
			default:
				res.Err = p.resultError(ref.Model, line.Result.Type, line.Result.RawJSON())
			}
			if !yield(res, nil) {
				return
			}
		}
		if err := stream.Err(); err != nil {
			yield(nil, p.wrapErr(ref.Model, err))
		}
	}
}

func (p *Provider) resultError(model, typ, raw string) *llm.Error {
	e := &llm.Error{Provider: p.cfg.Name, Model: model, Type: typ, Code: typ, Message: "batch request " + typ}
	var body struct {
		Error struct {
			Type  string `json:"type"`
			Error struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		} `json:"error"`
	}
	if typ == "errored" && json.Unmarshal([]byte(raw), &body) == nil && body.Error.Error.Message != "" {
		e.Type, e.Code, e.Message = body.Error.Error.Type, body.Error.Error.Type, body.Error.Error.Message
		switch e.Type {
		case "invalid_request_error":
			e.StatusCode = 400
		case "authentication_error":
			e.StatusCode = 401
		case "rate_limit_error":
			e.StatusCode = 429
		default:
			e.StatusCode = 500
		}
	}
	return e
}

func (p *Provider) batch(model string, b *sdk.MessageBatch) *llm.Batch {
	out := &llm.Batch{
		ID:          b.ID,
		Model:       model,
		Provider:    p.cfg.Name,
		RawStatus:   string(b.ProcessingStatus),
		Total:       b.RequestCounts.Processing + b.RequestCounts.Succeeded + b.RequestCounts.Errored + b.RequestCounts.Canceled + b.RequestCounts.Expired,
		Completed:   b.RequestCounts.Succeeded,
		Failed:      b.RequestCounts.Errored + b.RequestCounts.Expired,
		CreatedAt:   b.CreatedAt,
		CompletedAt: b.EndedAt,
		ExpiresAt:   b.ExpiresAt,
	}
	switch b.ProcessingStatus {
	case "in_progress":
		out.Status = llm.BatchInProgress
	case "canceling":
		out.Status = llm.BatchCancelling
	case "ended":
		out.Status = llm.BatchCompleted
		if !b.CancelInitiatedAt.IsZero() && b.RequestCounts.Succeeded == 0 {
			out.Status = llm.BatchCancelled
		}
	default:
		out.Status = llm.BatchInProgress
	}
	return out
}
