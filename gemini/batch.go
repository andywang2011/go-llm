package gemini

import (
	"context"
	"fmt"
	"iter"
	"strconv"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

// customIDKey is the request metadata key that carries llm.BatchItem.CustomID.
const customIDKey = "custom_id"

// CreateBatch implements llm.BatchProvider with inline requests. The batch
// ID is the job name ("batches/abc"). Item Extra and Header are not
// supported in batches.
//
// API reference: https://ai.google.dev/gemini-api/docs/batch-api
func (p *Provider) CreateBatch(ctx context.Context, req llm.BatchCreateReq) (*llm.Batch, error) {
	inlined := make([]*genai.InlinedRequest, 0, len(req.Items))
	for i, it := range req.Items {
		if len(it.Chat.Extra) > 0 {
			return nil, llm.InvalidRequest("Items[%d]: Extra is not supported in Gemini batches", i)
		}
		chat := it.Chat
		chat.Model = req.Model
		contents, cfg, err := p.chatRequest(chat)
		if err != nil {
			return nil, fmt.Errorf("Items[%d]: %w", i, err)
		}
		inlined = append(inlined, &genai.InlinedRequest{
			Contents: contents,
			Config:   cfg,
			Metadata: map[string]string{customIDKey: it.CustomID},
		})
	}
	name := req.Metadata["display_name"]
	if name == "" {
		name = "go-llm batch"
	}
	job, err := p.client.Batches.Create(ctx, req.Model, &genai.BatchJobSource{InlinedRequests: inlined},
		&genai.CreateBatchJobConfig{DisplayName: name, HTTPOptions: p.httpOptions(req.Model, req.Header, false, nil)})
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	b := p.batch(req.Model, job)
	b.Total = int64(len(req.Items))
	b.Metadata = req.Metadata
	return b, nil
}

// GetBatch implements llm.BatchProvider.
//
// API reference: https://ai.google.dev/gemini-api/docs/batch-api
func (p *Provider) GetBatch(ctx context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	job, err := p.client.Batches.Get(ctx, ref.ID, &genai.GetBatchJobConfig{HTTPOptions: p.httpOptions(ref.Model, nil, true, nil)})
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return p.batch(ref.Model, job), nil
}

// CancelBatch implements llm.BatchProvider.
//
// API reference: https://ai.google.dev/gemini-api/docs/batch-api
func (p *Provider) CancelBatch(ctx context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	err := p.client.Batches.Cancel(ctx, ref.ID, &genai.CancelBatchJobConfig{HTTPOptions: p.httpOptions(ref.Model, nil, true, nil)})
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return p.GetBatch(ctx, ref)
}

// BatchResults implements llm.BatchProvider for inline results.
//
// API reference: https://ai.google.dev/gemini-api/docs/batch-api
func (p *Provider) BatchResults(ctx context.Context, ref llm.BatchRef) iter.Seq2[*llm.BatchResult, error] {
	return func(yield func(*llm.BatchResult, error) bool) {
		job, err := p.client.Batches.Get(ctx, ref.ID, &genai.GetBatchJobConfig{HTTPOptions: p.httpOptions(ref.Model, nil, true, nil)})
		if err != nil {
			yield(nil, p.wrapErr(ref.Model, err))
			return
		}
		if job.Dest == nil {
			yield(nil, fmt.Errorf("llm: batch %s has no results yet (state %s)", ref.ID, job.State))
			return
		}
		if len(job.Dest.InlinedResponses) == 0 && job.Dest.FileName != "" {
			yield(nil, llm.Unsupported(p.cfg.Name, "file-based batch output"))
			return
		}
		for i, r := range job.Dest.InlinedResponses {
			if !yield(p.result(ref.Model, i, r), nil) {
				return
			}
		}
	}
}

func (p *Provider) result(model string, i int, r *genai.InlinedResponse) *llm.BatchResult {
	res := &llm.BatchResult{CustomID: r.Metadata[customIDKey]}
	if res.CustomID == "" {
		res.CustomID = strconv.Itoa(i)
	}
	if r.Error != nil {
		e := &llm.Error{Provider: p.cfg.Name, Model: model, Message: r.Error.Message}
		if r.Error.Code != nil {
			e.Code = strconv.Itoa(int(*r.Error.Code))
		}
		res.Err = e
		return res
	}
	if r.Response == nil {
		res.Err = &llm.Error{Provider: p.cfg.Name, Model: model, Message: "empty batch response"}
		return res
	}
	res.Resp = p.chatResp(model, r.Response)
	return res
}

func (p *Provider) batch(model string, job *genai.BatchJob) *llm.Batch {
	b := &llm.Batch{
		ID:          job.Name,
		Model:       model,
		Provider:    p.cfg.Name,
		Status:      batchStatus(job.State),
		RawStatus:   string(job.State),
		CreatedAt:   job.CreateTime,
		CompletedAt: job.EndTime,
	}
	if job.Error != nil && job.Error.Message != "" {
		b.Errors = append(b.Errors, job.Error.Message)
	}
	if job.Dest != nil {
		for _, r := range job.Dest.InlinedResponses {
			if r.Error != nil {
				b.Failed++
			} else {
				b.Completed++
			}
		}
		b.Total = b.Completed + b.Failed
	}
	return b
}

func batchStatus(s genai.JobState) llm.BatchStatus {
	switch s {
	case genai.JobStateQueued, genai.JobStatePending, genai.JobStateUnspecified, "":
		return llm.BatchValidating
	case genai.JobStateRunning, genai.JobStateUpdating, genai.JobStatePaused:
		return llm.BatchInProgress
	case genai.JobStateSucceeded, genai.JobStatePartiallySucceeded:
		return llm.BatchCompleted
	case genai.JobStateFailed:
		return llm.BatchFailed
	case genai.JobStateCancelling:
		return llm.BatchCancelling
	case genai.JobStateCancelled:
		return llm.BatchCancelled
	case genai.JobStateExpired:
		return llm.BatchExpired
	}
	return llm.BatchInProgress
}
