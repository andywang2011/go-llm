package llm

import (
	"context"
	"iter"
	"net/http"
	"time"
)

// BatchItem is one request of a batch.
type BatchItem struct {
	// CustomID is the caller's key for matching results; unique within the batch.
	CustomID string
	// Chat is the request. Its Model and Provider are ignored: a batch runs
	// on BatchCreateReq.Model.
	Chat ChatReq
}

// BatchCreateReq submits chat requests for asynchronous processing, typically
// at half price with a completion window of hours.
type BatchCreateReq struct {
	// Model is the model or alias for every item, and the routing key. Required.
	Model    string
	Provider string
	Items    []BatchItem
	// Window is the completion window; 0 means 24h. Vendors accept only
	// some values (OpenAI: 24h).
	Window time.Duration
	// Metadata is stored with the batch where the vendor supports it.
	Metadata map[string]string
	Header   http.Header
}

// BatchStatus is the normalised batch status.
type BatchStatus string

// Batch statuses (OpenAI's names; other vendors are mapped onto them).
const (
	BatchValidating BatchStatus = "validating"
	BatchInProgress BatchStatus = "in_progress"
	BatchFinalizing BatchStatus = "finalizing"
	BatchCompleted  BatchStatus = "completed"
	BatchFailed     BatchStatus = "failed"
	BatchExpired    BatchStatus = "expired"
	BatchCancelling BatchStatus = "cancelling"
	BatchCancelled  BatchStatus = "cancelled"
)

// Done reports whether s is terminal. Results can be read for completed,
// expired and cancelled batches (partial for the last two).
func (s BatchStatus) Done() bool {
	switch s {
	case BatchCompleted, BatchFailed, BatchExpired, BatchCancelled:
		return true
	}
	return false
}

// BatchRef identifies a batch. Model routes the call (a gateway may need it
// on every request), so store it alongside ID.
type BatchRef struct {
	Model    string
	Provider string
	ID       string
}

// Batch is the state of a batch job.
type Batch struct {
	ID        string
	Model     string
	Provider  string
	Status    BatchStatus
	RawStatus string
	// Total, Completed and Failed count requests, when the vendor reports them.
	Total     int64
	Completed int64
	Failed    int64
	// Errors are batch-level errors (for example input validation failures).
	Errors      []string
	CreatedAt   time.Time
	CompletedAt time.Time
	ExpiresAt   time.Time
	Metadata    map[string]string
}

// Ref returns the reference used to poll b.
func (b *Batch) Ref() BatchRef { return BatchRef{Model: b.Model, Provider: b.Provider, ID: b.ID} }

// BatchResult is the outcome of one batch item.
type BatchResult struct {
	CustomID string
	// Resp is set when the item succeeded.
	Resp *ChatResp
	// Err is set when the item failed.
	Err *Error
}

func validateBatch(req *BatchCreateReq) error {
	if req.Model == "" {
		return InvalidRequest("Model is required")
	}
	if len(req.Items) == 0 {
		return InvalidRequest("Items is empty")
	}
	seen := make(map[string]bool, len(req.Items))
	for i := range req.Items {
		it := &req.Items[i]
		if it.CustomID == "" {
			return InvalidRequest("Items[%d]: CustomID is required", i)
		}
		if seen[it.CustomID] {
			return InvalidRequest("Items[%d]: duplicate CustomID %q", i, it.CustomID)
		}
		seen[it.CustomID] = true
		if len(it.Chat.Messages) == 0 {
			return InvalidRequest("Items[%d]: Messages is empty", i)
		}
	}
	return nil
}

// DefaultBatchPollInterval is used by [Client.WaitBatch] when interval is 0.
const DefaultBatchPollInterval = 30 * time.Second

// CreateBatch implements [Client]. It is not retried except on 429, so a
// timeout cannot create a duplicate batch.
func (c *client) CreateBatch(ctx context.Context, req BatchCreateReq) (*Batch, error) {
	if err := validateBatch(&req); err != nil {
		return nil, err
	}
	return invoke(ctx, c, OpBatchCreate, req.Model, req.Provider, CapBatch, retryThrottled,
		func(p Provider, model string) (*Batch, error) {
			r := req
			r.Model = model
			r.Items = make([]BatchItem, len(req.Items))
			for i, it := range req.Items {
				r.Items[i] = BatchItem{CustomID: it.CustomID, Chat: c.portable(it.Chat, req.Model, req.Provider, p)}
			}
			b, err := p.(BatchProvider).CreateBatch(ctx, r)
			if err != nil {
				return nil, err
			}
			fillBatch(b, p.Name(), model)
			return b, nil
		}, nil)
}

// GetBatch implements [Client].
func (c *client) GetBatch(ctx context.Context, ref BatchRef) (*Batch, error) {
	return c.batchCall(ctx, OpBatchGet, ref, retryAll, func(p BatchProvider, r BatchRef) (*Batch, error) {
		return p.GetBatch(ctx, r)
	})
}

// CancelBatch implements [Client].
func (c *client) CancelBatch(ctx context.Context, ref BatchRef) (*Batch, error) {
	return c.batchCall(ctx, OpBatchCancel, ref, retryAll, func(p BatchProvider, r BatchRef) (*Batch, error) {
		return p.CancelBatch(ctx, r)
	})
}

func (c *client) batchCall(ctx context.Context, op Op, ref BatchRef, policy retryPolicy,
	fn func(BatchProvider, BatchRef) (*Batch, error)) (*Batch, error) {
	if ref.ID == "" {
		return nil, InvalidRequest("batch ID is required")
	}
	return invoke(ctx, c, op, ref.Model, ref.Provider, CapBatch, policy,
		func(p Provider, model string) (*Batch, error) {
			r := ref
			r.Model = model
			b, err := fn(p.(BatchProvider), r)
			if err != nil {
				return nil, err
			}
			fillBatch(b, p.Name(), model)
			return b, nil
		}, nil)
}

// WaitBatch implements [Client]. Transient errors while polling are retried
// by GetBatch; a persistent error ends the wait.
func (c *client) WaitBatch(ctx context.Context, ref BatchRef, interval time.Duration) (*Batch, error) {
	if interval <= 0 {
		interval = DefaultBatchPollInterval
	}
	for {
		b, err := c.GetBatch(ctx, ref)
		if err != nil {
			return nil, err
		}
		if b.Status.Done() {
			return b, nil
		}
		if err := sleep(ctx, interval); err != nil {
			return b, err
		}
	}
}

// BatchResults implements [Client].
func (c *client) BatchResults(ctx context.Context, ref BatchRef) iter.Seq2[*BatchResult, error] {
	return func(yield func(*BatchResult, error) bool) {
		if ref.ID == "" {
			yield(nil, InvalidRequest("batch ID is required"))
			return
		}
		info := CallInfo{Op: OpBatchResults, Start: time.Now(), Attempts: 1}
		p, model, err := c.route(ref.Model, ref.Provider, CapBatch)
		info.Model = model
		defer func() { c.observe(ctx, info) }()
		if err != nil {
			info.Err = err
			yield(nil, err)
			return
		}
		info.Provider = p.Name()
		r := ref
		r.Model = model
		for res, err := range p.(BatchProvider).BatchResults(ctx, r) {
			if err != nil {
				info.Err = err
				yield(nil, err)
				return
			}
			if res.Resp != nil {
				if res.Resp.Provider == "" {
					res.Resp.Provider = p.Name()
				}
				info.Usage = info.Usage.Add(res.Resp.Usage)
			}
			if !yield(res, nil) {
				return
			}
		}
	}
}

func fillBatch(b *Batch, provider, model string) {
	if b.Provider == "" {
		b.Provider = provider
	}
	if b.Model == "" {
		b.Model = model
	}
}
