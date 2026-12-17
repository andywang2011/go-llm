package claude

import (
	"context"
	"encoding/json"
	"time"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/anthropics/anthropic-sdk-go"
)

// ModelInfo describes a Claude model.
type ModelInfo struct {
	// ID is the name to put in a request.
	ID          string
	DisplayName string
	CreatedAt   time.Time
	// Lifecycle is "active", "deprecated" or "retired"; DeprecatedAt and
	// RetiresAt are set for models on their way out.
	Lifecycle    string
	DeprecatedAt time.Time
	RetiresAt    time.Time
	// MaxInputTokens is the context window; MaxTokens the output limit.
	MaxInputTokens int64
	MaxTokens      int64
	// Raw is the full entry, including the capabilities (thinking modes,
	// structured outputs, effort levels, image and PDF input, ...).
	Raw json.RawMessage
}

func modelInfo(m *sdk.ModelInfo) ModelInfo {
	return ModelInfo{ID: m.ID, DisplayName: m.DisplayName, CreatedAt: m.CreatedAt, Lifecycle: string(m.Lifecycle),
		DeprecatedAt: m.DeprecatedAt, RetiresAt: m.RetiresAt, MaxInputTokens: m.MaxInputTokens, MaxTokens: m.MaxTokens,
		Raw: json.RawMessage(m.RawJSON())}
}

// Models lists the models available to the account, newest first. lifecycle
// filters by "active", "deprecated" or "retired" (up to three); none lists all.
//
// API reference: https://platform.claude.com/docs/en/api/models-list
func (p *Provider) Models(ctx context.Context, lifecycle ...string) ([]ModelInfo, error) {
	it := p.models.ListAutoPaging(ctx, sdk.ModelListParams{Lifecycle: lifecycle}, p.timed(p.RequestOptions("", nil))...)
	var out []ModelInfo
	for it.Next() {
		m := it.Current()
		out = append(out, modelInfo(&m))
	}
	if err := it.Err(); err != nil {
		return nil, p.wrapErr("", err)
	}
	return out, nil
}

// GetModel returns one model.
//
// API reference: https://platform.claude.com/docs/en/api/models-list
func (p *Provider) GetModel(ctx context.Context, id string) (*ModelInfo, error) {
	m, err := p.models.Get(ctx, id, sdk.ModelGetParams{}, p.timed(p.RequestOptions(id, nil))...)
	if err != nil {
		return nil, p.wrapErr(id, err)
	}
	info := modelInfo(m)
	return &info, nil
}

// ListFiles returns the uploaded files, newest first.
//
// API reference: https://platform.claude.com/docs/en/api/files-list
func (p *Provider) ListFiles(ctx context.Context) ([]*llm.File, error) {
	it := p.files.ListAutoPaging(ctx, sdk.FileListParams{}, p.timed(p.RequestOptions("", nil))...)
	var out []*llm.File
	for it.Next() {
		f := it.Current()
		out = append(out, p.file(&f))
	}
	if err := it.Err(); err != nil {
		return nil, p.wrapErr("", err)
	}
	return out, nil
}

// ListBatches returns the message batches of the workspace, newest first.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/batch-processing
func (p *Provider) ListBatches(ctx context.Context, model string) ([]*llm.Batch, error) {
	it := p.batches.ListAutoPaging(ctx, sdk.MessageBatchListParams{}, p.timed(p.RequestOptions(model, nil))...)
	var out []*llm.Batch
	for it.Next() {
		b := it.Current()
		out = append(out, p.batch(model, &b))
	}
	if err := it.Err(); err != nil {
		return nil, p.wrapErr(model, err)
	}
	return out, nil
}

// DeleteBatch deletes a finished batch and its results. Cancel a running
// batch first.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/batch-processing
func (p *Provider) DeleteBatch(ctx context.Context, ref llm.BatchRef) error {
	_, err := p.batches.Delete(ctx, ref.ID, sdk.MessageBatchDeleteParams{}, p.timed(p.RequestOptions(ref.Model, nil))...)
	return p.wrapErr(ref.Model, err)
}
