package qwen

import (
	"context"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// Batch endpoints accepted by [BatchFileReq.Endpoint].
const (
	BatchChat       = "/v1/chat/completions"
	BatchEmbeddings = "/v1/embeddings"
	// BatchTest is the free test endpoint: batch-test-model, at most 100 lines.
	BatchTest = "/v1/chat/ds-test"
)

// BatchInfo is a batch with the ids of its result files, which the shared
// llm.Batch does not carry. Download them with [Provider.FileContent].
type BatchInfo struct {
	*llm.Batch
	Endpoint     string
	InputFileID  string
	OutputFileID string
	ErrorFileID  string
}

// BatchFileReq creates a batch from a JSONL file that is already uploaded with
// purpose "batch". Use it for embedding batches and for hand-built chat files;
// [Provider.CreateBatch] builds a chat file from requests.
type BatchFileReq struct {
	InputFileID string
	// Endpoint is BatchChat, BatchEmbeddings or BatchTest; it must match the
	// url of every line.
	Endpoint string
	// Window is the completion window in whole hours, 24h to 336h; zero means 24h.
	Window time.Duration
	// Name, Description and CallbackURL are stored as ds_name, ds_description
	// and ds_batch_finish_callback (a POST is sent when the batch ends).
	Name, Description, CallbackURL string
	Header                         http.Header
}

type batchWire struct {
	ID               string `json:"id"`
	Endpoint         string `json:"endpoint"`
	InputFileID      string `json:"input_file_id"`
	OutputFileID     string `json:"output_file_id"`
	ErrorFileID      string `json:"error_file_id"`
	Status           string `json:"status"`
	CreatedAt        int64  `json:"created_at"`
	CompletedAt      int64  `json:"completed_at"`
	ExpiresAt        int64  `json:"expires_at"`
	CompletionWindow string `json:"completion_window"`
	Errors           struct {
		Data []struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"data"`
	} `json:"errors"`
	RequestCounts struct {
		Total, Completed, Failed int64
	} `json:"request_counts"`
	Metadata map[string]string `json:"metadata"`
}

func (p *Provider) batchInfo(w *batchWire) *BatchInfo {
	b := &llm.Batch{ID: w.ID, Provider: p.Name(), Status: llm.BatchStatus(w.Status), RawStatus: w.Status,
		Total: w.RequestCounts.Total, Completed: w.RequestCounts.Completed, Failed: w.RequestCounts.Failed, Metadata: w.Metadata}
	for _, e := range w.Errors.Data {
		b.Errors = append(b.Errors, e.Code+": "+e.Message)
	}
	if w.CreatedAt > 0 {
		b.CreatedAt = time.Unix(w.CreatedAt, 0)
	}
	if w.CompletedAt > 0 {
		b.CompletedAt = time.Unix(w.CompletedAt, 0)
	}
	if w.ExpiresAt > 0 {
		b.ExpiresAt = time.Unix(w.ExpiresAt, 0)
	}
	return &BatchInfo{Batch: b, Endpoint: w.Endpoint, InputFileID: w.InputFileID, OutputFileID: w.OutputFileID, ErrorFileID: w.ErrorFileID}
}

// CreateBatchFromFile creates a batch from an uploaded JSONL file.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/platform-api/batch/create-batch
func (p *Provider) CreateBatchFromFile(ctx context.Context, req BatchFileReq) (*BatchInfo, error) {
	if req.InputFileID == "" {
		return nil, llm.InvalidRequest("qwen: a batch needs InputFileID")
	}
	switch req.Endpoint {
	case BatchChat, BatchEmbeddings, BatchTest:
	default:
		return nil, llm.InvalidRequest("qwen: batch endpoint must be BatchChat, BatchEmbeddings or BatchTest, got %q", req.Endpoint)
	}
	window := "24h"
	if req.Window > 0 {
		if req.Window%time.Hour != 0 {
			return nil, llm.InvalidRequest("Window must be whole hours, got %s", req.Window)
		}
		window = strconv.Itoa(int(req.Window.Hours())) + "h"
	}
	body := map[string]any{"input_file_id": req.InputFileID, "endpoint": req.Endpoint, "completion_window": window}
	meta := map[string]string{}
	if req.Name != "" {
		meta["ds_name"] = req.Name
	}
	if req.Description != "" {
		meta["ds_description"] = req.Description
	}
	if req.CallbackURL != "" {
		meta["ds_batch_finish_callback"] = req.CallbackURL
	}
	if len(meta) > 0 {
		body["metadata"] = meta
	}
	var w batchWire
	if err := p.compatJSON(ctx, http.MethodPost, "/batches", "", req.Header, body, &w); err != nil {
		return nil, err
	}
	return p.batchInfo(&w), nil
}

// GetBatchInfo retrieves a batch together with its result file ids.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/platform-api/batch/retrieve-batch
func (p *Provider) GetBatchInfo(ctx context.Context, id string) (*BatchInfo, error) {
	var w batchWire
	if err := p.compatJSON(ctx, http.MethodGet, "/batches/"+url.PathEscape(id), "", nil, nil, &w); err != nil {
		return nil, err
	}
	return p.batchInfo(&w), nil
}

// BatchListReq filters [Provider.ListBatches]; only the last 30 days are listed.
type BatchListReq struct {
	// After is the id of the last batch of the previous page.
	After string
	// Limit is 1 to 100 (default 20).
	Limit int
	// Name matches ds_name loosely.
	Name string
	// InputFileIDs (at most 20) and Statuses narrow the list.
	InputFileIDs []string
	Statuses     []llm.BatchStatus
	// CreatedAfter and CreatedBefore bound the creation time.
	CreatedAfter, CreatedBefore time.Time
}

// BatchPage is one page of batches.
type BatchPage struct {
	Batches []*BatchInfo
	// HasMore is true when another page follows; pass LastID as After.
	HasMore bool
	LastID  string
}

// ListBatches lists batches, newest first.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/platform-api/batch/list-batches
func (p *Provider) ListBatches(ctx context.Context, req BatchListReq) (*BatchPage, error) {
	q := url.Values{}
	if req.After != "" {
		q.Set("after", req.After)
	}
	if req.Limit > 0 {
		q.Set("limit", strconv.Itoa(req.Limit))
	}
	if req.Name != "" {
		q.Set("ds_name", req.Name)
	}
	if len(req.InputFileIDs) > 0 {
		q.Set("input_file_ids", strings.Join(req.InputFileIDs, ","))
	}
	if len(req.Statuses) > 0 {
		ss := make([]string, len(req.Statuses))
		for i, s := range req.Statuses {
			ss[i] = string(s)
		}
		q.Set("status", strings.Join(ss, ","))
	}
	const layout = "20060102150405"
	if !req.CreatedAfter.IsZero() {
		q.Set("create_after", req.CreatedAfter.Format(layout))
	}
	if !req.CreatedBefore.IsZero() {
		q.Set("create_before", req.CreatedBefore.Format(layout))
	}
	var out struct {
		Data    []batchWire `json:"data"`
		HasMore bool        `json:"has_more"`
		LastID  string      `json:"last_id"`
	}
	if err := p.compatJSON(ctx, http.MethodGet, "/batches?"+q.Encode(), "", nil, nil, &out); err != nil {
		return nil, err
	}
	page := &BatchPage{HasMore: out.HasMore, LastID: out.LastID}
	for i := range out.Data {
		page.Batches = append(page.Batches, p.batchInfo(&out.Data[i]))
	}
	return page, nil
}

// FileListReq filters [Provider.ListFiles].
type FileListReq struct {
	After string
	// Limit is 1 to 2000 (default 2000).
	Limit   int
	Purpose llm.FilePurpose
	// CreatedAfter and CreatedBefore bound the creation time.
	CreatedAfter, CreatedBefore time.Time
}

// FilePage is one page of files.
type FilePage struct {
	Files   []*llm.File
	HasMore bool
}

// ListFiles lists uploaded files.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/platform-api/file/list-files
func (p *Provider) ListFiles(ctx context.Context, req FileListReq) (*FilePage, error) {
	q := url.Values{}
	if req.After != "" {
		q.Set("after", req.After)
	}
	if req.Limit > 0 {
		q.Set("limit", strconv.Itoa(req.Limit))
	}
	if req.Purpose != "" {
		q.Set("purpose", string(req.Purpose))
	}
	const layout = "20060102150405"
	if !req.CreatedAfter.IsZero() {
		q.Set("create_after", req.CreatedAfter.Format(layout))
	}
	if !req.CreatedBefore.IsZero() {
		q.Set("create_before", req.CreatedBefore.Format(layout))
	}
	var out struct {
		Data []struct {
			ID        string `json:"id"`
			Bytes     int64  `json:"bytes"`
			CreatedAt int64  `json:"created_at"`
			Filename  string `json:"filename"`
			Purpose   string `json:"purpose"`
			Status    string `json:"status"`
		} `json:"data"`
		HasMore bool `json:"has_more"`
	}
	if err := p.compatJSON(ctx, http.MethodGet, "/files?"+q.Encode(), "", nil, nil, &out); err != nil {
		return nil, err
	}
	page := &FilePage{HasMore: out.HasMore}
	for _, f := range out.Data {
		file := &llm.File{ID: f.ID, Provider: p.Name(), Filename: f.Filename, Bytes: f.Bytes, Purpose: llm.FilePurpose(f.Purpose), Status: f.Status}
		if f.CreatedAt > 0 {
			file.CreatedAt = time.Unix(f.CreatedAt, 0)
		}
		page.Files = append(page.Files, file)
	}
	return page, nil
}
