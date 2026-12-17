package qwen

import (
	"context"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// The file methods share the OpenAI-compatible engine's wire handling; they are
// declared here so the documentation of each qwen endpoint sits in one place.
// Files uploaded with purpose llm.PurposeFileExtract (documents and images, up
// to 150 MB) are read by qwen-long and the document models through
// llm.FileRefPart; llm.PurposeBatch files (JSONL, up to 500 MB) feed batches.
// An account holds 10,000 files and 100 GB; files do not expire.

// UploadFile implements llm.FileProvider. A file is usable once its Status is
// "processed", although document parsing may still be running: retry on the
// "File parsing in progress" error.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/platform-api/file/upload-file
func (p *Provider) UploadFile(ctx context.Context, req llm.FileUploadReq) (*llm.File, error) {
	return p.Provider.UploadFile(ctx, req)
}

// GetFile implements llm.FileProvider.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/platform-api/file/retrieve-file
func (p *Provider) GetFile(ctx context.Context, ref llm.FileRef) (*llm.File, error) {
	return p.Provider.GetFile(ctx, ref)
}

// DeleteFile implements llm.FileProvider.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/platform-api/file/delete-file
func (p *Provider) DeleteFile(ctx context.Context, ref llm.FileRef) error {
	return p.Provider.DeleteFile(ctx, ref)
}

// FileContent implements llm.FileProvider; it downloads batch result files
// (see [BatchInfo.OutputFileID]).
//
// API reference: https://platform.qianwenai.com/docs/openapi-batch.json
func (p *Provider) FileContent(ctx context.Context, ref llm.FileRef) (io.ReadCloser, error) {
	return p.Provider.FileContent(ctx, ref)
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
