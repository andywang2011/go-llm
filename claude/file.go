package claude

import (
	"context"
	"io"
	"time"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/anthropics/anthropic-sdk-go"
)

// UploadFile implements llm.FileProvider with the Files API. Upload once and
// reference the file in later requests with llm.FileRefPart (images and PDFs).
// Purpose is ignored: Anthropic files have none. Only files created by the API
// can be downloaded.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/files
func (p *Provider) UploadFile(ctx context.Context, req llm.FileUploadReq) (*llm.File, error) {
	if req.Reader == nil {
		return nil, llm.InvalidRequest("claude: Reader is required")
	}
	name := req.Filename
	if name == "" {
		name = "upload.bin"
	}
	mime := req.MIMEType
	if mime == "" {
		mime = "application/octet-stream"
	}
	f, err := p.files.Upload(ctx, sdk.FileUploadParams{File: sdk.File(req.Reader, name, mime)},
		p.timed(p.RequestOptions(req.Model, req.Header))...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	return p.file(f), nil
}

// GetFile implements llm.FileProvider.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/files
func (p *Provider) GetFile(ctx context.Context, ref llm.FileRef) (*llm.File, error) {
	f, err := p.files.GetMetadata(ctx, ref.ID, sdk.FileGetMetadataParams{}, p.timed(p.RequestOptions(ref.Model, nil))...)
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return p.file(f), nil
}

// DeleteFile implements llm.FileProvider.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/files
func (p *Provider) DeleteFile(ctx context.Context, ref llm.FileRef) error {
	_, err := p.files.Delete(ctx, ref.ID, sdk.FileDeleteParams{}, p.timed(p.RequestOptions(ref.Model, nil))...)
	return p.wrapErr(ref.Model, err)
}

// FileContent implements llm.FileProvider.
//
// API reference: https://platform.claude.com/docs/en/build-with-claude/files
func (p *Provider) FileContent(ctx context.Context, ref llm.FileRef) (io.ReadCloser, error) {
	resp, err := p.files.Download(ctx, ref.ID, sdk.FileDownloadParams{}, p.RequestOptions(ref.Model, nil)...)
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return resp.Body, nil
}

func (p *Provider) file(f *sdk.FileMetadata) *llm.File {
	out := &llm.File{ID: f.ID, Provider: p.cfg.Name, Filename: f.Filename, MIMEType: f.MimeType,
		Bytes: f.SizeBytes, Status: "active", CreatedAt: f.CreatedAt}
	if !f.ExpiresAt.IsZero() && f.ExpiresAt.After(time.Unix(1, 0)) {
		out.ExpiresAt = f.ExpiresAt
	}
	return out
}
