package openaicompat

import (
	"context"
	"io"
	"time"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/openai/openai-go/v4"
)

// UploadFile implements llm.FileProvider.
//
// API reference: https://platform.openai.com/docs/api-reference/files/create
func (p *Provider) UploadFile(ctx context.Context, req llm.FileUploadReq) (*llm.File, error) {
	purpose := req.Purpose
	if purpose == "" {
		purpose = llm.PurposeUserData
	}
	f, err := p.files.New(ctx, sdk.FileNewParams{
		File:    sdk.File(req.Reader, defaultName(req.Filename, "upload.bin"), req.MIMEType),
		Purpose: sdk.FilePurpose(purpose),
	}, p.RequestOptions(req.Model, req.Header)...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	out := p.file(f)
	if out.MIMEType == "" {
		out.MIMEType = req.MIMEType
	}
	return out, nil
}

// GetFile implements llm.FileProvider.
//
// API reference: https://platform.openai.com/docs/api-reference/files/retrieve
func (p *Provider) GetFile(ctx context.Context, ref llm.FileRef) (*llm.File, error) {
	f, err := p.files.Get(ctx, ref.ID, p.timed(p.RequestOptions(ref.Model, nil))...)
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return p.file(f), nil
}

// DeleteFile implements llm.FileProvider.
//
// API reference: https://platform.openai.com/docs/api-reference/files/delete
func (p *Provider) DeleteFile(ctx context.Context, ref llm.FileRef) error {
	_, err := p.files.Delete(ctx, ref.ID, p.timed(p.RequestOptions(ref.Model, nil))...)
	return p.wrapErr(ref.Model, err)
}

// FileContent implements llm.FileProvider. The caller closes the body.
//
// API reference: https://platform.openai.com/docs/api-reference/files/retrieve-contents
func (p *Provider) FileContent(ctx context.Context, ref llm.FileRef) (io.ReadCloser, error) {
	r, err := p.files.Content(ctx, ref.ID, p.RequestOptions(ref.Model, nil)...)
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return r.Body, nil
}

func (p *Provider) file(f *sdk.FileObject) *llm.File {
	out := &llm.File{
		ID:       f.ID,
		Provider: p.cfg.Name,
		Filename: f.Filename,
		Bytes:    f.Bytes,
		Purpose:  llm.FilePurpose(f.Purpose),
		Status:   string(f.Status),
	}
	if f.CreatedAt > 0 {
		out.CreatedAt = time.Unix(f.CreatedAt, 0)
	}
	if f.ExpiresAt > 0 {
		out.ExpiresAt = time.Unix(f.ExpiresAt, 0)
	}
	return out
}
