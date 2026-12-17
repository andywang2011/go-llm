package gemini

import (
	"context"
	"io"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

// UploadFile implements llm.FileProvider. The returned File.ID is the file
// name ("files/abc") and File.URI the URI to use in messages
// (llm.FileRefPart handles both). Files expire after 48 hours.
//
// API reference: https://ai.google.dev/api/files
func (p *Provider) UploadFile(ctx context.Context, req llm.FileUploadReq) (*llm.File, error) {
	f, err := p.client.Files.Upload(ctx, req.Reader, &genai.UploadFileConfig{
		MIMEType:    req.MIMEType,
		DisplayName: req.Filename,
		HTTPOptions: p.httpOptions(req.Model, req.Header, false, nil),
	})
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	out := p.file(f)
	out.Purpose = req.Purpose
	return out, nil
}

// GetFile implements llm.FileProvider.
//
// API reference: https://ai.google.dev/api/files
func (p *Provider) GetFile(ctx context.Context, ref llm.FileRef) (*llm.File, error) {
	f, err := p.client.Files.Get(ctx, ref.ID, &genai.GetFileConfig{HTTPOptions: p.httpOptions(ref.Model, nil, true, nil)})
	if err != nil {
		return nil, p.wrapErr(ref.Model, err)
	}
	return p.file(f), nil
}

// DeleteFile implements llm.FileProvider.
//
// API reference: https://ai.google.dev/api/files
func (p *Provider) DeleteFile(ctx context.Context, ref llm.FileRef) error {
	_, err := p.client.Files.Delete(ctx, ref.ID, &genai.DeleteFileConfig{HTTPOptions: p.httpOptions(ref.Model, nil, true, nil)})
	return p.wrapErr(ref.Model, err)
}

// FileContent implements llm.FileProvider. The Gemini API does not serve
// uploaded files back, so it always returns llm.ErrUnsupported.
func (p *Provider) FileContent(context.Context, llm.FileRef) (io.ReadCloser, error) {
	return nil, llm.Unsupported(p.cfg.Name, "downloading uploaded files")
}

func (p *Provider) file(f *genai.File) *llm.File {
	out := &llm.File{
		ID:        f.Name,
		URI:       f.URI,
		Provider:  p.cfg.Name,
		Filename:  f.DisplayName,
		MIMEType:  f.MIMEType,
		Status:    string(f.State),
		CreatedAt: f.CreateTime,
		ExpiresAt: f.ExpirationTime,
	}
	if f.SizeBytes != nil {
		out.Bytes = *f.SizeBytes
	}
	return out
}
