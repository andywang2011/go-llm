package doubao

import (
	"context"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"path/filepath"
	"strconv"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// File purposes of the Ark Files API.
const (
	// PurposeUserData is for files referenced in model requests: images,
	// video, PDFs and text.
	PurposeUserData llm.FilePurpose = "user_data"
	// PurposeAgent is for files used by agent tools.
	PurposeAgent llm.FilePurpose = "agent"
)

type fileWire struct {
	ID        string `json:"id"`
	Bytes     int64  `json:"bytes"`
	CreatedAt int64  `json:"created_at"`
	ExpireAt  int64  `json:"expire_at"`
	Filename  string `json:"filename"`
	MIMEType  string `json:"mime_type"`
	Purpose   string `json:"purpose"`
	Status    string `json:"status"`
	Error     *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func (w fileWire) file(provider string) *llm.File {
	f := &llm.File{ID: w.ID, Provider: provider, Filename: w.Filename, MIMEType: w.MIMEType, Bytes: w.Bytes,
		Purpose: llm.FilePurpose(w.Purpose), Status: w.Status}
	if w.CreatedAt > 0 {
		f.CreatedAt = time.Unix(w.CreatedAt, 0)
	}
	if w.ExpireAt > 0 {
		f.ExpiresAt = time.Unix(w.ExpireAt, 0)
	}
	return f
}

// UploadFile implements llm.FileProvider. Files are stored for 7 days unless
// [Provider.UploadFileExpiring] sets another lifetime. A new file is
// "processing" (videos are preprocessed) and usable only when active: call
// [Provider.WaitFile] before referencing it. In chat, reference PDFs and other
// documents with llm.FileRefPart and images with an image part carrying
// FileID.
func (p *Provider) UploadFile(ctx context.Context, req llm.FileUploadReq) (*llm.File, error) {
	return p.UploadFileExpiring(ctx, req, 0)
}

// UploadFileExpiring is UploadFile with a lifetime between one day and 30 days.
func (p *Provider) UploadFileExpiring(ctx context.Context, req llm.FileUploadReq, ttl time.Duration) (*llm.File, error) {
	if req.Reader == nil {
		return nil, llm.InvalidRequest("doubao: Reader is required")
	}
	if ttl != 0 && (ttl < 24*time.Hour || ttl > 30*24*time.Hour) {
		return nil, llm.InvalidRequest("doubao: file lifetime must be between 1 day and 30 days")
	}
	purpose := req.Purpose
	if purpose == "" {
		purpose = PurposeUserData
	}
	name := req.Filename
	if name == "" {
		name = "upload.bin"
	}
	body, ct := multipartBody(func(w *multipart.Writer) error {
		if err := w.WriteField("purpose", string(purpose)); err != nil {
			return err
		}
		if ttl > 0 {
			if err := w.WriteField("expire_at", strconv.FormatInt(time.Now().Add(ttl).Unix(), 10)); err != nil {
				return err
			}
		}
		return writeFile(w, "file", name, req.MIMEType, req.Reader)
	})
	raw, _, err := p.doBytes(ctx, http.MethodPost, p.cfg.BaseURL, "/files", req.Model, req.Header, body, ct, maxBody)
	if err != nil {
		return nil, err
	}
	var w fileWire
	if err := decode(raw, &w); err != nil {
		return nil, err
	}
	return w.file(p.Name()), nil
}

// GetFile implements llm.FileProvider.
func (p *Provider) GetFile(ctx context.Context, ref llm.FileRef) (*llm.File, error) {
	var w fileWire
	if err := p.doJSON(ctx, http.MethodGet, p.cfg.BaseURL, "/files/"+url.PathEscape(ref.ID), ref.Model, nil, nil, &w); err != nil {
		return nil, err
	}
	return w.file(p.Name()), nil
}

// WaitFile polls every interval until the file is active, and returns an
// error when processing failed or ctx ends.
func (p *Provider) WaitFile(ctx context.Context, ref llm.FileRef, interval time.Duration) (*llm.File, error) {
	if interval <= 0 {
		interval = 2 * time.Second
	}
	for {
		var w fileWire
		if err := p.doJSON(ctx, http.MethodGet, p.cfg.BaseURL, "/files/"+url.PathEscape(ref.ID), ref.Model, nil, nil, &w); err != nil {
			return nil, err
		}
		switch w.Status {
		case "active", "":
			return w.file(p.Name()), nil
		case "failed":
			e := &llm.Error{Provider: p.Name(), Model: ref.Model, Message: "file processing failed"}
			if w.Error != nil {
				e.Code, e.Message = w.Error.Code, w.Error.Message
			}
			return nil, e
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(interval):
		}
	}
}

// DeleteFile implements llm.FileProvider.
func (p *Provider) DeleteFile(ctx context.Context, ref llm.FileRef) error {
	_, _, err := p.doBytes(ctx, http.MethodDelete, p.cfg.BaseURL, "/files/"+url.PathEscape(ref.ID), ref.Model, nil, nil, "", maxBody)
	return err
}

// FileContent implements llm.FileProvider: Ark does not return uploaded files.
func (p *Provider) FileContent(context.Context, llm.FileRef) (io.ReadCloser, error) {
	return nil, llm.Unsupported(p.Name(), "file download")
}

func multipartBody(fill func(*multipart.Writer) error) (io.Reader, string) {
	pr, pw := io.Pipe()
	mw := multipart.NewWriter(pw)
	go func() {
		err := fill(mw)
		if err == nil {
			err = mw.Close()
		}
		_ = pw.CloseWithError(err)
	}()
	return pr, mw.FormDataContentType()
}

func writeFile(w *multipart.Writer, field, name, mime string, r io.Reader) error {
	h := textproto.MIMEHeader{}
	h.Set("Content-Disposition", fmt.Sprintf(`form-data; name=%q; filename=%q`, field, filepath.Base(name)))
	if mime == "" {
		mime = "application/octet-stream"
	}
	h.Set("Content-Type", mime)
	part, err := w.CreatePart(h)
	if err != nil {
		return err
	}
	_, err = io.Copy(part, r)
	return err
}
