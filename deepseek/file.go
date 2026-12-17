package deepseek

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
	"strings"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// File purposes. user_data holds images, plain text, spreadsheets and
// e-books. The two recognition purposes parse PDF, Word, PowerPoint and
// scanned images: text_recognition passes the extracted text to the model,
// rich_layout_recognition passes the text and the images inside the document.
const (
	PurposeUserData        llm.FilePurpose = "user_data"
	PurposeTextRecognition llm.FilePurpose = "text_recognition"
	PurposeRichLayout      llm.FilePurpose = "rich_layout_recognition"
)

var (
	_ llm.FileProvider       = (*Provider)(nil)
	_ llm.SpeechProvider     = (*Provider)(nil)
	_ llm.TranscribeProvider = (*Provider)(nil)
)

type fileWire struct {
	ID        string `json:"id"`
	Bytes     int64  `json:"bytes"`
	CreatedAt int64  `json:"created_at"`
	ExpiresAt int64  `json:"expires_at"`
	Filename  string `json:"filename"`
	Purpose   string `json:"purpose"`
}

func (w fileWire) file(provider string) *llm.File {
	f := &llm.File{ID: w.ID, Provider: provider, Filename: w.Filename, Bytes: w.Bytes, Purpose: llm.FilePurpose(w.Purpose)}
	if w.CreatedAt > 0 {
		f.CreatedAt = time.Unix(w.CreatedAt, 0)
	}
	if w.ExpiresAt > 0 {
		f.ExpiresAt = time.Unix(w.ExpiresAt, 0)
	}
	return f
}

// isDocument reports whether the upload needs a recognition purpose.
func isDocument(name, mime string) bool {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".pdf", ".doc", ".docx", ".ppt", ".pptx":
		return true
	}
	return mime == "application/pdf" || strings.Contains(mime, "msword") || strings.Contains(mime, "officedocument.wordprocessingml") ||
		strings.Contains(mime, "powerpoint") || strings.Contains(mime, "officedocument.presentationml")
}

// UploadFile implements llm.FileProvider. A PDF, Word or PowerPoint file sent
// with the default purpose (user_data), which DeepSeek rejects, is uploaded
// as text_recognition; pass [PurposeRichLayout] to keep the images inside it.
// The file never expires; use [Provider.UploadFileExpiring] to set a lifetime.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/create-file/
func (p *Provider) UploadFile(ctx context.Context, req llm.FileUploadReq) (*llm.File, error) {
	return p.UploadFileExpiring(ctx, req, 0)
}

// UploadFileExpiring is UploadFile with a lifetime: ttl between one hour and
// 30 days, or zero for a file that never expires.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/create-file/
func (p *Provider) UploadFileExpiring(ctx context.Context, req llm.FileUploadReq, ttl time.Duration) (*llm.File, error) {
	if req.Reader == nil {
		return nil, llm.InvalidRequest("deepseek: Reader is required")
	}
	if ttl != 0 && (ttl < time.Hour || ttl > 30*24*time.Hour) {
		return nil, llm.InvalidRequest("deepseek: file lifetime must be between 1 hour and 30 days")
	}
	name := req.Filename
	if name == "" {
		name = "upload.bin"
	}
	purpose := req.Purpose
	if purpose == "" {
		purpose = PurposeUserData
	}
	if purpose == PurposeUserData && isDocument(name, req.MIMEType) {
		purpose = PurposeTextRecognition
	}
	body, ct := multipartBody(func(w *multipart.Writer) error {
		if err := w.WriteField("purpose", string(purpose)); err != nil { // purpose must precede the file
			return err
		}
		if ttl > 0 {
			if err := w.WriteField("expires_after[anchor]", "created_at"); err != nil {
				return err
			}
			if err := w.WriteField("expires_after[seconds]", strconv.FormatInt(int64(ttl/time.Second), 10)); err != nil {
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
	f := w.file(p.Name())
	f.MIMEType = req.MIMEType
	return f, nil
}

// GetFile implements llm.FileProvider.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/retrieve-file/
func (p *Provider) GetFile(ctx context.Context, ref llm.FileRef) (*llm.File, error) {
	var w fileWire
	if err := p.doJSON(ctx, http.MethodGet, p.cfg.BaseURL, "/files/"+url.PathEscape(ref.ID), ref.Model, nil, nil, &w); err != nil {
		return nil, err
	}
	return w.file(p.Name()), nil
}

// DeleteFile implements llm.FileProvider.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/delete-file/
func (p *Provider) DeleteFile(ctx context.Context, ref llm.FileRef) error {
	var out struct {
		Deleted bool `json:"deleted"`
	}
	if err := p.doJSON(ctx, http.MethodDelete, p.cfg.BaseURL, "/files/"+url.PathEscape(ref.ID), ref.Model, nil, nil, &out); err != nil {
		return err
	}
	if !out.Deleted {
		return &llm.Error{Provider: p.Name(), Message: "file " + ref.ID + " was not deleted"}
	}
	return nil
}

// FileContent implements llm.FileProvider: DeepSeek cannot return uploaded
// files or their parsed text.
func (p *Provider) FileContent(context.Context, llm.FileRef) (io.ReadCloser, error) {
	return nil, llm.Unsupported(p.Name(), "file download")
}

// ListFilesReq filters [Provider.ListFiles].
type ListFilesReq struct {
	// After is a file id cursor: only files after it are returned.
	After string
	// Limit is 1 to 1000; zero means 1000.
	Limit int
	// Descending sorts newest first; the default is oldest first.
	Descending bool
	// Purpose filters by purpose.
	Purpose llm.FilePurpose
}

// FileList is one page of files.
type FileList struct {
	Files   []*llm.File
	FirstID string
	LastID  string
	HasMore bool
}

// ListFiles returns one page of the account's files. Recognition files
// appear only after parsing succeeded. Continue with After set to LastID.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/list-files/
func (p *Provider) ListFiles(ctx context.Context, req ListFilesReq) (*FileList, error) {
	if req.Limit < 0 || req.Limit > 1000 {
		return nil, llm.InvalidRequest("deepseek: ListFilesReq.Limit must be 0 to 1000")
	}
	q := url.Values{}
	if req.After != "" {
		q.Set("after", req.After)
	}
	if req.Limit > 0 {
		q.Set("limit", strconv.Itoa(req.Limit))
	}
	if req.Descending {
		q.Set("order", "desc")
	}
	if req.Purpose != "" {
		q.Set("purpose", string(req.Purpose))
	}
	path := "/files"
	if len(q) > 0 {
		path += "?" + q.Encode()
	}
	var out struct {
		Data    []fileWire `json:"data"`
		FirstID string     `json:"first_id"`
		LastID  string     `json:"last_id"`
		HasMore bool       `json:"has_more"`
	}
	if err := p.doJSON(ctx, http.MethodGet, p.cfg.BaseURL, path, "", nil, nil, &out); err != nil {
		return nil, err
	}
	l := &FileList{FirstID: out.FirstID, LastID: out.LastID, HasMore: out.HasMore}
	for _, w := range out.Data {
		l.Files = append(l.Files, w.file(p.Name()))
	}
	return l, nil
}

// multipartBody streams a multipart form built by fill, so large files are
// not held in memory.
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
