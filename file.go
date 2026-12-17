package llm

import (
	"context"
	"io"
	"net/http"
	"time"
)

// FilePurpose tells the vendor how a file will be used.
type FilePurpose string

// File purposes. Vendors without purposes ignore them.
const (
	PurposeBatch    FilePurpose = "batch"
	PurposeUserData FilePurpose = "user_data"
	PurposeVision   FilePurpose = "vision"
	// PurposeFileExtract is DashScope's purpose for long-document models.
	PurposeFileExtract FilePurpose = "file-extract"
)

// FileUploadReq uploads a file. Model routes the call to a provider.
type FileUploadReq struct {
	Model    string
	Provider string
	// Reader is the file body. Required.
	Reader   io.Reader
	Filename string
	MIMEType string
	// Purpose defaults to [PurposeUserData].
	Purpose FilePurpose
	Header  http.Header
}

// File is a file stored with a vendor.
type File struct {
	// ID is the vendor file id ("file-abc", "files/abc").
	ID string
	// URI is the vendor URI to reference the file in messages, for vendors
	// that use URIs (Gemini).
	URI       string
	Provider  string
	Filename  string
	MIMEType  string
	Bytes     int64
	Purpose   FilePurpose
	Status    string
	CreatedAt time.Time
	ExpiresAt time.Time
}

// FileRef identifies a stored file. Model routes the call.
type FileRef struct {
	Model    string
	Provider string
	ID       string
}

// UploadFile implements [Client]. It is retried only on 429.
func (c *client) UploadFile(ctx context.Context, req FileUploadReq) (*File, error) {
	if req.Reader == nil {
		return nil, InvalidRequest("Reader is required")
	}
	if req.Purpose == "" {
		req.Purpose = PurposeUserData
	}
	// A consumed reader cannot be sent again, so a second attempt is only
	// possible when the body can be rewound.
	policy := retryThrottled
	seeker, canSeek := req.Reader.(io.Seeker)
	if !canSeek {
		policy = retryNever
	}
	return invoke(ctx, c, OpFileUpload, req.Model, req.Provider, CapFile, policy,
		func(p Provider, model string) (*File, error) {
			if canSeek {
				if _, err := seeker.Seek(0, io.SeekStart); err != nil {
					return nil, err
				}
			}
			r := req
			r.Model = model
			f, err := p.(FileProvider).UploadFile(ctx, r)
			if err != nil {
				return nil, err
			}
			if f.Provider == "" {
				f.Provider = p.Name()
			}
			return f, nil
		}, nil)
}

// GetFile implements [Client].
func (c *client) GetFile(ctx context.Context, ref FileRef) (*File, error) {
	if ref.ID == "" {
		return nil, InvalidRequest("file ID is required")
	}
	return invoke(ctx, c, OpFileGet, ref.Model, ref.Provider, CapFile, retryAll,
		func(p Provider, model string) (*File, error) {
			r := ref
			r.Model = model
			f, err := p.(FileProvider).GetFile(ctx, r)
			if err != nil {
				return nil, err
			}
			if f.Provider == "" {
				f.Provider = p.Name()
			}
			return f, nil
		}, nil)
}

// DeleteFile implements [Client].
func (c *client) DeleteFile(ctx context.Context, ref FileRef) error {
	if ref.ID == "" {
		return InvalidRequest("file ID is required")
	}
	_, err := invoke(ctx, c, OpFileDelete, ref.Model, ref.Provider, CapFile, retryAll,
		func(p Provider, model string) (struct{}, error) {
			r := ref
			r.Model = model
			return struct{}{}, p.(FileProvider).DeleteFile(ctx, r)
		}, nil)
	return err
}

// FileContent implements [Client].
func (c *client) FileContent(ctx context.Context, ref FileRef) (io.ReadCloser, error) {
	if ref.ID == "" {
		return nil, InvalidRequest("file ID is required")
	}
	return invoke(ctx, c, OpFileContent, ref.Model, ref.Provider, CapFile, retryAll,
		func(p Provider, model string) (io.ReadCloser, error) {
			r := ref
			r.Model = model
			return p.(FileProvider).FileContent(ctx, r)
		}, nil)
}
