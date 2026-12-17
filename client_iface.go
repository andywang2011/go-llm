package llm

import (
	"context"
	"io"
	"iter"
	"time"
)

// Client is the single entry point applications use. Every method routes on
// the request's Model (after alias resolution) unless the request names a
// Provider explicitly. It is safe for concurrent use.
type Client interface {
	// Chat returns one complete chat response.
	Chat(ctx context.Context, req ChatReq) (*ChatResp, error)
	// ChatStream yields incremental events; break out of the loop to cancel.
	// Use [CollectStream] or [StreamAccumulator] to rebuild the full response.
	ChatStream(ctx context.Context, req ChatReq) iter.Seq2[*StreamEvent, error]

	// Embed returns one vector per input, in input order.
	Embed(ctx context.Context, req EmbedReq) (*EmbedResp, error)

	// Rerank orders documents by relevance to a query, best first.
	Rerank(ctx context.Context, req RerankReq) (*RerankResp, error)
	// CountTokens returns the input token count of a conversation without
	// generating (providers with a counting endpoint only).
	CountTokens(ctx context.Context, req CountTokensReq) (*CountTokensResp, error)

	// GenerateImage creates images from a prompt, or edits req.Inputs.
	GenerateImage(ctx context.Context, req ImageReq) (*ImageResp, error)
	// EditImage edits req.Inputs (with an optional Mask) following the prompt;
	// it is GenerateImage that requires inputs.
	EditImage(ctx context.Context, req ImageReq) (*ImageResp, error)
	// SubmitImage starts an asynchronous image task (vendors with an async API only).
	SubmitImage(ctx context.Context, req ImageReq) (*ImageTask, error)
	// GetImageTask polls an asynchronous image task once.
	GetImageTask(ctx context.Context, ref TaskRef) (*ImageTask, error)

	// CreateBatch submits chat requests for asynchronous processing.
	CreateBatch(ctx context.Context, req BatchCreateReq) (*Batch, error)
	// GetBatch fetches the current state of a batch.
	GetBatch(ctx context.Context, ref BatchRef) (*Batch, error)
	// CancelBatch requests cancellation and returns the updated state.
	CancelBatch(ctx context.Context, ref BatchRef) (*Batch, error)
	// WaitBatch polls every interval until the batch reaches a terminal status or ctx ends.
	WaitBatch(ctx context.Context, ref BatchRef, interval time.Duration) (*Batch, error)
	// BatchResults streams the per-request results of a finished batch.
	BatchResults(ctx context.Context, ref BatchRef) iter.Seq2[*BatchResult, error]

	// UploadFile stores a file with the vendor.
	UploadFile(ctx context.Context, req FileUploadReq) (*File, error)
	// GetFile fetches file metadata.
	GetFile(ctx context.Context, ref FileRef) (*File, error)
	// DeleteFile removes a stored file.
	DeleteFile(ctx context.Context, ref FileRef) error
	// FileContent opens a stored file; the caller closes it.
	FileContent(ctx context.Context, ref FileRef) (io.ReadCloser, error)

	// Speech turns text into audio (text to speech).
	Speech(ctx context.Context, req SpeechReq) (*SpeechResp, error)
	// Transcribe turns audio into text (speech to text).
	Transcribe(ctx context.Context, req TranscribeReq) (*TranscribeResp, error)

	// Resolve reports which provider and model name a request for model would use.
	Resolve(model string) (provider string, resolvedModel string, err error)
	// Supports reports whether the provider routed for model implements capability c.
	Supports(model string, c Capability) bool
	// Provider returns a configured provider by name, for vendor-specific calls
	// through a type assertion to the provider module's concrete type.
	Provider(name string) (Provider, bool)
	// Close releases providers that implement io.Closer.
	Close() error
}
