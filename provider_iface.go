package llm

import (
	"context"
	"io"
	"iter"
)

// Provider is one configured vendor endpoint. Name must be unique within a
// [Client]; routes refer to it.
//
// A provider additionally implements the capability interfaces it supports:
// [ChatProvider], [EmbedProvider], [ImageProvider], [ImageTaskProvider],
// [BatchProvider] and [FileProvider]. A provider that holds resources may also
// implement io.Closer; [Client.Close] calls it.
type Provider interface {
	Name() string
}

// ChatProvider generates chat completions.
type ChatProvider interface {
	Provider
	// Chat returns one complete response.
	Chat(ctx context.Context, req ChatReq) (*ChatResp, error)
	// ChatStream yields incremental events. Breaking out of the loop must
	// release the underlying connection.
	ChatStream(ctx context.Context, req ChatReq) iter.Seq2[*StreamEvent, error]
}

// EmbedProvider turns text into vectors.
type EmbedProvider interface {
	Provider
	Embed(ctx context.Context, req EmbedReq) (*EmbedResp, error)
}

// ImageProvider generates or edits images and returns when they are ready.
// Providers whose vendor API is asynchronous poll internally until ctx ends.
type ImageProvider interface {
	Provider
	GenerateImage(ctx context.Context, req ImageReq) (*ImageResp, error)
}

// ImageTaskProvider exposes an asynchronous image API as submit and poll, for
// applications that submit in one process and collect results in another.
type ImageTaskProvider interface {
	Provider
	SubmitImage(ctx context.Context, req ImageReq) (*ImageTask, error)
	GetImageTask(ctx context.Context, ref TaskRef) (*ImageTask, error)
}

// BatchProvider runs many chat requests asynchronously at batch pricing.
type BatchProvider interface {
	Provider
	CreateBatch(ctx context.Context, req BatchCreateReq) (*Batch, error)
	GetBatch(ctx context.Context, ref BatchRef) (*Batch, error)
	CancelBatch(ctx context.Context, ref BatchRef) (*Batch, error)
	// BatchResults yields one result per request of a finished batch,
	// successes and failures alike, reading the output as a stream.
	BatchResults(ctx context.Context, ref BatchRef) iter.Seq2[*BatchResult, error]
}

// RerankProvider orders documents by relevance to a query.
type RerankProvider interface {
	Provider
	Rerank(ctx context.Context, req RerankReq) (*RerankResp, error)
}

// CountTokensProvider counts prompt tokens without generating.
type CountTokensProvider interface {
	Provider
	CountTokens(ctx context.Context, req CountTokensReq) (*CountTokensResp, error)
}

// FileProvider stores files on the vendor side (batch input, documents
// referenced by id in chat messages).
type FileProvider interface {
	Provider
	UploadFile(ctx context.Context, req FileUploadReq) (*File, error)
	GetFile(ctx context.Context, ref FileRef) (*File, error)
	DeleteFile(ctx context.Context, ref FileRef) error
	// FileContent opens the file body; the caller closes it.
	FileContent(ctx context.Context, ref FileRef) (io.ReadCloser, error)
}

// SpeechProvider turns text into audio.
type SpeechProvider interface {
	Provider
	Speech(ctx context.Context, req SpeechReq) (*SpeechResp, error)
}

// TranscribeProvider turns audio into text.
type TranscribeProvider interface {
	Provider
	Transcribe(ctx context.Context, req TranscribeReq) (*TranscribeResp, error)
}

// Capability names one optional provider feature, for [Client.Supports] and
// [ErrUnsupported] messages.
type Capability string

// Capabilities.
const (
	CapChat        Capability = "chat"
	CapEmbed       Capability = "embed"
	CapImage       Capability = "image"
	CapImageTask   Capability = "image_task"
	CapBatch       Capability = "batch"
	CapFile        Capability = "file"
	CapSpeech      Capability = "speech"
	CapTranscribe  Capability = "transcribe"
	CapRerank      Capability = "rerank"
	CapCountTokens Capability = "count_tokens"
)

// Has reports whether p implements capability c.
func Has(p Provider, c Capability) bool {
	switch c {
	case CapChat:
		_, ok := p.(ChatProvider)
		return ok
	case CapEmbed:
		_, ok := p.(EmbedProvider)
		return ok
	case CapImage:
		_, ok := p.(ImageProvider)
		return ok
	case CapImageTask:
		_, ok := p.(ImageTaskProvider)
		return ok
	case CapBatch:
		_, ok := p.(BatchProvider)
		return ok
	case CapFile:
		_, ok := p.(FileProvider)
		return ok
	case CapSpeech:
		_, ok := p.(SpeechProvider)
		return ok
	case CapTranscribe:
		_, ok := p.(TranscribeProvider)
		return ok
	case CapRerank:
		_, ok := p.(RerankProvider)
		return ok
	case CapCountTokens:
		_, ok := p.(CountTokensProvider)
		return ok
	}
	return false
}
