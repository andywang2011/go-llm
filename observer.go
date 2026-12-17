package llm

import (
	"context"
	"time"
)

// Op names a [Client] operation in [CallInfo].
type Op string

// Operations reported to an [Observer].
const (
	OpChat         Op = "chat"
	OpChatStream   Op = "chat_stream"
	OpEmbed        Op = "embed"
	OpImage        Op = "image"
	OpImageSubmit  Op = "image_submit"
	OpImageTask    Op = "image_task"
	OpBatchCreate  Op = "batch_create"
	OpBatchGet     Op = "batch_get"
	OpBatchCancel  Op = "batch_cancel"
	OpBatchResults Op = "batch_results"
	OpFileUpload   Op = "file_upload"
	OpFileGet      Op = "file_get"
	OpFileDelete   Op = "file_delete"
	OpFileContent  Op = "file_content"
	OpSpeech       Op = "speech"
	OpTranscribe   Op = "transcribe"
	OpRerank       Op = "rerank"
	OpCountTokens  Op = "count_tokens"
)

// CallInfo describes one finished [Client] call. It never carries prompt or
// completion content.
type CallInfo struct {
	Op       Op
	Provider string
	// Model is the resolved model name (after aliases).
	Model string
	// Alias is the model name the caller passed, when it differs from Model.
	Alias    string
	Start    time.Time
	Duration time.Duration
	// Attempts is the number of tries, 1 when the first succeeded.
	Attempts int
	// Usage is the token usage reported by the vendor, when the call has one.
	Usage Usage
	// Failed lists the "provider/model" targets that were tried and given up
	// on before the one reported above (see [Config.Fallbacks]).
	Failed []string
	// Err is the final error, nil on success.
	Err error
}

// Observer receives one CallInfo per finished call, for logs, metrics and
// token accounting. It is called synchronously; keep it fast.
type Observer interface {
	OnCall(ctx context.Context, info CallInfo)
}

// ObserverFunc adapts a function to [Observer].
type ObserverFunc func(ctx context.Context, info CallInfo)

// OnCall calls f.
func (f ObserverFunc) OnCall(ctx context.Context, info CallInfo) { f(ctx, info) }
