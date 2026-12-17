// Package llmtest provides Fake, an in-memory [llm.Provider] that implements
// every capability, so application code built on [llm.Client] can be unit
// tested without network access or API keys.
//
//	fake := llmtest.New("fake").ReplyText("hello")
//	c, _ := llm.New(llm.Config{Providers: []llm.Provider{fake}})
//	resp, _ := c.Chat(ctx, llm.ChatReq{Model: "any", Messages: []llm.Message{llm.User("hi")}})
//	// resp.Text() == "hello"; fake.ChatRequests()[0] is the request sent.
//
// Replies queued with Reply*, ReplyText and Fail are consumed in order; when
// the queue is empty, chat echoes the last user message. Embeddings are
// deterministic per input text. Batches complete immediately and run every
// item through the chat logic. Image tasks succeed on their second poll.
// Speech encodes the text into fake audio that Transcribe turns back into
// the same text, so a speak-then-transcribe flow round-trips.
package llmtest

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"hash/fnv"
	"io"
	"iter"
	"sort"
	"strings"
	"sync"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// Fake is an in-memory provider. Its methods are safe for concurrent use.
type Fake struct {
	name string

	mu       sync.Mutex
	queue    []reply
	chats    []llm.ChatReq
	embeds   []llm.EmbedReq
	images   []llm.ImageReq
	batches  map[string]*fakeBatch
	files    map[string]*fakeFile
	tasks    map[string]int
	seq      int
	embedDim int
	// ChatFunc, when set, answers every chat call instead of the queue.
	ChatFunc func(ctx context.Context, req llm.ChatReq) (*llm.ChatResp, error)
}

type reply struct {
	resp *llm.ChatResp
	err  error
}

type fakeBatch struct {
	batch llm.Batch
	items []llm.BatchItem
}

type fakeFile struct {
	file llm.File
	data []byte
}

// New returns a Fake with the given provider name.
func New(name string) *Fake {
	return &Fake{
		name:     name,
		batches:  map[string]*fakeBatch{},
		files:    map[string]*fakeFile{},
		tasks:    map[string]int{},
		embedDim: 8,
	}
}

// Name implements [llm.Provider].
func (f *Fake) Name() string { return f.name }

// ReplyText queues a text answer.
func (f *Fake) ReplyText(text string) *Fake {
	return f.Reply(&llm.ChatResp{
		Message:      llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{llm.Text(text)}},
		FinishReason: llm.FinishStop,
	})
}

// ReplyToolCall queues an answer that calls tool name with JSON arguments.
func (f *Fake) ReplyToolCall(name, arguments string) *Fake {
	f.mu.Lock()
	f.seq++
	id := fmt.Sprintf("call_%d", f.seq)
	f.mu.Unlock()
	return f.Reply(&llm.ChatResp{
		Message: llm.Message{Role: llm.RoleAssistant,
			ToolCalls: []llm.ToolCall{{ID: id, Name: name, Arguments: arguments}}},
		FinishReason: llm.FinishToolCalls,
	})
}

// Reply queues a complete response.
func (f *Fake) Reply(resp *llm.ChatResp) *Fake {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queue = append(f.queue, reply{resp: resp})
	return f
}

// Fail queues an error for the next chat call (streaming included).
func (f *Fake) Fail(err error) *Fake {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queue = append(f.queue, reply{err: err})
	return f
}

// ChatRequests returns the chat requests received, streaming and batch items included.
func (f *Fake) ChatRequests() []llm.ChatReq {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]llm.ChatReq(nil), f.chats...)
}

// EmbedRequests returns the embedding requests received.
func (f *Fake) EmbedRequests() []llm.EmbedReq {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]llm.EmbedReq(nil), f.embeds...)
}

// ImageRequests returns the image requests received.
func (f *Fake) ImageRequests() []llm.ImageReq {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]llm.ImageReq(nil), f.images...)
}

// Chat implements [llm.ChatProvider].
func (f *Fake) Chat(ctx context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.Lock()
	f.chats = append(f.chats, req)
	fn := f.ChatFunc
	var next *reply
	if fn == nil && len(f.queue) > 0 {
		next = &f.queue[0]
		f.queue = f.queue[1:]
	}
	f.mu.Unlock()

	var resp *llm.ChatResp
	switch {
	case fn != nil:
		r, err := fn(ctx, req)
		if err != nil {
			return nil, err
		}
		resp = r
	case next != nil && next.err != nil:
		return nil, next.err
	case next != nil:
		cp := *next.resp
		resp = &cp
	default:
		resp = &llm.ChatResp{
			Message:      llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{llm.Text(lastUserText(req))}},
			FinishReason: llm.FinishStop,
		}
	}
	if resp.Model == "" {
		resp.Model = req.Model
	}
	resp.Provider = f.name
	if resp.Usage == (llm.Usage{}) {
		in, out := countWords(req), int64(len(strings.Fields(resp.Text())))
		resp.Usage = llm.Usage{InputTokens: in, OutputTokens: out, TotalTokens: in + out}
	}
	return resp, nil
}

// ChatStream implements [llm.ChatProvider]: the answer is yielded word by word.
func (f *Fake) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	return func(yield func(*llm.StreamEvent, error) bool) {
		resp, err := f.Chat(ctx, req)
		if err != nil {
			yield(nil, err)
			return
		}
		if r := resp.Reasoning(); r != "" {
			if !yield(&llm.StreamEvent{Model: resp.Model, ReasoningDelta: r}, nil) {
				return
			}
		}
		words := strings.SplitAfter(resp.Text(), " ")
		for i, w := range words {
			if w == "" {
				continue
			}
			ev := &llm.StreamEvent{TextDelta: w}
			if i == 0 {
				ev.Model = resp.Model
			}
			if !yield(ev, nil) {
				return
			}
		}
		for i, tc := range resp.ToolCalls() {
			if !yield(&llm.StreamEvent{ToolCall: &llm.ToolCallDelta{
				Index: i, ID: tc.ID, Name: tc.Name, ArgumentsDelta: tc.Arguments}}, nil) {
				return
			}
		}
		u := resp.Usage
		yield(&llm.StreamEvent{FinishReason: resp.FinishReason, Usage: &u}, nil)
	}
}

// Embed implements [llm.EmbedProvider] with deterministic unit vectors.
func (f *Fake) Embed(ctx context.Context, req llm.EmbedReq) (*llm.EmbedResp, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.Lock()
	f.embeds = append(f.embeds, req)
	dim := f.embedDim
	f.mu.Unlock()
	if req.Dimensions > 0 {
		dim = req.Dimensions
	}
	resp := &llm.EmbedResp{Model: req.Model, Provider: f.name}
	for _, in := range req.Inputs {
		resp.Vectors = append(resp.Vectors, Vector(in, dim))
		resp.Usage.InputTokens += int64(len(strings.Fields(in)))
	}
	resp.Usage.TotalTokens = resp.Usage.InputTokens
	return resp, nil
}

// Vector is the deterministic embedding Fake returns for text: texts that
// share words get similar vectors.
func Vector(text string, dim int) []float32 {
	v := make([]float32, dim)
	for _, w := range strings.Fields(strings.ToLower(text)) {
		h := fnv.New32a()
		_, _ = h.Write([]byte(w))
		v[int(h.Sum32())%dim]++
	}
	return v
}

// pngPixel is a 1x1 transparent PNG.
var pngPixel, _ = base64.StdEncoding.DecodeString(
	"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")

// GenerateImage implements [llm.ImageProvider] with N tiny PNGs.
func (f *Fake) GenerateImage(ctx context.Context, req llm.ImageReq) (*llm.ImageResp, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.Lock()
	f.images = append(f.images, req)
	f.mu.Unlock()
	n := max(req.N, 1)
	resp := &llm.ImageResp{Model: req.Model, Provider: f.name}
	for range n {
		resp.Images = append(resp.Images, llm.Image{Data: pngPixel, MIMEType: "image/png", RevisedPrompt: req.Prompt})
	}
	return resp, nil
}

// SubmitImage implements [llm.ImageTaskProvider].
func (f *Fake) SubmitImage(ctx context.Context, req llm.ImageReq) (*llm.ImageTask, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.Lock()
	f.images = append(f.images, req)
	f.seq++
	id := fmt.Sprintf("task_%d", f.seq)
	f.tasks[id] = max(req.N, 1)
	f.mu.Unlock()
	return &llm.ImageTask{ID: id, Model: req.Model, Provider: f.name, Status: llm.TaskPending,
		RawStatus: "PENDING", CreatedAt: time.Now()}, nil
}

// GetImageTask implements [llm.ImageTaskProvider]: running on the first
// poll, succeeded afterwards.
func (f *Fake) GetImageTask(ctx context.Context, ref llm.TaskRef) (*llm.ImageTask, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	n, ok := f.tasks[ref.ID]
	if !ok {
		return nil, &llm.Error{Provider: f.name, StatusCode: 404, Message: "task not found"}
	}
	t := &llm.ImageTask{ID: ref.ID, Model: ref.Model, Provider: f.name}
	if n > 0 {
		f.tasks[ref.ID] = -n
		t.Status, t.RawStatus = llm.TaskRunning, "RUNNING"
		return t, nil
	}
	t.Status, t.RawStatus = llm.TaskSucceeded, "SUCCEEDED"
	for range -n {
		t.Images = append(t.Images, llm.Image{Data: pngPixel, MIMEType: "image/png"})
	}
	return t, nil
}

// CreateBatch implements [llm.BatchProvider]; the batch completes at once.
func (f *Fake) CreateBatch(ctx context.Context, req llm.BatchCreateReq) (*llm.Batch, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.seq++
	id := fmt.Sprintf("batch_%d", f.seq)
	now := time.Now()
	b := llm.Batch{ID: id, Model: req.Model, Provider: f.name, Status: llm.BatchCompleted,
		RawStatus: "completed", Total: int64(len(req.Items)), Completed: int64(len(req.Items)),
		CreatedAt: now, CompletedAt: now, Metadata: req.Metadata}
	f.batches[id] = &fakeBatch{batch: b, items: append([]llm.BatchItem(nil), req.Items...)}
	return &b, nil
}

// GetBatch implements [llm.BatchProvider].
func (f *Fake) GetBatch(ctx context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	fb, ok := f.batches[ref.ID]
	if !ok {
		return nil, &llm.Error{Provider: f.name, StatusCode: 404, Message: "batch not found"}
	}
	b := fb.batch
	return &b, nil
}

// CancelBatch implements [llm.BatchProvider].
func (f *Fake) CancelBatch(ctx context.Context, ref llm.BatchRef) (*llm.Batch, error) {
	b, err := f.GetBatch(ctx, ref)
	if err != nil {
		return nil, err
	}
	if !b.Status.Done() {
		f.mu.Lock()
		f.batches[ref.ID].batch.Status = llm.BatchCancelled
		f.mu.Unlock()
		b.Status = llm.BatchCancelled
	}
	return b, nil
}

// BatchResults implements [llm.BatchProvider] by running each item through Chat.
func (f *Fake) BatchResults(ctx context.Context, ref llm.BatchRef) iter.Seq2[*llm.BatchResult, error] {
	return func(yield func(*llm.BatchResult, error) bool) {
		f.mu.Lock()
		fb, ok := f.batches[ref.ID]
		f.mu.Unlock()
		if !ok {
			yield(nil, &llm.Error{Provider: f.name, StatusCode: 404, Message: "batch not found"})
			return
		}
		for _, it := range fb.items {
			req := it.Chat
			req.Model = fb.batch.Model
			res := &llm.BatchResult{CustomID: it.CustomID}
			resp, err := f.Chat(ctx, req)
			if err != nil {
				e, ok := err.(*llm.Error)
				if !ok {
					e = &llm.Error{Provider: f.name, Message: err.Error()}
				}
				res.Err = e
			} else {
				res.Resp = resp
			}
			if !yield(res, nil) {
				return
			}
		}
	}
}

// UploadFile implements [llm.FileProvider].
func (f *Fake) UploadFile(ctx context.Context, req llm.FileUploadReq) (*llm.File, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	data, err := io.ReadAll(req.Reader)
	if err != nil {
		return nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.seq++
	file := llm.File{ID: fmt.Sprintf("file_%d", f.seq), Provider: f.name, Filename: req.Filename,
		MIMEType: req.MIMEType, Bytes: int64(len(data)), Purpose: req.Purpose, Status: "processed",
		CreatedAt: time.Now()}
	f.files[file.ID] = &fakeFile{file: file, data: data}
	return &file, nil
}

// GetFile implements [llm.FileProvider].
func (f *Fake) GetFile(ctx context.Context, ref llm.FileRef) (*llm.File, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	ff, ok := f.files[ref.ID]
	if !ok {
		return nil, &llm.Error{Provider: f.name, StatusCode: 404, Message: "file not found"}
	}
	file := ff.file
	return &file, nil
}

// DeleteFile implements [llm.FileProvider].
func (f *Fake) DeleteFile(ctx context.Context, ref llm.FileRef) error {
	if _, err := f.GetFile(ctx, ref); err != nil {
		return err
	}
	f.mu.Lock()
	delete(f.files, ref.ID)
	f.mu.Unlock()
	return nil
}

// FileContent implements [llm.FileProvider].
func (f *Fake) FileContent(ctx context.Context, ref llm.FileRef) (io.ReadCloser, error) {
	if _, err := f.GetFile(ctx, ref); err != nil {
		return nil, err
	}
	f.mu.Lock()
	data := f.files[ref.ID].data
	f.mu.Unlock()
	return io.NopCloser(bytes.NewReader(data)), nil
}

// fakeAudioPrefix marks audio produced by Speech.
const fakeAudioPrefix = "FAKE-AUDIO:"

// Speech implements [llm.SpeechProvider]: the audio is the text with a
// marker prefix, labelled audio/wav.
func (f *Fake) Speech(ctx context.Context, req llm.SpeechReq) (*llm.SpeechResp, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &llm.SpeechResp{Model: req.Model, Provider: f.name, Audio: []byte(fakeAudioPrefix + req.Text), MIMEType: "audio/wav",
		Usage: llm.Usage{InputTokens: int64(len(strings.Fields(req.Text)))}}, nil
}

// Transcribe implements [llm.TranscribeProvider]: audio made by Speech
// returns its text; other audio returns "transcript of N bytes".
func (f *Fake) Transcribe(ctx context.Context, req llm.TranscribeReq) (*llm.TranscribeResp, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	text := fmt.Sprintf("transcript of %d bytes", len(req.Audio))
	if t, ok := strings.CutPrefix(string(req.Audio), fakeAudioPrefix); ok {
		text = t
	}
	resp := &llm.TranscribeResp{Model: req.Model, Provider: f.name, Text: text, Language: req.Language,
		Duration: float64(len(strings.Fields(text))) / 2.5}
	if req.Timestamps {
		resp.Segments = []llm.Segment{{Start: 0, End: resp.Duration, Text: text}}
	}
	return resp, nil
}

func lastUserText(req llm.ChatReq) string {
	for i := len(req.Messages) - 1; i >= 0; i-- {
		if req.Messages[i].Role == llm.RoleUser {
			return req.Messages[i].Text()
		}
	}
	return ""
}

func countWords(req llm.ChatReq) int64 {
	var n int64
	for _, m := range req.Messages {
		n += int64(len(strings.Fields(m.Text())))
	}
	return n
}

// Rerank implements [llm.RerankProvider]: documents are scored by the share
// of query words they contain, so tests get a stable, explainable order.
func (f *Fake) Rerank(ctx context.Context, req llm.RerankReq) (*llm.RerankResp, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	want := map[string]bool{}
	for _, w := range strings.Fields(strings.ToLower(req.Query)) {
		want[w] = true
	}
	resp := &llm.RerankResp{Model: req.Model, Provider: f.name}
	for i, doc := range req.Documents {
		hit := map[string]bool{}
		for _, w := range strings.Fields(strings.ToLower(doc)) {
			if want[w] {
				hit[w] = true
			}
		}
		score := 0.0
		if len(want) > 0 {
			score = float64(len(hit)) / float64(len(want))
		}
		res := llm.RerankResult{Index: i, Score: score}
		if req.ReturnDocuments {
			res.Document = doc
		}
		resp.Results = append(resp.Results, res)
	}
	sort.SliceStable(resp.Results, func(a, b int) bool { return resp.Results[a].Score > resp.Results[b].Score })
	if req.TopN > 0 && len(resp.Results) > req.TopN {
		resp.Results = resp.Results[:req.TopN]
	}
	resp.Usage.InputTokens = int64(len(strings.Fields(req.Query)))
	resp.Usage.TotalTokens = resp.Usage.InputTokens
	return resp, nil
}

// CountTokens implements [llm.CountTokensProvider] with a fixed estimate:
// one token per four bytes of message text, rounded up, plus four per message.
func (f *Fake) CountTokens(ctx context.Context, req llm.CountTokensReq) (*llm.CountTokensResp, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var n int64
	for _, m := range req.Messages {
		n += 4 + int64((len(m.Text())+3)/4)
	}
	return &llm.CountTokensResp{Model: req.Model, Provider: f.name, InputTokens: n}, nil
}
