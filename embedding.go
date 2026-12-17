package llm

import (
	"context"
	"fmt"
	"math"
	"net/http"
)

// EmbedTaskType tells the embedding model what the vectors are for.
type EmbedTaskType string

// Embedding task types.
const (
	TaskRetrievalQuery     EmbedTaskType = "RETRIEVAL_QUERY"
	TaskRetrievalDocument  EmbedTaskType = "RETRIEVAL_DOCUMENT"
	TaskSemanticSimilarity EmbedTaskType = "SEMANTIC_SIMILARITY"
	TaskClassification     EmbedTaskType = "CLASSIFICATION"
	TaskClustering         EmbedTaskType = "CLUSTERING"
	TaskQuestionAnswering  EmbedTaskType = "QUESTION_ANSWERING"
	TaskFactVerification   EmbedTaskType = "FACT_VERIFICATION"
	TaskCodeRetrievalQuery EmbedTaskType = "CODE_RETRIEVAL_QUERY"
)

// EmbedReq asks for one embedding vector per input text.
type EmbedReq struct {
	// Model is the embedding model or alias. Required.
	Model    string
	Provider string
	// Inputs are the texts to embed. Vendors cap the count per call (often
	// 10 to 2048); split larger sets with [Chunk].
	Inputs []string
	// Dimensions truncates vectors for models that support it; 0 is the default.
	Dimensions int
	// TaskType is a retrieval hint for vendors that take one (Gemini).
	// Others ignore it.
	TaskType EmbedTaskType
	Extra    map[string]any
	Header   http.Header
}

// EmbedResp holds one vector per input, in input order.
type EmbedResp struct {
	Model    string
	Provider string
	Vectors  [][]float32
	Usage    Usage
}

// EmbedInChunks is for provider authors: it calls fn with at most size
// inputs at a time, in order, and joins the vectors and usage. size <= 0 or a
// request that fits makes a single call. A chunk that returns the wrong
// number of vectors fails the whole request.
func EmbedInChunks(ctx context.Context, req EmbedReq, size int,
	fn func(ctx context.Context, req EmbedReq) (*EmbedResp, error)) (*EmbedResp, error) {
	if size <= 0 || len(req.Inputs) <= size {
		return fn(ctx, req)
	}
	var out *EmbedResp
	for _, part := range Chunk(req.Inputs, size) {
		r := req
		r.Inputs = part
		resp, err := fn(ctx, r)
		if err != nil {
			return nil, err
		}
		if len(resp.Vectors) != len(part) {
			return nil, &Error{Provider: resp.Provider, Model: req.Model,
				Message: fmt.Sprintf("got %d vectors for %d inputs", len(resp.Vectors), len(part))}
		}
		if out == nil {
			out = &EmbedResp{Model: resp.Model, Provider: resp.Provider, Vectors: make([][]float32, 0, len(req.Inputs))}
		}
		out.Vectors = append(out.Vectors, resp.Vectors...)
		out.Usage = out.Usage.Add(resp.Usage)
	}
	return out, nil
}

// CosineSimilarity returns the cosine of the angle between a and b, in
// [-1, 1]; 0 when either is empty or zero or the lengths differ.
func CosineSimilarity(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// Chunk splits items into consecutive slices of at most size elements, for
// per-call input limits (embeddings) and per-batch request limits.
func Chunk[T any](items []T, size int) [][]T {
	if size <= 0 || len(items) == 0 {
		if len(items) == 0 {
			return nil
		}
		return [][]T{items}
	}
	out := make([][]T, 0, (len(items)+size-1)/size)
	for len(items) > size {
		out = append(out, items[:size:size])
		items = items[size:]
	}
	return append(out, items)
}

// Embed implements [Client].
func (c *client) Embed(ctx context.Context, req EmbedReq) (*EmbedResp, error) {
	if req.Model == "" && req.Provider == "" {
		return nil, InvalidRequest("Model is required")
	}
	if len(req.Inputs) == 0 {
		return nil, InvalidRequest("Inputs is empty")
	}
	return invoke(ctx, c, OpEmbed, req.Model, req.Provider, CapEmbed, retryAll,
		func(p Provider, model string) (*EmbedResp, error) {
			r := req
			r.Model = model
			resp, err := p.(EmbedProvider).Embed(ctx, r)
			if err != nil {
				return nil, err
			}
			if len(resp.Vectors) != len(req.Inputs) {
				return nil, &Error{Provider: p.Name(), Model: model,
					Message: "embedding count does not match input count"}
			}
			if resp.Provider == "" {
				resp.Provider = p.Name()
			}
			return resp, nil
		},
		func(r *EmbedResp) Usage { return r.Usage })
}
