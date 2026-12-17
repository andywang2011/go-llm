package llm

import (
	"context"
	"net/http"
)

// RerankReq orders documents by relevance to a query, the second stage of
// retrieval after [Client.Embed] has found candidates.
type RerankReq struct {
	// Model is the rerank model or alias. Required.
	Model    string
	Provider string
	// Query is what the documents are judged against. Required.
	Query string
	// Documents are the candidates. Required; vendors cap the count (often
	// 500 to 1000) and each document's length.
	Documents []string
	// TopN returns only the best N results; 0 returns all, sorted.
	TopN int
	// ReturnDocuments copies each document text into its result.
	ReturnDocuments bool
	// Instruct tells models that accept one what relevance means for this task.
	Instruct string
	Extra    map[string]any
	Header   http.Header
}

// RerankResult is one scored document.
type RerankResult struct {
	// Index is the position of the document in RerankReq.Documents.
	Index int
	// Score is the vendor's relevance score; higher is better. Scales differ
	// between models, so compare scores within one response only.
	Score float64
	// Document is set when RerankReq.ReturnDocuments is true.
	Document string
}

// RerankResp lists results best first.
type RerankResp struct {
	Model    string
	Provider string
	Results  []RerankResult
	Usage    Usage
}

// Rerank implements [Client].
func (c *client) Rerank(ctx context.Context, req RerankReq) (*RerankResp, error) {
	if req.Model == "" && req.Provider == "" {
		return nil, InvalidRequest("Model is required")
	}
	if req.Query == "" {
		return nil, InvalidRequest("Query is required")
	}
	if len(req.Documents) == 0 {
		return nil, InvalidRequest("Documents is empty")
	}
	if req.TopN < 0 {
		return nil, InvalidRequest("TopN must not be negative")
	}
	return invoke(ctx, c, OpRerank, req.Model, req.Provider, CapRerank, retryAll,
		func(p Provider, model string) (*RerankResp, error) {
			r := req
			r.Model = model
			resp, err := p.(RerankProvider).Rerank(ctx, r)
			if err != nil {
				return nil, err
			}
			for _, res := range resp.Results {
				if res.Index < 0 || res.Index >= len(req.Documents) {
					return nil, &Error{Provider: p.Name(), Model: model, Message: "rerank result index out of range"}
				}
			}
			if resp.Provider == "" {
				resp.Provider = p.Name()
			}
			return resp, nil
		},
		func(r *RerankResp) Usage { return r.Usage })
}
