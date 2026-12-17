package gemini

import (
	"context"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

// Embed implements llm.EmbedProvider. TaskType is passed through
// ("RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT", "SEMANTIC_SIMILARITY", ...).
//
// API reference: https://ai.google.dev/api/embeddings
func (p *Provider) Embed(ctx context.Context, req llm.EmbedReq) (*llm.EmbedResp, error) {
	return llm.EmbedInChunks(ctx, req, p.cfg.MaxEmbedInputs, p.embedOnce)
}

func (p *Provider) embedOnce(ctx context.Context, req llm.EmbedReq) (*llm.EmbedResp, error) {
	contents := make([]*genai.Content, len(req.Inputs))
	for i, in := range req.Inputs {
		contents[i] = &genai.Content{Parts: []*genai.Part{{Text: in}}}
	}
	cfg := &genai.EmbedContentConfig{
		TaskType:    string(req.TaskType),
		HTTPOptions: p.httpOptions(req.Model, req.Header, true, req.Extra),
	}
	if req.Dimensions > 0 {
		cfg.OutputDimensionality = genai.Ptr(int32(min(req.Dimensions, 1<<20))) //nolint:gosec // bounded
	}
	r, err := p.client.Models.EmbedContent(ctx, req.Model, contents, cfg)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	resp := &llm.EmbedResp{Model: req.Model, Provider: p.cfg.Name, Vectors: make([][]float32, 0, len(r.Embeddings))}
	for _, e := range r.Embeddings {
		resp.Vectors = append(resp.Vectors, e.Values)
	}
	return resp, nil
}
