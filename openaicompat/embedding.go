package openaicompat

import (
	"context"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/packages/param"
)

// Embed implements llm.EmbedProvider. TaskType is ignored. Requests with
// more than Config.MaxEmbedInputs inputs are split into several calls whose
// vectors and usage are joined in input order.
//
// API reference: https://platform.openai.com/docs/api-reference/embeddings/create
func (p *Provider) Embed(ctx context.Context, req llm.EmbedReq) (*llm.EmbedResp, error) {
	return llm.EmbedInChunks(ctx, req, p.cfg.MaxEmbedInputs, p.embedOnce)
}

func (p *Provider) embedOnce(ctx context.Context, req llm.EmbedReq) (*llm.EmbedResp, error) {
	params := sdk.EmbeddingNewParams{
		Model:          req.Model,
		Input:          sdk.EmbeddingNewParamsInputUnion{OfArrayOfStrings: req.Inputs},
		EncodingFormat: sdk.EmbeddingNewParamsEncodingFormatFloat,
	}
	if req.Dimensions > 0 {
		params.Dimensions = param.NewOpt(int64(req.Dimensions))
	}
	if len(req.Extra) > 0 {
		params.SetExtraFields(req.Extra)
	}
	r, err := p.embeddings.New(ctx, params, p.timed(p.RequestOptions(req.Model, req.Header))...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	resp := &llm.EmbedResp{
		Model:    r.Model,
		Provider: p.cfg.Name,
		Vectors:  make([][]float32, len(r.Data)),
		Usage:    llm.Usage{InputTokens: r.Usage.PromptTokens, TotalTokens: r.Usage.TotalTokens},
	}
	for i, d := range r.Data {
		idx := int(d.Index)
		if idx < 0 || idx >= len(resp.Vectors) {
			idx = i
		}
		src := d.Embedding.OfFloatArray
		v := make([]float32, len(src))
		for j, x := range src {
			v[j] = float32(x)
		}
		resp.Vectors[idx] = v
	}
	return resp, nil
}
