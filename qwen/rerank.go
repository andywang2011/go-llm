package qwen

import (
	"context"
	"encoding/json"
	"maps"
	"net/http"

	llm "github.com/andywang2011/go-llm"
)

// pathRerank is the native text rerank endpoint, relative to NativeBaseURL.
const pathRerank = "/services/rerank/text-rerank/text-rerank"

// maxRerankDocuments is the per-call document limit of the text rerank models.
const maxRerankDocuments = 500

var _ llm.RerankProvider = (*Provider)(nil)

// Rerank implements llm.RerankProvider with the native text rerank API
// (qwen3-rerank, gte-rerank-v2). Instruct (qwen3-rerank) describes what
// relevance means, in English; extra fields go to the "parameters" object.
// Up to 500 documents of at most 4000 tokens each; the request as a whole is
// limited to 120000 tokens (30000 for gte-rerank-v2), and over-limit requests
// fail with HTTP 400 instead of truncating. Scores are comparable within one
// response only. The multimodal qwen3-vl-rerank model needs image and video
// documents and is not covered: call it with the SDK or a custom provider.
//
// API reference: https://www.alibabacloud.com/help/en/model-studio/text-rerank-api
func (p *Provider) Rerank(ctx context.Context, req llm.RerankReq) (*llm.RerankResp, error) {
	if len(req.Documents) > maxRerankDocuments {
		return nil, llm.InvalidRequest("qwen: rerank takes at most %d documents per call, got %d", maxRerankDocuments, len(req.Documents))
	}
	params := map[string]any{}
	if req.TopN > 0 {
		params["top_n"] = req.TopN
	}
	if req.ReturnDocuments {
		params["return_documents"] = true
	}
	if req.Instruct != "" {
		params["instruct"] = req.Instruct
	}
	maps.Copy(params, req.Extra)
	body := map[string]any{
		"model": req.Model,
		"input": map[string]any{"query": req.Query, "documents": req.Documents},
	}
	if len(params) > 0 {
		body["parameters"] = params
	}
	raw, err := p.call(ctx, http.MethodPost, p.cfg.NativeBaseURL+pathRerank, req.Model, req.Header, body)
	if err != nil {
		return nil, err
	}
	var out struct {
		Output struct {
			Results []struct {
				Index    int     `json:"index"`
				Score    float64 `json:"relevance_score"`
				Document struct {
					Text string `json:"text"`
				} `json:"document"`
			} `json:"results"`
		} `json:"output"`
		Usage struct {
			TotalTokens int64 `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "decode rerank reply: " + err.Error()}
	}
	resp := &llm.RerankResp{Model: req.Model, Provider: p.Name(),
		Usage: llm.Usage{InputTokens: out.Usage.TotalTokens, TotalTokens: out.Usage.TotalTokens}}
	for _, r := range out.Output.Results {
		res := llm.RerankResult{Index: r.Index, Score: r.Score, Document: r.Document.Text}
		if req.ReturnDocuments && res.Document == "" && r.Index >= 0 && r.Index < len(req.Documents) {
			res.Document = req.Documents[r.Index]
		}
		resp.Results = append(resp.Results, res)
	}
	return resp, nil
}
