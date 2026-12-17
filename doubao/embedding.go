package doubao

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"

	llm "github.com/andywang2011/go-llm"
)

const pathEmbeddings = "/embeddings/multimodal"

// EmbedPart is one piece of a multimodal embedding input.
type EmbedPart struct {
	// Text is a text piece.
	Text string
	// ImageURL is an image URL or a data:image/...;base64 URL.
	ImageURL string
	// VideoURL is a video URL (mp4, avi or mov, up to 50 MB, no audio).
	VideoURL string
}

// IsMultimodalEmbedModel reports whether model is one of Ark's multimodal
// embedding models (the name contains "vision"), which use
// /embeddings/multimodal instead of /embeddings.
func IsMultimodalEmbedModel(model string) bool { return strings.Contains(model, "vision") }

// Embed implements llm.EmbedProvider. Text models (doubao-embedding,
// doubao-embedding-large, ...) use POST /embeddings with a batch of strings,
// split at Config.MaxEmbedInputs. Multimodal models (the name contains
// "vision", see [IsMultimodalEmbedModel]) use /embeddings/multimodal, where
// one call returns one vector, so each input is embedded in its own call (at
// most Config.EmbedConcurrency at a time); Dimensions must then be 1024 or
// 2048 (default 2048). TaskType is ignored; set Extra["instructions"] to steer
// the multimodal embedding for retrieval.
//
// API reference: https://doubao.apifox.cn/265901295e0 (text),
// https://doubao.apifox.cn/265905075e0 (multimodal)
func (p *Provider) Embed(ctx context.Context, req llm.EmbedReq) (*llm.EmbedResp, error) {
	if !IsMultimodalEmbedModel(req.Model) {
		return p.inner.Embed(ctx, req)
	}
	if req.Dimensions != 0 && req.Dimensions != 1024 && req.Dimensions != 2048 {
		return nil, llm.InvalidRequest("doubao: Dimensions must be 1024 or 2048, got %d", req.Dimensions)
	}
	type result struct {
		vec   []float32
		usage llm.Usage
		err   error
	}
	results := make([]result, len(req.Inputs))
	var firstErr error // the real failure: later "context canceled" errors are its echo
	var errOnce sync.Once
	sem := make(chan struct{}, p.cfg.EmbedConcurrency)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var wg sync.WaitGroup
	for i, in := range req.Inputs {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			vec, u, err := p.embedOne(ctx, req.Model, []EmbedPart{{Text: in}}, req.Dimensions, req.Extra, req.Header)
			results[i] = result{vec, u, err}
			if err != nil {
				errOnce.Do(func() { firstErr = err })
				cancel()
			}
		}()
	}
	wg.Wait()
	resp := &llm.EmbedResp{Model: req.Model, Provider: p.Name(), Vectors: make([][]float32, len(results))}
	if firstErr != nil {
		return nil, firstErr
	}
	for i, r := range results {
		resp.Vectors[i] = r.vec
		resp.Usage = resp.Usage.Add(r.usage)
	}
	return resp, nil
}

// EmbedParts embeds text, images and video together into one vector, for
// cross-modal search: a text query lands near the images it describes.
//
// API reference: https://doubao.apifox.cn/265905075e0
func (p *Provider) EmbedParts(ctx context.Context, model string, parts []EmbedPart, dimensions int) ([]float32, error) {
	if len(parts) == 0 {
		return nil, llm.InvalidRequest("doubao: EmbedParts needs at least one part")
	}
	if dimensions != 0 && dimensions != 1024 && dimensions != 2048 {
		return nil, llm.InvalidRequest("doubao: dimensions must be 1024 or 2048, got %d", dimensions)
	}
	vec, _, err := p.embedOne(ctx, model, parts, dimensions, nil, nil)
	return vec, err
}

func (p *Provider) embedOne(ctx context.Context, model string, parts []EmbedPart, dims int, extra map[string]any, header http.Header) ([]float32, llm.Usage, error) {
	input := make([]any, 0, len(parts))
	for _, part := range parts {
		switch {
		case part.Text != "":
			input = append(input, map[string]any{"type": "text", "text": part.Text})
		case part.ImageURL != "":
			input = append(input, map[string]any{"type": "image_url", "image_url": map[string]any{"url": part.ImageURL}})
		case part.VideoURL != "":
			input = append(input, map[string]any{"type": "video_url", "video_url": map[string]any{"url": part.VideoURL}})
		default:
			return nil, llm.Usage{}, llm.InvalidRequest("doubao: empty embedding input")
		}
	}
	body := map[string]any{"model": model, "input": input, "encoding_format": "float"}
	if dims > 0 {
		body["dimensions"] = dims
	}
	for k, v := range extra {
		body[k] = v
	}
	var out struct {
		// Ark documents data as one object (or a list); each item may carry
		// its own usage, and the embedding may be one vector or a list of them.
		Data  json.RawMessage `json:"data"`
		Usage usageWire       `json:"usage"`
	}
	if err := p.doJSON(ctx, http.MethodPost, p.cfg.BaseURL, pathEmbeddings, model, header, body, &out); err != nil {
		return nil, llm.Usage{}, err
	}
	type item struct {
		Embedding json.RawMessage `json:"embedding"`
		Usage     usageWire       `json:"usage"`
	}
	var it item
	if err := json.Unmarshal(out.Data, &it); err != nil {
		var list []item
		if err2 := json.Unmarshal(out.Data, &list); err2 != nil || len(list) == 0 {
			return nil, llm.Usage{}, &llm.Error{Provider: p.Name(), Model: model, Message: fmt.Sprintf("unexpected embedding reply: %.200s", out.Data)}
		}
		it = list[0]
	}
	var one struct{ Embedding []float32 }
	if err := json.Unmarshal(it.Embedding, &one.Embedding); err != nil {
		var nested [][]float32
		if err2 := json.Unmarshal(it.Embedding, &nested); err2 != nil || len(nested) == 0 {
			return nil, llm.Usage{}, &llm.Error{Provider: p.Name(), Model: model, Message: "unexpected embedding shape in reply"}
		}
		one.Embedding = nested[0]
	}
	usage := out.Usage
	if usage.PromptTokens == 0 && usage.TotalTokens == 0 {
		usage = it.Usage
	}
	if len(one.Embedding) == 0 {
		return nil, llm.Usage{}, &llm.Error{Provider: p.Name(), Model: model, Message: "empty embedding in reply"}
	}
	return one.Embedding, llm.Usage{InputTokens: usage.PromptTokens, TotalTokens: max(usage.TotalTokens, usage.PromptTokens)}, nil
}

type usageWire struct {
	PromptTokens int64 `json:"prompt_tokens"`
	TotalTokens  int64 `json:"total_tokens"`
}
