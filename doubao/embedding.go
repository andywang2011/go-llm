package doubao

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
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

// Embed implements llm.EmbedProvider with the multimodal embedding endpoint
// (doubao-embedding-vision). Ark has no text-only endpoint, and one call
// returns one vector, so each input is embedded in its own call (at most
// Config.EmbedConcurrency at a time). Dimensions must be 1024 or 2048
// (default 2048). TaskType is ignored; set Extra["instructions"] to steer the
// embedding for retrieval.
func (p *Provider) Embed(ctx context.Context, req llm.EmbedReq) (*llm.EmbedResp, error) {
	if req.Dimensions != 0 && req.Dimensions != 1024 && req.Dimensions != 2048 {
		return nil, llm.InvalidRequest("doubao: Dimensions must be 1024 or 2048, got %d", req.Dimensions)
	}
	type result struct {
		vec   []float32
		usage llm.Usage
		err   error
	}
	results := make([]result, len(req.Inputs))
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
				cancel()
			}
		}()
	}
	wg.Wait()
	resp := &llm.EmbedResp{Model: req.Model, Provider: p.Name(), Vectors: make([][]float32, len(results))}
	for i, r := range results {
		if r.err != nil {
			return nil, r.err
		}
		resp.Vectors[i] = r.vec
		resp.Usage = resp.Usage.Add(r.usage)
	}
	return resp, nil
}

// EmbedParts embeds text, images and video together into one vector, for
// cross-modal search: a text query lands near the images it describes.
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
		// Ark documents data as one object; accept a one-element list too.
		Data  json.RawMessage `json:"data"`
		Usage struct {
			PromptTokens int64 `json:"prompt_tokens"`
			TotalTokens  int64 `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := p.doJSON(ctx, http.MethodPost, p.cfg.BaseURL, pathEmbeddings, model, header, body, &out); err != nil {
		return nil, llm.Usage{}, err
	}
	var one struct {
		Embedding []float32 `json:"embedding"`
	}
	if err := json.Unmarshal(out.Data, &one); err != nil {
		var list []struct {
			Embedding []float32 `json:"embedding"`
		}
		if err2 := json.Unmarshal(out.Data, &list); err2 != nil || len(list) == 0 {
			return nil, llm.Usage{}, &llm.Error{Provider: p.Name(), Model: model, Message: fmt.Sprintf("unexpected embedding reply: %.200s", out.Data)}
		}
		one.Embedding = list[0].Embedding
	}
	if len(one.Embedding) == 0 {
		return nil, llm.Usage{}, &llm.Error{Provider: p.Name(), Model: model, Message: "empty embedding in reply"}
	}
	return one.Embedding, llm.Usage{InputTokens: out.Usage.PromptTokens, TotalTokens: max(out.Usage.TotalTokens, out.Usage.PromptTokens)}, nil
}
