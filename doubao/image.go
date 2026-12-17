package doubao

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"

	llm "github.com/andywang2011/go-llm"
)

// GenerateImage implements llm.ImageProvider with Seedream on
// /images/generations (doubao-seedream-*). Inputs are reference images for
// image-to-image and multi-image composition (URL or bytes); N above 1 asks for
// a group of related images (sequential_image_generation, at most N, the model
// may return fewer). Size is "2K", "4K" or "WIDTHxHEIGHT". The reply holds
// download URLs, valid for about a day; set Extra["response_format"] to
// "b64_json" to get bytes. Ark adds a visible watermark by default: pass
// Extra {"watermark": false} to turn it off. Seed, guidance_scale and the other
// documented fields go through Extra. Masks, negative prompts and styles are
// not supported.
func (p *Provider) GenerateImage(ctx context.Context, req llm.ImageReq) (*llm.ImageResp, error) {
	if req.Mask != nil {
		return nil, llm.Unsupported(p.Name(), "image masks")
	}
	if req.Prompt == "" {
		return nil, llm.InvalidRequest("doubao: ImageReq.Prompt is required")
	}
	body := map[string]any{"model": req.Model, "prompt": req.Prompt}
	if req.Size != "" {
		body["size"] = req.Size
	}
	switch n := len(req.Inputs); {
	case n == 1:
		img, err := imageRef(req.Inputs[0])
		if err != nil {
			return nil, err
		}
		body["image"] = img
	case n > 1:
		imgs := make([]string, n)
		for i, in := range req.Inputs {
			img, err := imageRef(in)
			if err != nil {
				return nil, err
			}
			imgs[i] = img
		}
		body["image"] = imgs
	}
	if req.N > 1 {
		body["sequential_image_generation"] = "auto"
		body["sequential_image_generation_options"] = map[string]any{"max_images": req.N}
	}
	for k, v := range req.Extra {
		body[k] = v
	}
	var out struct {
		Model string `json:"model"`
		Data  []struct {
			URL     string `json:"url"`
			B64JSON string `json:"b64_json"`
			Size    string `json:"size"`
			Error   *struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		} `json:"data"`
		Usage struct {
			GeneratedImages int64 `json:"generated_images"`
			OutputTokens    int64 `json:"output_tokens"`
			TotalTokens     int64 `json:"total_tokens"`
		} `json:"usage"`
	}
	var raw json.RawMessage
	if err := p.doJSON(ctx, http.MethodPost, p.cfg.BaseURL, "/images/generations", req.Model, req.Header, body, &raw); err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("doubao: decode image reply: %w", err)
	}
	resp := &llm.ImageResp{Model: out.Model, Provider: p.Name(), Raw: raw,
		Usage: llm.Usage{OutputTokens: out.Usage.OutputTokens, TotalTokens: out.Usage.TotalTokens}}
	if resp.Model == "" {
		resp.Model = req.Model
	}
	var firstErr *llm.Error
	for _, d := range out.Data {
		if d.Error != nil {
			// a group may fail in part; keep the images that were made
			if firstErr == nil {
				firstErr = &llm.Error{Provider: p.Name(), Model: req.Model, Code: d.Error.Code, Message: d.Error.Message}
			}
			continue
		}
		img := llm.Image{URL: d.URL}
		if d.B64JSON != "" {
			data, err := base64.StdEncoding.DecodeString(d.B64JSON)
			if err != nil {
				return nil, fmt.Errorf("doubao: decode image data: %w", err)
			}
			img.Data = data
		}
		resp.Images = append(resp.Images, img)
	}
	if len(resp.Images) == 0 {
		if firstErr != nil {
			return nil, firstErr
		}
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "reply contains no images"}
	}
	return resp, nil
}

func imageRef(in llm.ImageInput) (string, error) {
	switch {
	case in.URL != "":
		return in.URL, nil
	case len(in.Data) > 0:
		mime := in.MIMEType
		if mime == "" {
			mime = "image/png"
		}
		return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(in.Data), nil
	}
	return "", llm.InvalidRequest("doubao: image input needs Data or URL")
}
