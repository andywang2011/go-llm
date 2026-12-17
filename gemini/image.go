package gemini

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

// GenerateImage implements llm.ImageProvider with two model families.
//
// Gemini image models (gemini-*-image*, generateContent with image output):
// text to image, and image plus text to image: Inputs are sent as reference
// images, so one call covers generation, editing and composition. These
// models return one image per call, so N > 1 makes N sequential calls.
//
// Imagen models (imagen-*, the predict endpoint): text to image only, up to
// four images per call (N), with AspectRatio ("1:1", "3:4", "4:3", "9:16",
// "16:9"), Size ("1K" or "2K"), Format ("png" or "jpeg") and Compression.
// Inputs and masks are rejected; negative prompts are appended to the prompt.
//
// API reference: https://ai.google.dev/gemini-api/docs/image-generation
func (p *Provider) GenerateImage(ctx context.Context, req llm.ImageReq) (*llm.ImageResp, error) {
	if strings.HasPrefix(req.Model, "imagen") {
		return p.generateImagen(ctx, req)
	}
	parts := make([]*genai.Part, 0, len(req.Inputs)+1)
	for i, in := range req.Inputs {
		gp, err := p.toPart(llm.Part{Type: llm.PartImage, Data: in.Data, URL: in.URL, MIMEType: in.MIMEType})
		if err != nil {
			return nil, llm.InvalidRequest("Inputs[%d]: %v", i, err)
		}
		parts = append(parts, gp)
	}
	if req.Mask != nil {
		return nil, llm.Unsupported(p.cfg.Name, "image masks (describe the edit in the prompt)")
	}
	prompt := req.Prompt
	if req.NegativePrompt != "" {
		prompt += "\n\nAvoid: " + req.NegativePrompt
	}
	parts = append(parts, &genai.Part{Text: prompt})
	contents := []*genai.Content{{Role: genai.RoleUser, Parts: parts}}
	cfg := &genai.GenerateContentConfig{
		ResponseModalities: []string{"TEXT", "IMAGE"},
		HTTPOptions:        p.httpOptions(req.Model, req.Header, true, req.Extra),
	}
	if req.AspectRatio != "" || req.Size != "" {
		cfg.ImageConfig = &genai.ImageConfig{AspectRatio: req.AspectRatio, ImageSize: req.Size}
	}
	resp := &llm.ImageResp{Model: req.Model, Provider: p.cfg.Name}
	var text []string
	for range max(req.N, 1) {
		r, err := p.client.Models.GenerateContent(ctx, req.Model, contents, cfg)
		if err != nil {
			return nil, p.wrapErr(req.Model, err)
		}
		cr := p.chatResp(req.Model, r)
		resp.Usage = resp.Usage.Add(cr.Usage)
		for _, part := range cr.Message.Parts {
			switch part.Type {
			case llm.PartImage:
				resp.Images = append(resp.Images, llm.Image{Data: part.Data, MIMEType: part.MIMEType})
			case llm.PartText:
				if part.Text != "" {
					text = append(text, part.Text)
				}
			}
		}
		if len(resp.Images) == 0 && cr.FinishReason == llm.FinishContentFilter {
			return nil, &llm.Error{Provider: p.cfg.Name, Model: req.Model, Code: "content_filter: " + cr.RawFinishReason,
				Message: "image blocked by safety filters"}
		}
	}
	resp.Text = strings.Join(text, "\n")
	if len(resp.Images) == 0 {
		return nil, &llm.Error{Provider: p.cfg.Name, Model: req.Model, Message: "model returned no image: " + truncate(resp.Text, 200)}
	}
	return resp, nil
}

// generateImagen calls the Imagen predict endpoint over plain HTTP: the SDK
// supports GenerateImages only on the enterprise backend.
func (p *Provider) generateImagen(ctx context.Context, req llm.ImageReq) (*llm.ImageResp, error) {
	if len(req.Inputs) > 0 || req.Mask != nil {
		return nil, llm.Unsupported(p.cfg.Name, "Imagen reference images and masks (use a Gemini image model such as gemini-2.5-flash-image)")
	}
	if req.N < 0 || req.N > 4 {
		return nil, llm.InvalidRequest("gemini: Imagen returns 1 to 4 images per call, got N=%d", req.N)
	}
	prompt := req.Prompt
	if req.NegativePrompt != "" {
		prompt += "\n\nAvoid: " + req.NegativePrompt
	}
	params := map[string]any{"sampleCount": max(req.N, 1)}
	if req.AspectRatio != "" {
		params["aspectRatio"] = req.AspectRatio
	}
	if req.Size != "" {
		params["imageSize"] = req.Size
	}
	switch req.Format {
	case "":
	case llm.ImagePNG, llm.ImageJPEG:
		out := map[string]any{"mimeType": "image/" + string(req.Format)}
		if req.Compression > 0 {
			out["compressionQuality"] = min(req.Compression, 100)
		}
		params["outputOptions"] = out
	default:
		return nil, llm.InvalidRequest("gemini: Imagen outputs png or jpeg, not %q", req.Format)
	}
	for k, v := range req.Extra { // personGeneration, seed, ...
		params[k] = v
	}
	body, err := json.Marshal(map[string]any{"instances": []any{map[string]any{"prompt": prompt}}, "parameters": params})
	if err != nil {
		return nil, err
	}
	url := strings.TrimRight(p.cfg.BaseURL, "/") + "/" + p.cfg.APIVersion + "/models/" + req.Model + ":predict"
	ctx, cancel := context.WithTimeout(ctx, p.cfg.Timeout)
	defer cancel()
	hr, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	hr.Header = llm.MergeHeaders(p.cfg.Headers.Clone(), p.cfg.HeaderFunc, req.Model, req.Header)
	hr.Header.Set("Content-Type", "application/json")
	hr.Header.Set("X-Goog-Api-Key", p.cfg.APIKey)
	hresp, err := p.hc.Do(hr)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	defer hresp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(hresp.Body, 64<<20))
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	if hresp.StatusCode/100 != 2 {
		var e struct {
			Error struct {
				Code    int    `json:"code"`
				Message string `json:"message"`
				Status  string `json:"status"`
			} `json:"error"`
		}
		_ = json.Unmarshal(raw, &e)
		msg := e.Error.Message
		if msg == "" {
			msg = truncate(string(raw), 300)
		}
		return nil, p.wrapErr(req.Model, genai.APIError{Code: hresp.StatusCode, Message: msg, Status: e.Error.Status})
	}
	var out struct {
		Predictions []struct {
			Bytes             string `json:"bytesBase64Encoded"`
			MIMEType          string `json:"mimeType"`
			RAIFilteredReason string `json:"raiFilteredReason"`
		} `json:"predictions"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("gemini: decode Imagen reply: %w", err)
	}
	resp := &llm.ImageResp{Model: req.Model, Provider: p.cfg.Name, Raw: raw}
	var filtered string
	for _, pr := range out.Predictions {
		if pr.Bytes == "" {
			if pr.RAIFilteredReason != "" {
				filtered = pr.RAIFilteredReason
			}
			continue
		}
		data, err := base64.StdEncoding.DecodeString(pr.Bytes)
		if err != nil {
			return nil, fmt.Errorf("gemini: decode Imagen image: %w", err)
		}
		resp.Images = append(resp.Images, llm.Image{Data: data, MIMEType: pr.MIMEType})
	}
	if len(resp.Images) == 0 {
		if filtered != "" {
			return nil, &llm.Error{Provider: p.cfg.Name, Model: req.Model, Code: "content_filter", Message: "image blocked by safety filters: " + truncate(filtered, 200)}
		}
		return nil, &llm.Error{Provider: p.cfg.Name, Model: req.Model, Message: "model returned no image"}
	}
	return resp, nil
}
