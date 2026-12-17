package gemini

import (
	"context"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

// GenerateImage implements llm.ImageProvider with Gemini image models
// (generateContent with image output). Inputs are sent as reference images,
// so one call covers generation and editing. These models return one image
// per call, so N > 1 makes N sequential calls. Imagen models are not
// available on the Gemini Developer API through the SDK and are not supported.
//
// API reference: https://ai.google.dev/gemini-api/docs/image-generation
func (p *Provider) GenerateImage(ctx context.Context, req llm.ImageReq) (*llm.ImageResp, error) {
	if strings.HasPrefix(req.Model, "imagen") {
		return nil, llm.Unsupported(p.cfg.Name, "Imagen models (use a Gemini image model such as gemini-2.5-flash-image)")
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
