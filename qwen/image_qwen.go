package qwen

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"maps"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
)

// pathMultimodal is the synchronous multimodal generation endpoint, used by
// the Qwen-Image models for text to image and image editing.
const pathMultimodal = "/services/aigc/multimodal-generation/generation"

// maxQwenImageInputs is how many images one edit request may carry.
const maxQwenImageInputs = 3

func isQwenImage(model string) bool { return strings.HasPrefix(model, "qwen-image") }

// generateQwenImage runs a Qwen-Image model: text to image without Inputs,
// editing with one to three Inputs. The call is synchronous and the images are
// returned as URLs that expire after about 24 hours.
//
// API reference: https://www.alibabacloud.com/help/en/model-studio/qwen-image-api
// and https://www.alibabacloud.com/help/en/model-studio/qwen-image-edit-api
func (p *Provider) generateQwenImage(ctx context.Context, req llm.ImageReq) (*llm.ImageResp, error) {
	if len(req.Inputs) > maxQwenImageInputs {
		return nil, llm.InvalidRequest("qwen-image edits take at most %d input images", maxQwenImageInputs)
	}
	if req.Mask != nil {
		return nil, llm.InvalidRequest("qwen-image edits do not take a mask; describe the change in the prompt")
	}
	content := make([]any, 0, len(req.Inputs)+1)
	for i, in := range req.Inputs {
		switch {
		case in.URL != "":
			content = append(content, map[string]any{"image": in.URL})
		case len(in.Data) > 0:
			mime := in.MIMEType
			if mime == "" {
				mime = "image/png"
			}
			content = append(content, map[string]any{"image": "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(in.Data)})
		default:
			return nil, llm.InvalidRequest("Inputs[%d] needs URL or Data", i)
		}
	}
	content = append(content, map[string]any{"text": req.Prompt})
	params := map[string]any{}
	if req.N > 0 {
		params["n"] = req.N
	}
	if req.NegativePrompt != "" {
		params["negative_prompt"] = req.NegativePrompt
	}
	if req.Size != "" {
		params["size"] = strings.ReplaceAll(req.Size, "x", "*")
	}
	maps.Copy(params, req.Extra)
	body := map[string]any{"model": req.Model, "input": map[string]any{"messages": []any{map[string]any{"role": "user", "content": content}}}}
	if len(params) > 0 {
		body["parameters"] = params
	}
	raw, err := p.call(ctx, http.MethodPost, p.cfg.NativeBaseURL+pathMultimodal, req.Model, req.Header, body)
	if err != nil {
		return nil, err
	}
	var out struct {
		Output struct {
			Choices []struct {
				Message struct {
					Content []struct {
						Image string `json:"image"`
					} `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		} `json:"output"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "malformed response: " + err.Error()}
	}
	resp := &llm.ImageResp{Model: req.Model, Provider: p.Name(), Raw: raw}
	for _, c := range out.Output.Choices {
		for _, part := range c.Message.Content {
			if part.Image != "" {
				resp.Images = append(resp.Images, llm.Image{URL: part.Image})
			}
		}
	}
	if len(resp.Images) == 0 {
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "no image in the response"}
	}
	return resp, nil
}
