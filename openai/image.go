package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"io"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/packages/param"
)

// GenerateImage implements llm.ImageProvider: /images/generations without
// inputs, /images/edits (multipart) with inputs. Edit inputs must be bytes.
func (p *Provider) GenerateImage(ctx context.Context, req llm.ImageReq) (*llm.ImageResp, error) {
	opts := p.timed(p.RequestOptions(req.Model, req.Header))
	var (
		r   *sdk.ImagesResponse
		err error
	)
	if len(req.Inputs) == 0 {
		params := sdk.ImageGenerateParams{Prompt: req.Prompt, Model: req.Model}
		if req.N > 0 {
			params.N = param.NewOpt(int64(req.N))
		}
		params.Size = sdk.ImageGenerateParamsSize(req.Size)
		params.Quality = sdk.ImageGenerateParamsQuality(req.Quality)
		params.OutputFormat = sdk.ImageGenerateParamsOutputFormat(req.Format)
		if len(req.Extra) > 0 {
			params.SetExtraFields(req.Extra)
		}
		r, err = p.images.Generate(ctx, params, opts...)
	} else {
		params := sdk.ImageEditParams{Prompt: req.Prompt, Model: req.Model}
		files := make([]io.Reader, 0, len(req.Inputs))
		for i, in := range req.Inputs {
			if len(in.Data) == 0 {
				return nil, llm.InvalidRequest("Inputs[%d]: OpenAI image edits need Data, not a URL", i)
			}
			files = append(files, sdk.File(bytes.NewReader(in.Data), defaultName(in.Filename, fmt.Sprintf("image-%d.png", i)), defaultName(in.MIMEType, "image/png")))
		}
		params.Image = sdk.ImageEditParamsImageUnion{OfFileArray: files}
		if m := req.Mask; m != nil {
			if len(m.Data) == 0 {
				return nil, llm.InvalidRequest("Mask needs Data")
			}
			params.Mask = sdk.File(bytes.NewReader(m.Data), defaultName(m.Filename, "mask.png"), defaultName(m.MIMEType, "image/png"))
		}
		if req.N > 0 {
			params.N = param.NewOpt(int64(req.N))
		}
		params.Size = sdk.ImageEditParamsSize(req.Size)
		params.Quality = sdk.ImageEditParamsQuality(req.Quality)
		params.OutputFormat = sdk.ImageEditParamsOutputFormat(req.Format)
		if len(req.Extra) > 0 {
			params.SetExtraFields(req.Extra)
		}
		r, err = p.images.Edit(ctx, params, opts...)
	}
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	return p.imageResp(req, r)
}

func (p *Provider) imageResp(req llm.ImageReq, r *sdk.ImagesResponse) (*llm.ImageResp, error) {
	resp := &llm.ImageResp{
		Model:    defaultName(r.Model, req.Model),
		Provider: p.cfg.Name,
		Usage: llm.Usage{
			InputTokens:  r.Usage.InputTokens,
			OutputTokens: r.Usage.OutputTokens,
			TotalTokens:  r.Usage.TotalTokens,
		},
	}
	mime := "image/" + defaultName(string(r.OutputFormat), defaultName(req.Format, "png"))
	if mime == "image/jpg" {
		mime = "image/jpeg"
	}
	for i, d := range r.Data {
		img := llm.Image{URL: d.URL, RevisedPrompt: d.RevisedPrompt}
		if d.B64JSON != "" {
			b, err := base64.StdEncoding.DecodeString(d.B64JSON)
			if err != nil {
				return nil, &llm.Error{Provider: p.cfg.Name, Model: req.Model, Message: fmt.Sprintf("image %d: bad base64: %v", i, err)}
			}
			img.Data, img.MIMEType = b, mime
		}
		resp.Images = append(resp.Images, img)
	}
	return resp, nil
}
