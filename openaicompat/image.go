package openaicompat

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/packages/param"
)

// maxInputImage caps an edit input downloaded from a URL.
const maxInputImage = 50 << 20

// GenerateImage implements llm.ImageProvider: /images/generations without
// inputs, /images/edits (multipart) with inputs and an optional mask. Inputs
// given only as URLs are downloaded first (at most 50 MiB each).
//
// API reference: https://platform.openai.com/docs/api-reference/images/create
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
		params.Background = sdk.ImageGenerateParamsBackground(req.Background)
		params.Moderation = sdk.ImageGenerateParamsModeration(req.Moderation)
		params.Style = sdk.ImageGenerateParamsStyle(req.Style)
		if req.Compression > 0 {
			params.OutputCompression = param.NewOpt(int64(req.Compression))
		}
		if len(req.Extra) > 0 {
			params.SetExtraFields(req.Extra)
		}
		r, err = p.images.Generate(ctx, params, opts...)
	} else {
		params := sdk.ImageEditParams{Prompt: req.Prompt, Model: req.Model}
		files := make([]io.Reader, 0, len(req.Inputs))
		for i, in := range req.Inputs {
			if len(in.Data) == 0 {
				if in, err = p.download(ctx, in); err != nil {
					return nil, fmt.Errorf("Inputs[%d]: %w", i, err)
				}
			}
			files = append(files, sdk.File(bytes.NewReader(in.Data), defaultName(in.Filename, fmt.Sprintf("image-%d.png", i)), defaultName(in.MIMEType, "image/png")))
		}
		params.Image = sdk.ImageEditParamsImageUnion{OfFileArray: files}
		if m := req.Mask; m != nil {
			if len(m.Data) == 0 {
				dm, err := p.download(ctx, *m)
				if err != nil {
					return nil, fmt.Errorf("Mask: %w", err)
				}
				m = &dm
			}
			params.Mask = sdk.File(bytes.NewReader(m.Data), defaultName(m.Filename, "mask.png"), defaultName(m.MIMEType, "image/png"))
		}
		if req.N > 0 {
			params.N = param.NewOpt(int64(req.N))
		}
		params.Size = sdk.ImageEditParamsSize(req.Size)
		params.Quality = sdk.ImageEditParamsQuality(req.Quality)
		params.OutputFormat = sdk.ImageEditParamsOutputFormat(req.Format)
		params.Background = sdk.ImageEditParamsBackground(req.Background)
		params.Moderation = sdk.ImageEditParamsModeration(req.Moderation)
		params.InputFidelity = sdk.ImageEditParamsInputFidelity(req.InputFidelity)
		if req.Compression > 0 {
			params.OutputCompression = param.NewOpt(int64(req.Compression))
		}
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
	mime := "image/" + defaultName(string(r.OutputFormat), defaultName(string(req.Format), string(llm.ImagePNG)))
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

// download fetches an input image given by URL. It uses the provider's HTTP
// client but none of its credentials or headers.
func (p *Provider) download(ctx context.Context, in llm.ImageInput) (llm.ImageInput, error) {
	if !strings.HasPrefix(in.URL, "https://") && !strings.HasPrefix(in.URL, "http://") {
		return in, llm.InvalidRequest("image needs Data or an http(s) URL")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, in.URL, nil)
	if err != nil {
		return in, llm.InvalidRequest("image URL: %v", err)
	}
	resp, err := p.hc.Do(req)
	if err != nil {
		return in, fmt.Errorf("download image: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return in, fmt.Errorf("download image: %s", resp.Status)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxInputImage+1))
	if err != nil {
		return in, fmt.Errorf("download image: %w", err)
	}
	if len(b) > maxInputImage {
		return in, llm.InvalidRequest("image at %s is larger than %d bytes", in.URL, maxInputImage)
	}
	in.Data = b
	if in.MIMEType == "" {
		in.MIMEType = strings.TrimSpace(strings.Split(resp.Header.Get("Content-Type"), ";")[0])
		if !strings.HasPrefix(in.MIMEType, "image/") {
			in.MIMEType = http.DetectContentType(b)
		}
	}
	if in.Filename == "" {
		in.Filename = "image" + map[string]string{"image/jpeg": ".jpg", "image/webp": ".webp"}[in.MIMEType]
		if in.Filename == "image" {
			in.Filename = "image.png"
		}
	}
	return in, nil
}
