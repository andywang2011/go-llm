package qwen

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"maps"
	"net/http"

	llm "github.com/andywang2011/go-llm"
)

// OCRTask is the ocr_options.task of the Qwen-OCR models.
type OCRTask string

// OCR tasks.
const (
	OCRTextRecognition          OCRTask = "text_recognition"
	OCRKeyInformationExtraction OCRTask = "key_information_extraction"
	OCRDocumentParsing          OCRTask = "document_parsing"
	OCRTableParsing             OCRTask = "table_parsing"
	OCRFormulaRecognition       OCRTask = "formula_recognition"
	OCRMultiLanguage            OCRTask = "multi_lan"
	OCRAdvancedRecognition      OCRTask = "advanced_recognition"
)

// OCRReq asks a Qwen-OCR model (qwen3.5-ocr, qwen-vl-ocr) to read an image.
type OCRReq struct {
	Model string
	// ImageURL or Image (bytes with MIMEType) is the picture to read.
	ImageURL string
	Image    []byte
	MIMEType string
	// Task selects the recognition mode; empty uses the model's default.
	Task OCRTask
	// ResultSchema describes the fields to extract for OCRKeyInformationExtraction
	// (at most three levels deep).
	ResultSchema map[string]any
	// Prompt is an optional custom instruction.
	Prompt string
	// MinPixels and MaxPixels bound the image resolution the model sees.
	MinPixels, MaxPixels int
	// EnableRotate corrects a rotated image first.
	EnableRotate bool
	Header       http.Header
}

// OCRResp is the recognised text.
type OCRResp struct {
	// Text is the model's answer.
	Text string
	// Result is the structured ocr_result (words, key-value pairs), when the
	// task returns one.
	Result json.RawMessage
	Usage  llm.Usage
}

// OCR reads text from an image with the native Qwen-OCR API.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/specialized-models/qwen-ocr/dashscope.md
func (p *Provider) OCR(ctx context.Context, req OCRReq) (*OCRResp, error) {
	image := req.ImageURL
	if image == "" && len(req.Image) > 0 {
		mime := req.MIMEType
		if mime == "" {
			mime = "image/png"
		}
		image = "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(req.Image)
	}
	if req.Model == "" || image == "" {
		return nil, llm.InvalidRequest("qwen: OCR needs Model and an image")
	}
	img := map[string]any{"image": image}
	if req.MinPixels > 0 {
		img["min_pixels"] = req.MinPixels
	}
	if req.MaxPixels > 0 {
		img["max_pixels"] = req.MaxPixels
	}
	if req.EnableRotate {
		img["enable_rotate"] = true
	}
	content := []any{img}
	if req.Prompt != "" {
		content = append(content, map[string]any{"text": req.Prompt})
	}
	body := map[string]any{"model": req.Model, "input": map[string]any{"messages": []any{map[string]any{"role": "user", "content": content}}}}
	if req.Task != "" {
		opts := map[string]any{"task": string(req.Task)}
		if req.ResultSchema != nil {
			opts["task_config"] = map[string]any{"result_schema": req.ResultSchema}
		}
		body["parameters"] = map[string]any{"ocr_options": opts}
	}
	var out struct {
		Output struct {
			Choices []struct {
				Message struct {
					Content []struct {
						Text string `json:"text"`
					} `json:"content"`
					OCRResult json.RawMessage `json:"ocr_result"`
				} `json:"message"`
			} `json:"choices"`
			OCRResult json.RawMessage `json:"ocr_result"`
		} `json:"output"`
		Usage struct {
			In  int64 `json:"input_tokens"`
			Out int64 `json:"output_tokens"`
			Tot int64 `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := p.postJSON(ctx, pathMultimodal, req.Model, req.Header, body, &out); err != nil {
		return nil, err
	}
	resp := &OCRResp{Result: out.Output.OCRResult, Usage: llm.Usage{InputTokens: out.Usage.In, OutputTokens: out.Usage.Out, TotalTokens: out.Usage.Tot}}
	for _, c := range out.Output.Choices {
		for _, part := range c.Message.Content {
			resp.Text += part.Text
		}
		if len(resp.Result) == 0 {
			resp.Result = c.Message.OCRResult
		}
	}
	return resp, nil
}

// AudioUnderstandReq asks qwen-audio-3.1-understanding about a recording.
type AudioUnderstandReq struct {
	Model string
	// Instruction is the system-level instruction; Prompt is the question.
	Instruction string
	Prompt      string
	// AudioURL or Audio (bytes) is the recording; Format is its container
	// ("mp3", "wav", "pcm", ...) and must match the file.
	AudioURL string
	Audio    []byte
	Format   string
	// SampleRate is required for raw PCM; the default is 16000.
	SampleRate int
	Header     http.Header
}

// UnderstandAudio answers a question about speech, sound or music in a
// recording.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/audio-understanding/http-api.md
func (p *Provider) UnderstandAudio(ctx context.Context, req AudioUnderstandReq) (string, error) {
	data := req.AudioURL
	if data == "" && len(req.Audio) > 0 {
		data = "data:audio/" + req.Format + ";base64," + base64.StdEncoding.EncodeToString(req.Audio)
	}
	if req.Model == "" || data == "" || req.Format == "" {
		return "", llm.InvalidRequest("qwen: audio understanding needs Model, Format and an audio source")
	}
	body := map[string]any{"model": req.Model, "input": map[string]any{"messages": []any{map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "text", "text": req.Prompt},
		map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": data, "format": req.Format}},
	}}}}}
	if req.Instruction != "" {
		body["instruction"] = req.Instruction
	}
	if req.SampleRate > 0 {
		body["parameters"] = map[string]any{"sample_rate": req.SampleRate}
	}
	var out struct {
		Output struct {
			Choices []struct {
				Message struct {
					Content []struct {
						Text string `json:"text"`
					} `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		} `json:"output"`
	}
	if err := p.postJSON(ctx, pathMultimodal, req.Model, req.Header, body, &out); err != nil {
		return "", err
	}
	var text string
	for _, c := range out.Output.Choices {
		for _, part := range c.Message.Content {
			text += part.Text
		}
	}
	return text, nil
}

// pathMultimodalEmbedding is the native multimodal embedding endpoint.
const pathMultimodalEmbedding = "/services/embeddings/multimodal-embedding/multimodal-embedding"

// EmbedContent is one item to embed; set exactly one field.
type EmbedContent struct {
	Text  string
	Image string
	Video string
	// Images are several pictures embedded as one item.
	Images []string
}

// MultimodalEmbedReq embeds text, images and video into one vector space.
type MultimodalEmbedReq struct {
	// Model is qwen3-vl-embedding, tongyi-embedding-vision-plus, ...
	Model    string
	Contents []EmbedContent
	// Dimension, Instruct and Fusion (one fused vector for all Contents,
	// qwen3-vl-embedding only) are optional.
	Dimension int
	Instruct  string
	Fusion    bool
	Extra     map[string]any
	Header    http.Header
}

// MultimodalEmbedResp holds one vector per item (or one fused vector).
type MultimodalEmbedResp struct {
	Vectors [][]float32
	// Types is "text", "image" or "video" for each vector.
	Types []string
	Usage llm.Usage
}

// EmbedMultimodal calls the native multimodal embedding API.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/multimodal-embedding/dashscope-multimodal-embedding.md
func (p *Provider) EmbedMultimodal(ctx context.Context, req MultimodalEmbedReq) (*MultimodalEmbedResp, error) {
	if req.Model == "" || len(req.Contents) == 0 {
		return nil, llm.InvalidRequest("qwen: multimodal embedding needs Model and Contents")
	}
	contents := make([]any, len(req.Contents))
	for i, c := range req.Contents {
		item := map[string]any{}
		switch {
		case c.Text != "":
			item["text"] = c.Text
		case c.Image != "":
			item["image"] = c.Image
		case c.Video != "":
			item["video"] = c.Video
		case len(c.Images) > 0:
			item["multi_images"] = c.Images
		default:
			return nil, llm.InvalidRequest("Contents[%d] is empty", i)
		}
		contents[i] = item
	}
	params := map[string]any{}
	if req.Dimension > 0 {
		params["dimension"] = req.Dimension
	}
	if req.Instruct != "" {
		params["instruct"] = req.Instruct
	}
	if req.Fusion {
		params["enable_fusion"] = true
	}
	maps.Copy(params, req.Extra)
	body := map[string]any{"model": req.Model, "input": map[string]any{"contents": contents}}
	if len(params) > 0 {
		body["parameters"] = params
	}
	var out struct {
		Output struct {
			Embeddings []struct {
				Index     int       `json:"index"`
				Embedding []float32 `json:"embedding"`
				Type      string    `json:"type"`
			} `json:"embeddings"`
		} `json:"output"`
		Usage struct {
			In  int64 `json:"input_tokens"`
			Tot int64 `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := p.postJSON(ctx, pathMultimodalEmbedding, req.Model, req.Header, body, &out); err != nil {
		return nil, err
	}
	resp := &MultimodalEmbedResp{Usage: llm.Usage{InputTokens: out.Usage.In, TotalTokens: out.Usage.Tot}}
	for _, e := range out.Output.Embeddings {
		resp.Vectors = append(resp.Vectors, e.Embedding)
		resp.Types = append(resp.Types, e.Type)
	}
	if len(resp.Vectors) == 0 {
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "no embeddings in the response"}
	}
	return resp, nil
}

// postJSON posts body to a native path and decodes the reply into out.
func (p *Provider) postJSON(ctx context.Context, path, model string, header http.Header, body any, out any) error {
	raw, err := p.call(ctx, http.MethodPost, p.cfg.NativeBaseURL+path, model, header, body)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return &llm.Error{Provider: p.Name(), Model: model, Message: "malformed response: " + err.Error()}
	}
	return nil
}
