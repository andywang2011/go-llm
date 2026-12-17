package qwen

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"strings"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// Native image API paths, relative to NativeBaseURL.
const (
	pathText2Image  = "/services/aigc/text2image/image-synthesis"
	pathImage2Image = "/services/aigc/image2image/image-synthesis"
	pathTask        = "/tasks/"
	// maxNativeBody caps a native API response.
	maxNativeBody = 4 << 20
)

// GenerateImage implements llm.ImageProvider: submit, then poll until the
// task finishes or ctx ends. Images are returned as URLs.
func (p *Provider) GenerateImage(ctx context.Context, req llm.ImageReq) (*llm.ImageResp, error) {
	task, err := p.SubmitImage(ctx, req)
	if err != nil {
		return nil, err
	}
	ref := task.Ref()
	ref.Model = req.Model
	for !task.Status.Done() {
		t := time.NewTimer(p.cfg.ImagePollInterval)
		select {
		case <-ctx.Done():
			t.Stop()
			return nil, fmt.Errorf("qwen: waiting for image task %s: %w", task.ID, ctx.Err())
		case <-t.C:
		}
		next, err := p.GetImageTask(ctx, ref)
		if err != nil {
			return nil, err
		}
		task = next
	}
	switch task.Status {
	case llm.TaskSucceeded:
		return &llm.ImageResp{Model: req.Model, Provider: p.Name(), Images: task.Images, Raw: task.Raw}, nil
	case llm.TaskFailed:
		return nil, task.Err
	}
	return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "image task ended as " + task.RawStatus}
}

// SubmitImage implements llm.ImageTaskProvider.
func (p *Provider) SubmitImage(ctx context.Context, req llm.ImageReq) (*llm.ImageTask, error) {
	input := map[string]any{"prompt": req.Prompt}
	if req.NegativePrompt != "" {
		input["negative_prompt"] = req.NegativePrompt
	}
	params := map[string]any{}
	if req.N > 0 {
		params["n"] = req.N
	}
	if req.Size != "" {
		params["size"] = strings.ReplaceAll(req.Size, "x", "*")
	}
	extra := maps.Clone(req.Extra)
	path := pathText2Image
	if len(req.Inputs) > 0 {
		path = pathImage2Image
		fn, _ := extra["function"].(string)
		if fn == "" {
			return nil, llm.InvalidRequest(`qwen image edits need Extra["function"] (for example "description_edit")`)
		}
		delete(extra, "function")
		input["function"] = fn
		if req.Inputs[0].URL == "" {
			return nil, llm.InvalidRequest("qwen image edits need Inputs[0].URL")
		}
		input["base_image_url"] = req.Inputs[0].URL
		if req.Mask != nil {
			if req.Mask.URL == "" {
				return nil, llm.InvalidRequest("qwen image edits need Mask.URL")
			}
			input["mask_image_url"] = req.Mask.URL
		}
	}
	maps.Copy(params, extra)
	body := map[string]any{"model": req.Model, "input": input}
	if len(params) > 0 {
		body["parameters"] = params
	}
	var out taskResp
	h := http.Header{"X-Dashscope-Async": {"enable"}}
	if err := p.native(ctx, http.MethodPost, path, req.Model, mergeHeader(h, req.Header), body, &out); err != nil {
		return nil, err
	}
	return p.task(req.Model, &out), nil
}

// GetImageTask implements llm.ImageTaskProvider.
func (p *Provider) GetImageTask(ctx context.Context, ref llm.TaskRef) (*llm.ImageTask, error) {
	var out taskResp
	if err := p.native(ctx, http.MethodGet, pathTask+ref.ID, ref.Model, nil, nil, &out); err != nil {
		return nil, err
	}
	return p.task(ref.Model, &out), nil
}

// taskResp is the native task envelope.
type taskResp struct {
	RequestID string `json:"request_id"`
	Code      string `json:"code"`
	Message   string `json:"message"`
	Output    struct {
		TaskID     string `json:"task_id"`
		TaskStatus string `json:"task_status"`
		SubmitTime string `json:"submit_time"`
		Code       string `json:"code"`
		Message    string `json:"message"`
		Results    []struct {
			URL           string `json:"url"`
			OrigPrompt    string `json:"orig_prompt"`
			ActualPrompt  string `json:"actual_prompt"`
			Code, Message string
		} `json:"results"`
	} `json:"output"`
	Usage struct {
		ImageCount int `json:"image_count"`
	} `json:"usage"`
	raw []byte
}

func (p *Provider) task(model string, r *taskResp) *llm.ImageTask {
	t := &llm.ImageTask{
		ID:        r.Output.TaskID,
		Model:     model,
		Provider:  p.Name(),
		RawStatus: r.Output.TaskStatus,
		Status:    taskStatus(r.Output.TaskStatus),
		Raw:       r.raw,
	}
	if ts, err := time.ParseInLocation("2006-01-02 15:04:05.000", r.Output.SubmitTime, time.Local); err == nil {
		t.CreatedAt = ts
	}
	var firstErr *llm.Error
	for _, res := range r.Output.Results {
		if res.URL != "" {
			t.Images = append(t.Images, llm.Image{URL: res.URL, RevisedPrompt: res.ActualPrompt})
		} else if res.Code != "" && firstErr == nil {
			firstErr = &llm.Error{Provider: p.Name(), Model: model, Code: res.Code, Message: res.Message, RequestID: r.RequestID}
		}
	}
	if t.Status == llm.TaskFailed {
		t.Err = &llm.Error{Provider: p.Name(), Model: model, Code: r.Output.Code, Message: r.Output.Message, RequestID: r.RequestID}
		if t.Err.Code == "" && firstErr != nil {
			t.Err = firstErr
		}
	}
	if t.Status == llm.TaskSucceeded && len(t.Images) == 0 && firstErr != nil {
		t.Status, t.Err = llm.TaskFailed, firstErr
	}
	return t
}

func taskStatus(s string) llm.TaskStatus {
	switch s {
	case "PENDING":
		return llm.TaskPending
	case "RUNNING", "SUSPENDED":
		return llm.TaskRunning
	case "SUCCEEDED":
		return llm.TaskSucceeded
	case "FAILED":
		return llm.TaskFailed
	case "CANCELED":
		return llm.TaskCancelled
	}
	return llm.TaskUnknown
}

// native performs one call to the native API and decodes the JSON reply.
func (p *Provider) native(ctx context.Context, method, path, model string, extra http.Header, body any, out *taskResp) error {
	ctx, cancel := context.WithTimeout(ctx, p.cfg.Timeout)
	defer cancel()
	var rd io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return fmt.Errorf("qwen: encode request: %w", err)
		}
		rd = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, p.cfg.NativeBaseURL+path, rd)
	if err != nil {
		return fmt.Errorf("qwen: %w", err)
	}
	for k, v := range llm.MergeHeaders(p.cfg.Headers, p.cfg.HeaderFunc, model, extra) {
		req.Header[k] = v
	}
	req.Header.Set("Authorization", "Bearer "+p.cfg.APIKey)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := p.hc.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxNativeBody+1))
	if err != nil {
		return err
	}
	if len(raw) > maxNativeBody {
		return &llm.Error{Provider: p.Name(), Model: model, StatusCode: resp.StatusCode, Message: "response too large"}
	}
	if err := json.Unmarshal(raw, out); err != nil && resp.StatusCode < 300 {
		return &llm.Error{Provider: p.Name(), Model: model, StatusCode: resp.StatusCode, Message: "malformed response: " + err.Error()}
	}
	out.raw = raw
	if resp.StatusCode >= 300 {
		msg := out.Message
		if msg == "" {
			msg = strings.TrimSpace(string(raw))
			if len(msg) > 300 {
				msg = msg[:300] + "..."
			}
		}
		return &llm.Error{Provider: p.Name(), Model: model, StatusCode: resp.StatusCode, Code: out.Code,
			Message: msg, RequestID: out.RequestID, RetryAfter: llm.RetryAfterHeader(resp.Header)}
	}
	return nil
}

func mergeHeader(a, b http.Header) http.Header {
	out := a.Clone()
	for k, v := range b {
		out[k] = append([]string(nil), v...)
	}
	return out
}
