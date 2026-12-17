package doubao

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"time"

	llm "github.com/andywang2011/go-llm"
)

const pathVideoTasks = "/contents/generations/tasks"

// VideoStatus is the state of a video generation task.
type VideoStatus string

// Video task states.
const (
	VideoQueued    VideoStatus = "queued"
	VideoRunning   VideoStatus = "running"
	VideoCancelled VideoStatus = "cancelled"
	VideoSucceeded VideoStatus = "succeeded"
	VideoFailed    VideoStatus = "failed"
)

// Done reports whether the task has reached a final state.
func (s VideoStatus) Done() bool {
	return s == VideoCancelled || s == VideoSucceeded || s == VideoFailed
}

// VideoPart is one piece of the prompt of a video task.
type VideoPart struct {
	// Text is the prompt text. Generation options are written into the text
	// as flags, for example "a fox runs --ratio 16:9 --fps 24 --dur 5".
	Text string
	// ImageURL is a reference image (first frame) as a URL or data URL.
	ImageURL string
}

// VideoReq creates a video generation task.
type VideoReq struct {
	// Model is the video model name or an inference endpoint id (ep-...).
	// Required.
	Model string
	// Parts is the prompt: text and optional images. Required.
	Parts []VideoPart
	// Extra is merged into the request body.
	Extra  map[string]any
	Header http.Header
}

// VideoError is why a task failed.
type VideoError struct {
	Code    string
	Message string
}

// VideoTask is a video generation task.
type VideoTask struct {
	ID    string
	Model string
	// Status is one of the Video constants.
	Status    VideoStatus
	CreatedAt time.Time
	UpdatedAt time.Time
	// VideoURL is the result, set when the task succeeded. Download it
	// soon: result links are temporary.
	VideoURL string
	// Usage holds the generated tokens, which video is billed by.
	Usage llm.Usage
	// Error is set when the task failed.
	Error *VideoError
	Raw   json.RawMessage
}

type videoWire struct {
	ID        string          `json:"id"`
	Model     string          `json:"model"`
	Status    string          `json:"status"`
	CreatedAt json.RawMessage `json:"created_at"`
	UpdatedAt json.RawMessage `json:"updated_at"`
	Content   struct {
		VideoURL string `json:"video_url"`
	} `json:"content"`
	Usage struct {
		CompletionTokens int64 `json:"completion_tokens"`
		TotalTokens      int64 `json:"total_tokens"`
	} `json:"usage"`
	Error *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

// stamp reads a Unix timestamp that Ark sends as a number or as a string.
func stamp(raw json.RawMessage) time.Time {
	var n json.Number
	if json.Unmarshal(raw, &n) != nil {
		var s string
		if json.Unmarshal(raw, &s) != nil {
			return time.Time{}
		}
		n = json.Number(s)
	}
	v, err := strconv.ParseInt(string(n), 10, 64)
	if err != nil || v <= 0 {
		return time.Time{}
	}
	return time.Unix(v, 0)
}

func (w videoWire) task(raw json.RawMessage) *VideoTask {
	t := &VideoTask{ID: w.ID, Model: w.Model, Status: VideoStatus(w.Status), VideoURL: w.Content.VideoURL,
		CreatedAt: stamp(w.CreatedAt), UpdatedAt: stamp(w.UpdatedAt), Raw: raw,
		Usage: llm.Usage{OutputTokens: w.Usage.CompletionTokens, TotalTokens: w.Usage.TotalTokens}}
	if w.Error != nil {
		t.Error = &VideoError{Code: w.Error.Code, Message: w.Error.Message}
	}
	return t
}

// CreateVideo starts a video generation task and returns its id; poll it
// with [Provider.GetVideo] or [Provider.WaitVideo]. Video is not part of the
// shared llm.Client API, so call the provider directly.
//
// API reference: https://doubao.apifox.cn/265914813e0
func (p *Provider) CreateVideo(ctx context.Context, req VideoReq) (string, error) {
	if req.Model == "" || len(req.Parts) == 0 {
		return "", llm.InvalidRequest("doubao: VideoReq needs Model and Parts")
	}
	content := make([]any, 0, len(req.Parts))
	for _, part := range req.Parts {
		switch {
		case part.Text != "":
			content = append(content, map[string]any{"type": "text", "text": part.Text})
		case part.ImageURL != "":
			content = append(content, map[string]any{"type": "image_url", "image_url": map[string]any{"url": part.ImageURL}})
		default:
			return "", llm.InvalidRequest("doubao: empty video prompt part")
		}
	}
	body := map[string]any{"model": req.Model, "content": content}
	for k, v := range req.Extra {
		body[k] = v
	}
	var out struct {
		ID string `json:"id"`
	}
	if err := p.doJSON(ctx, http.MethodPost, p.cfg.BaseURL, pathVideoTasks, req.Model, req.Header, body, &out); err != nil {
		return "", err
	}
	if out.ID == "" {
		return "", &llm.Error{Provider: p.Name(), Model: req.Model, Message: "reply has no task id"}
	}
	return out.ID, nil
}

// GetVideo returns a task.
//
// API reference: https://doubao.apifox.cn/265919615e0
func (p *Provider) GetVideo(ctx context.Context, model, id string) (*VideoTask, error) {
	var raw json.RawMessage
	if err := p.doJSON(ctx, http.MethodGet, p.cfg.BaseURL, pathVideoTasks+"/"+url.PathEscape(id), model, nil, nil, &raw); err != nil {
		return nil, err
	}
	var w videoWire
	if err := json.Unmarshal(raw, &w); err != nil {
		return nil, fmt.Errorf("doubao: decode video task: %w", err)
	}
	if w.ID == "" {
		w.ID = id
	}
	return w.task(raw), nil
}

// WaitVideo polls every interval (default 10 seconds) until the task is
// final or ctx ends. A failed task is returned with a nil error: check
// Status and Error.
func (p *Provider) WaitVideo(ctx context.Context, model, id string, interval time.Duration) (*VideoTask, error) {
	if interval <= 0 {
		interval = 10 * time.Second
	}
	for {
		t, err := p.GetVideo(ctx, model, id)
		if err != nil {
			return nil, err
		}
		if t.Status.Done() {
			return t, nil
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(interval):
		}
	}
}

// VideoListReq filters the task list.
type VideoListReq struct {
	// Model is used for gateway header routing only.
	Model string
	// PageNum starts at 1; PageSize is 1 to 500. Zero values mean 1 and 10.
	PageNum  int
	PageSize int
	// Status keeps tasks in that state.
	Status VideoStatus
	// TaskIDs keeps those tasks only.
	TaskIDs []string
}

// VideoList is a page of tasks.
type VideoList struct {
	Items []*VideoTask
	Total int64
}

// ListVideos returns one page of tasks.
//
// API reference: https://doubao.apifox.cn/265934148e0
func (p *Provider) ListVideos(ctx context.Context, req VideoListReq) (*VideoList, error) {
	if req.PageNum == 0 {
		req.PageNum = 1
	}
	if req.PageSize == 0 {
		req.PageSize = 10
	}
	if req.PageNum < 1 || req.PageNum > 500 || req.PageSize < 1 || req.PageSize > 500 {
		return nil, llm.InvalidRequest("doubao: PageNum and PageSize must be 1 to 500")
	}
	q := url.Values{}
	q.Set("page_num", strconv.Itoa(req.PageNum))
	q.Set("page_size", strconv.Itoa(req.PageSize))
	if req.Status != "" {
		q.Set("filter.status", string(req.Status))
	}
	for _, id := range req.TaskIDs {
		q.Add("filter.task_ids", id)
	}
	var out struct {
		Items []json.RawMessage `json:"items"`
		Total int64             `json:"total"`
	}
	if err := p.doJSON(ctx, http.MethodGet, p.cfg.BaseURL, pathVideoTasks+"?"+q.Encode(), req.Model, nil, nil, &out); err != nil {
		return nil, err
	}
	list := &VideoList{Total: out.Total}
	for _, raw := range out.Items {
		var w videoWire
		if err := json.Unmarshal(raw, &w); err != nil {
			return nil, fmt.Errorf("doubao: decode video task: %w", err)
		}
		list.Items = append(list.Items, w.task(raw))
	}
	return list, nil
}

// CancelVideo cancels a queued task or deletes a finished one. Cancelled
// tasks stay listed for 24 hours.
//
// API reference: https://doubao.apifox.cn/265939476e0
func (p *Provider) CancelVideo(ctx context.Context, model, id string) error {
	_, _, err := p.doBytes(ctx, http.MethodDelete, p.cfg.BaseURL, pathVideoTasks+"/"+url.PathEscape(id), model, nil, nil, "", maxBody)
	return err
}
