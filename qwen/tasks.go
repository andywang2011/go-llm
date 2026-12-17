package qwen

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// Paths of asynchronous DashScope services, for [TaskReq.Path]. All of them
// are submitted with the async header and polled through [Provider.GetTask].
const (
	// PathImageEdit serves style repaint, outpainting, inpainting, virtual
	// try-on, sketch to image and image translation models.
	PathImageEdit = "/services/aigc/image2image/image-synthesis"
	// PathImageGeneration serves wan2.6, wan2.5 and Qwen-Image async tasks.
	PathImageGeneration = "/services/aigc/image-generation/generation"
	// PathImageToVideoLegacy serves wan2.2 first/last frame video models.
	PathImageToVideoLegacy = "/services/aigc/image2video/video-synthesis"
	// PathWordArt serves text deformation and texture models.
	PathWordArt = "/services/aigc/wordart/texture"
	// PathTranscription serves file transcription models.
	PathTranscription = "/services/audio/asr/transcription"
	// Path3D serves Tripo 3D generation (text, image or four views to a model).
	Path3D = "/services/aigc/video-generation/3d-generation"
	// PathMultimodalTask serves qwen-mt-uni (send with TaskReq.Async).
	PathMultimodalTask = "/services/aigc/multimodal-generation/generation"
)

// TaskReq submits any asynchronous DashScope task. Input and Parameters are
// the documented "input" and "parameters" objects.
type TaskReq struct {
	Model      string
	Path       string
	Input      map[string]any
	Parameters map[string]any
	Header     http.Header
}

// Task is the state of an asynchronous task.
type Task struct {
	ID        string
	Model     string
	Status    llm.TaskStatus
	RawStatus string
	// Raw is the full response; results (URLs, transcription_url, ...) are
	// read from it because their shape depends on the service.
	Raw []byte
	Err *llm.Error
}

// SubmitTask posts an asynchronous task and returns it as submitted. It covers
// the DashScope services this package has no typed method for.
//
// API reference: https://platform.qianwenai.com/docs/openapi-image.json
func (p *Provider) SubmitTask(ctx context.Context, req TaskReq) (*Task, error) {
	if req.Model == "" || req.Path == "" {
		return nil, llm.InvalidRequest("qwen: a task needs Model and Path")
	}
	body := map[string]any{"model": req.Model, "input": req.Input}
	if len(req.Parameters) > 0 {
		body["parameters"] = req.Parameters
	}
	var out taskResp
	h := http.Header{"X-Dashscope-Async": {"enable"}}
	if err := p.native(ctx, http.MethodPost, req.Path, req.Model, mergeHeader(h, req.Header), body, &out); err != nil {
		return nil, err
	}
	return p.taskOf(req.Model, &out), nil
}

// GetTask fetches a task by id. Ids are valid for 24 hours.
//
// API reference: https://platform.qianwenai.com/docs/openapi-manage-asynchronous-tasks.json
func (p *Provider) GetTask(ctx context.Context, model, id string) (*Task, error) {
	var out taskResp
	if err := p.native(ctx, http.MethodGet, pathTask+id, model, nil, nil, &out); err != nil {
		return nil, err
	}
	return p.taskOf(model, &out), nil
}

// WaitTask polls every [Config.ImagePollInterval] until the task ends or ctx
// ends. A failed task returns its error.
func (p *Provider) WaitTask(ctx context.Context, model, id string) (*Task, error) {
	for {
		t, err := p.GetTask(ctx, model, id)
		if err != nil {
			return nil, err
		}
		if t.Status.Done() {
			if t.Status == llm.TaskFailed && t.Err != nil {
				return t, t.Err
			}
			return t, nil
		}
		timer := time.NewTimer(p.cfg.ImagePollInterval)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, fmt.Errorf("qwen: waiting for task %s: %w", id, ctx.Err())
		case <-timer.C:
		}
	}
}

// CancelTask cancels a task that is still pending; other states fail with
// UnsupportedOperation.
//
// API reference: https://platform.qianwenai.com/docs/openapi-manage-asynchronous-tasks.json
func (p *Provider) CancelTask(ctx context.Context, model, id string) error {
	var out taskResp
	return p.native(ctx, http.MethodPost, pathTask+id+"/cancel", model, nil, nil, &out)
}

// TaskListReq filters [Provider.ListTasks]. Times are limited to a 24-hour
// window; without them the last 24 hours are listed.
type TaskListReq struct {
	TaskID, ModelName, Status string
	Start, End                time.Time
	Page, PageSize            int
}

// TaskList is one page of tasks.
type TaskList struct {
	Total int
	Tasks []TaskSummary
}

// TaskSummary is a task in a listing.
type TaskSummary struct {
	ID, Model, Status string
	CreatedAt         time.Time
}

// ListTasks lists tasks.
//
// API reference: https://platform.qianwenai.com/docs/openapi-manage-asynchronous-tasks.json
func (p *Provider) ListTasks(ctx context.Context, req TaskListReq) (*TaskList, error) {
	q := url.Values{}
	set := func(k, v string) {
		if v != "" {
			q.Set(k, v)
		}
	}
	set("task_id", req.TaskID)
	set("model_name", req.ModelName)
	set("status", req.Status)
	const layout = "20060102150405"
	if !req.Start.IsZero() {
		set("start_time", req.Start.Format(layout))
	}
	if !req.End.IsZero() {
		set("end_time", req.End.Format(layout))
	}
	if req.Page > 0 {
		set("page_no", strconv.Itoa(req.Page))
	}
	if req.PageSize > 0 {
		set("page_size", strconv.Itoa(req.PageSize))
	}
	var out struct {
		Total int `json:"total"`
		Data  []struct {
			TaskID    string `json:"task_id"`
			Status    string `json:"status"`
			ModelName string `json:"model_name"`
			Created   int64  `json:"gmt_create"`
		} `json:"data"`
	}
	if err := p.getJSON(ctx, p.cfg.NativeBaseURL+"/tasks?"+q.Encode(), "", &out); err != nil {
		return nil, err
	}
	list := &TaskList{Total: out.Total}
	for _, d := range out.Data {
		list.Tasks = append(list.Tasks, TaskSummary{ID: d.TaskID, Model: d.ModelName, Status: d.Status, CreatedAt: time.UnixMilli(d.Created)})
	}
	return list, nil
}

func (p *Provider) taskOf(model string, r *taskResp) *Task {
	it := p.task(model, r)
	return &Task{ID: it.ID, Model: model, Status: it.Status, RawStatus: it.RawStatus, Raw: r.raw, Err: it.Err}
}
