package qwen

import (
	"context"
	"fmt"
	"maps"
	"net/http"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// pathVideo is the Wan video synthesis endpoint (asynchronous).
const pathVideo = "/services/aigc/video-generation/video-synthesis"

// VideoMediaType says what a [VideoMedia] item is.
type VideoMediaType string

// Media types of the Wan 2.7 video models.
const (
	// MediaFirstFrame and MediaLastFrame are the opening and closing image.
	MediaFirstFrame VideoMediaType = "first_frame"
	MediaLastFrame  VideoMediaType = "last_frame"
	// MediaDrivingAudio drives lip movement and rhythm (with a first frame).
	MediaDrivingAudio VideoMediaType = "driving_audio"
	// MediaFirstClip is a 2 to 10 second clip to continue.
	MediaFirstClip VideoMediaType = "first_clip"
	// MediaReferenceImage and MediaReferenceVideo feed the reference-to-video
	// models; the prompt names them "Image 1", "Video 1", ...
	MediaReferenceImage VideoMediaType = "reference_image"
	MediaReferenceVideo VideoMediaType = "reference_video"
	// MediaFile and MediaLink are the inputs of wan3.0-video (one or the other).
	MediaFile VideoMediaType = "file"
	MediaLink VideoMediaType = "link"
	// MediaVideo is the video a video-editing model changes.
	MediaVideo VideoMediaType = "video"
)

// Video output resolutions.
const (
	Resolution720P  = "720P"
	Resolution1080P = "1080P"
)

// VideoMedia is one input asset, given as a public URL.
type VideoMedia struct {
	Type VideoMediaType
	URL  string
	// ReferenceVoiceURL gives a reference image or video its own voice
	// (reference-to-video models).
	ReferenceVoiceURL string
}

// VideoReq asks for a video. Which fields apply depends on the model:
// wan2.7-t2v (text), wan2.7-i2v (first frame, first and last frame, clip
// continuation), wan2.7-r2v (reference images and videos), wan2.7-videoedit.
type VideoReq struct {
	Model          string
	Prompt         string
	NegativePrompt string
	// Media lists input assets; empty for text to video.
	Media []VideoMedia
	// AudioURL is background or driving audio (text to video).
	AudioURL string
	// Resolution is Resolution720P or Resolution1080P (default 1080P).
	Resolution string
	// Ratio such as "16:9" or "9:16"; image-driven models follow the input.
	Ratio string
	// Duration in seconds, 2 to 15.
	Duration int
	// PromptExtend and Watermark override the vendor defaults when set.
	PromptExtend *bool
	Watermark    *bool
	Seed         *int
	// Extra is merged into "parameters".
	Extra  map[string]any
	Header http.Header
}

// VideoTask is a video job.
type VideoTask struct {
	ID        string
	Model     string
	Status    llm.TaskStatus
	RawStatus string
	// VideoURL is set once the task succeeded; it expires after about 24 hours.
	VideoURL string
	// Err is set when the task failed.
	Err *llm.Error
	Raw []byte
}

// CreateVideo submits a video task and returns at once. Poll it with
// [Provider.GetVideo] or wait with [Provider.WaitVideo].
//
// API reference: https://platform.qianwenai.com/docs/developer-guides/video-generation/text-to-video.md
func (p *Provider) CreateVideo(ctx context.Context, req VideoReq) (*VideoTask, error) {
	if req.Model == "" {
		return nil, llm.InvalidRequest("qwen: video Model is required")
	}
	input := map[string]any{}
	if req.Prompt != "" {
		input["prompt"] = req.Prompt
	}
	if req.NegativePrompt != "" {
		input["negative_prompt"] = req.NegativePrompt
	}
	if req.AudioURL != "" {
		input["audio_url"] = req.AudioURL
	}
	if len(req.Media) > 0 {
		media := make([]any, len(req.Media))
		for i, m := range req.Media {
			if m.Type == "" || m.URL == "" {
				return nil, llm.InvalidRequest("Media[%d] needs Type and URL", i)
			}
			item := map[string]any{"type": string(m.Type), "url": m.URL}
			if m.ReferenceVoiceURL != "" {
				item["reference_voice"] = m.ReferenceVoiceURL
			}
			media[i] = item
		}
		input["media"] = media
	}
	if len(input) == 0 {
		return nil, llm.InvalidRequest("qwen: a video request needs a Prompt or Media")
	}
	params := map[string]any{}
	if req.Resolution != "" {
		params["resolution"] = req.Resolution
	}
	if req.Ratio != "" {
		params["ratio"] = req.Ratio
	}
	if req.Duration > 0 {
		params["duration"] = req.Duration
	}
	if req.PromptExtend != nil {
		params["prompt_extend"] = *req.PromptExtend
	}
	if req.Watermark != nil {
		params["watermark"] = *req.Watermark
	}
	if req.Seed != nil {
		params["seed"] = *req.Seed
	}
	maps.Copy(params, req.Extra)
	body := map[string]any{"model": req.Model, "input": input}
	if len(params) > 0 {
		body["parameters"] = params
	}
	var out taskResp
	h := http.Header{"X-Dashscope-Async": {"enable"}}
	if err := p.native(ctx, http.MethodPost, pathVideo, req.Model, mergeHeader(h, req.Header), body, &out); err != nil {
		return nil, err
	}
	return p.videoTask(req.Model, &out), nil
}

// GetVideo fetches a video task. Task ids are valid for 24 hours.
//
// API reference: https://platform.qianwenai.com/docs/developer-guides/video-generation/text-to-video.md
func (p *Provider) GetVideo(ctx context.Context, model, id string) (*VideoTask, error) {
	var out taskResp
	if err := p.native(ctx, http.MethodGet, pathTask+id, model, nil, nil, &out); err != nil {
		return nil, err
	}
	return p.videoTask(model, &out), nil
}

// WaitVideo polls until the task finishes or ctx ends, every
// [Config.ImagePollInterval]. A failed task returns its error.
func (p *Provider) WaitVideo(ctx context.Context, model, id string) (*VideoTask, error) {
	for {
		t, err := p.GetVideo(ctx, model, id)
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
			return nil, fmt.Errorf("qwen: waiting for video task %s: %w", id, ctx.Err())
		case <-timer.C:
		}
	}
}

func (p *Provider) videoTask(model string, r *taskResp) *VideoTask {
	it := p.task(model, r)
	return &VideoTask{ID: it.ID, Model: model, Status: it.Status, RawStatus: it.RawStatus,
		VideoURL: r.Output.VideoURL, Err: it.Err, Raw: r.raw}
}
