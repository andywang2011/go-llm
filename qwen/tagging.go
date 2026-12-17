package qwen

import (
	"context"
	"encoding/json"
	"io"
	"net/http"

	llm "github.com/andywang2011/go-llm"
)

// ModelAudioTagging is the audio captioning and tagging model.
const ModelAudioTagging = "qwen-audio-3.1-captioner"

// AudioTagReq asks for the sound events, speech and background of a recording.
type AudioTagReq struct {
	// Model defaults to ModelAudioTagging.
	Model string
	// FileURL is a public http(s) URL of the recording. Required.
	FileURL string
	// Channels selects the audio channels; empty means channel 0.
	Channels []int
	// SeparateSources splits speech from background sound first, for at most
	// MaxSpeakers speakers (0 lets the model decide).
	SeparateSources bool
	MaxSpeakers     int
	Header          http.Header
}

// TagAudio submits a tagging task, waits for it and downloads the result JSON:
// properties of the file and, per channel, the speech, sound and background
// segments. The raw document is returned because its text fields nest JSON.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/audio-tagging/http-api.md
func (p *Provider) TagAudio(ctx context.Context, req AudioTagReq) (json.RawMessage, error) {
	if req.FileURL == "" {
		return nil, llm.InvalidRequest("qwen: audio tagging needs a FileURL")
	}
	model := req.Model
	if model == "" {
		model = ModelAudioTagging
	}
	params := map[string]any{"captioner_enabled": true}
	if len(req.Channels) > 0 {
		params["channel_id"] = req.Channels
	}
	if req.SeparateSources {
		params["audio_separation_enabled"] = true
		if req.MaxSpeakers > 0 {
			params["audio_separation_max_spk"] = req.MaxSpeakers
		}
	}
	task, err := p.SubmitTask(ctx, TaskReq{Model: model, Path: PathTranscription, Input: map[string]any{"file_url": req.FileURL}, Parameters: params, Header: req.Header})
	if err != nil {
		return nil, err
	}
	done, err := p.WaitTask(ctx, model, task.ID)
	if err != nil {
		return nil, err
	}
	var r struct {
		Output struct {
			TranscriptionURL string `json:"transcription_url"`
			Message          string `json:"message"`
		} `json:"output"`
	}
	if err := json.Unmarshal(done.Raw, &r); err != nil || r.Output.TranscriptionURL == "" {
		return nil, &llm.Error{Provider: p.Name(), Model: model, Message: "no result URL in the finished task: " + r.Output.Message}
	}
	hreq, err := http.NewRequestWithContext(ctx, http.MethodGet, r.Output.TranscriptionURL, nil)
	if err != nil {
		return nil, err
	}
	resp, err := p.hc.Do(hreq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxNativeBody))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		return nil, &llm.Error{Provider: p.Name(), Model: model, StatusCode: resp.StatusCode, Message: "downloading the tagging result failed"}
	}
	return json.RawMessage(body), nil
}
