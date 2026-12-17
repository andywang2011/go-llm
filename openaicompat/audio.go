package openaicompat

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"strings"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/packages/param"
)

// Defaults for speech.
const (
	// DefaultVoice is used when llm.SpeechReq.Voice is empty.
	DefaultVoice = "alloy"
	// maxSpeechBytes caps a speech response.
	maxSpeechBytes = 100 << 20
)

// Speech implements llm.SpeechProvider with /audio/speech. Format defaults
// to mp3.
//
// API reference: https://platform.openai.com/docs/api-reference/audio/createSpeech
func (p *Provider) Speech(ctx context.Context, req llm.SpeechReq) (*llm.SpeechResp, error) {
	format := defaultName(string(req.Format), string(llm.AudioMP3))
	params := sdk.AudioSpeechNewParams{
		Input:          req.Text,
		Model:          sdk.SpeechModel(req.Model),
		Voice:          sdk.AudioSpeechNewParamsVoiceUnion{OfString: param.NewOpt(defaultName(req.Voice, DefaultVoice))},
		ResponseFormat: sdk.AudioSpeechNewParamsResponseFormat(format),
	}
	if req.Instructions != "" {
		params.Instructions = param.NewOpt(req.Instructions)
	}
	if req.Speed > 0 {
		params.Speed = param.NewOpt(req.Speed)
	}
	if len(req.Extra) > 0 {
		params.SetExtraFields(req.Extra)
	}
	resp, err := p.audio.Speech.New(ctx, params, p.timed(p.RequestOptions(req.Model, req.Header))...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxSpeechBytes+1))
	if err != nil {
		return nil, fmt.Errorf("openaicompat: read speech: %w", err)
	}
	if len(b) > maxSpeechBytes {
		return nil, &llm.Error{Provider: p.cfg.Name, Model: req.Model, Message: "speech response too large"}
	}
	mime := strings.TrimSpace(strings.Split(resp.Header.Get("Content-Type"), ";")[0])
	if mime == "" || mime == "application/octet-stream" {
		mime = llm.AudioMIMEType(format)
	}
	return &llm.SpeechResp{Model: req.Model, Provider: p.cfg.Name, Audio: b, MIMEType: mime}, nil
}

// Transcribe implements llm.TranscribeProvider with /audio/transcriptions.
// Timestamps asks for verbose_json with segments (whisper-1); the
// gpt-4o-transcribe models return text only.
//
// API reference: https://platform.openai.com/docs/api-reference/audio/createTranscription
func (p *Provider) Transcribe(ctx context.Context, req llm.TranscribeReq) (*llm.TranscribeResp, error) {
	if len(req.Audio) == 0 {
		return nil, llm.InvalidRequest("OpenAI transcription needs Audio bytes, not a URL")
	}
	name := req.Filename
	if name == "" {
		name = "audio." + extFor(req.MIMEType)
	}
	params := sdk.AudioTranscriptionNewParams{
		File:           sdk.File(bytes.NewReader(req.Audio), name, defaultName(req.MIMEType, "application/octet-stream")),
		Model:          sdk.AudioModel(req.Model),
		ResponseFormat: sdk.AudioResponseFormatJSON,
	}
	if req.Timestamps {
		params.ResponseFormat = sdk.AudioResponseFormatVerboseJSON
		params.TimestampGranularities = []string{"segment"}
	}
	if req.Language != "" {
		params.Language = param.NewOpt(req.Language)
	}
	if req.Prompt != "" {
		params.Prompt = param.NewOpt(req.Prompt)
	}
	if len(req.Extra) > 0 {
		params.SetExtraFields(req.Extra)
	}
	r, err := p.audio.Transcriptions.New(ctx, params, p.timed(p.RequestOptions(req.Model, req.Header))...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	out := &llm.TranscribeResp{
		Model:    req.Model,
		Provider: p.cfg.Name,
		Text:     r.Text,
		Language: defaultName(r.Language, req.Language),
		Duration: r.Duration,
		Usage: llm.Usage{
			InputTokens:  r.Usage.InputTokens,
			OutputTokens: r.Usage.OutputTokens,
			TotalTokens:  r.Usage.TotalTokens,
		},
	}
	if out.Duration == 0 {
		out.Duration = r.Usage.Seconds
	}
	for _, s := range r.Segments {
		out.Segments = append(out.Segments, llm.Segment{Start: s.Start, End: s.End, Text: s.Text})
	}
	return out, nil
}

func extFor(mime string) string {
	switch mime {
	case "audio/mpeg":
		return "mp3"
	case "audio/wav", "audio/x-wav":
		return "wav"
	case "audio/ogg":
		return "ogg"
	case "audio/flac":
		return "flac"
	case "audio/mp4":
		return "m4a"
	case "audio/webm":
		return "webm"
	}
	return "mp3"
}
