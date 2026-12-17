package gemini

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"strconv"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

// Defaults for speech.
const (
	// DefaultVoice is used when llm.SpeechReq.Voice is empty.
	DefaultVoice = "Kore"
	// defaultSampleRate is the PCM rate of Gemini TTS output when the MIME
	// type does not state one.
	defaultSampleRate = 24000
)

var (
	_ llm.SpeechProvider     = (*Provider)(nil)
	_ llm.TranscribeProvider = (*Provider)(nil)
)

// Speech implements llm.SpeechProvider. Gemini 2.5 TTS models
// (gemini-2.5-flash-preview-tts, ...) run through generateContent with audio
// output; Gemini 3 TTS models (gemini-3.*-tts) run through the Interactions
// API, see [Provider.SpeechDialogue] and [Provider.SpeechStream]. Gemini returns 16-bit mono PCM: Format "pcm" returns it as is,
// "wav" or empty wraps it in a WAV header; other formats are rejected.
// Instructions are put in front of the text ("Say cheerfully: ..."), which
// is how Gemini TTS takes style direction. Speed is not supported.
//
// API reference: https://ai.google.dev/gemini-api/docs/speech-generation
func (p *Provider) Speech(ctx context.Context, req llm.SpeechReq) (*llm.SpeechResp, error) {
	if usesInteractions(req.Model) {
		return p.speechInteractions(ctx, req)
	}
	format := strings.ToLower(string(req.Format))
	if format != "" && format != string(llm.AudioWAV) && format != string(llm.AudioPCM) {
		return nil, llm.InvalidRequest("gemini speech returns wav or pcm, not %q", req.Format)
	}
	text := req.Text
	if req.Instructions != "" {
		text = strings.TrimRight(req.Instructions, ": ") + ": " + text
	}
	voice := req.Voice
	if voice == "" {
		voice = DefaultVoice
	}
	cfg := &genai.GenerateContentConfig{
		ResponseModalities: []string{"AUDIO"},
		SpeechConfig: &genai.SpeechConfig{
			VoiceConfig:  &genai.VoiceConfig{PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{VoiceName: voice}},
			LanguageCode: req.Language,
		},
		HTTPOptions: p.httpOptions(req.Model, req.Header, true, req.Extra),
	}
	r, err := p.client.Models.GenerateContent(ctx, req.Model, genai.Text(text), cfg)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	var pcm []byte
	rate := defaultSampleRate
	for _, c := range r.Candidates {
		if c.Content == nil {
			continue
		}
		for _, part := range c.Content.Parts {
			if part.InlineData != nil && strings.HasPrefix(part.InlineData.MIMEType, "audio/") {
				pcm = append(pcm, part.InlineData.Data...)
				if n := sampleRate(part.InlineData.MIMEType); n > 0 {
					rate = n
				}
			}
		}
	}
	if len(pcm) == 0 {
		return nil, &llm.Error{Provider: p.cfg.Name, Model: req.Model, Message: "no audio in the response"}
	}
	out := &llm.SpeechResp{Model: req.Model, Provider: p.cfg.Name, Usage: usage(r.UsageMetadata)}
	if format == "pcm" {
		out.Audio, out.MIMEType = pcm, "audio/pcm;rate="+strconv.Itoa(rate)
	} else {
		out.Audio, out.MIMEType = WAV(pcm, rate, 1), "audio/wav"
	}
	return out, nil
}

// sampleRate reads "rate=24000" from a MIME type such as
// "audio/L16;codec=pcm;rate=24000".
func sampleRate(mime string) int {
	for _, f := range strings.Split(mime, ";") {
		if v, ok := strings.CutPrefix(strings.TrimSpace(f), "rate="); ok {
			n, _ := strconv.Atoi(v)
			return n
		}
	}
	return 0
}

// WAV wraps 16-bit little-endian PCM samples in a WAV header.
func WAV(pcm []byte, sampleRate, channels int) []byte {
	const bits = 16
	out := make([]byte, 44, 44+len(pcm))
	copy(out[0:], "RIFF")
	binary.LittleEndian.PutUint32(out[4:], uint32(36+len(pcm))) //nolint:gosec // bounded by memory
	copy(out[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(out[16:], 16)
	binary.LittleEndian.PutUint16(out[20:], 1)
	binary.LittleEndian.PutUint16(out[22:], uint16(channels))                   //nolint:gosec // small
	binary.LittleEndian.PutUint32(out[24:], uint32(sampleRate))                 //nolint:gosec // small
	binary.LittleEndian.PutUint32(out[28:], uint32(sampleRate*channels*bits/8)) //nolint:gosec // small
	binary.LittleEndian.PutUint16(out[32:], uint16(channels*bits/8))            //nolint:gosec // small
	binary.LittleEndian.PutUint16(out[34:], bits)
	copy(out[36:], "data")
	binary.LittleEndian.PutUint32(out[40:], uint32(len(pcm))) //nolint:gosec // bounded by memory
	return append(out, pcm...)
}

// transcribePrompt is the instruction sent with the audio.
const transcribePrompt = "Transcribe the speech in this audio verbatim. Reply with the transcript only, no commentary."

// Transcribe implements llm.TranscribeProvider with any Gemini model that
// accepts audio (gemini-2.5-flash, ...): the audio and a transcription
// instruction go through generateContent. URL must be a Gemini file URI
// (from UploadFile) or a URL Gemini can read. Timestamps asks for JSON
// segments; Gemini's times are approximate.
//
// API reference: https://ai.google.dev/gemini-api/docs/audio
func (p *Provider) Transcribe(ctx context.Context, req llm.TranscribeReq) (*llm.TranscribeResp, error) {
	audio := &genai.Part{}
	if len(req.Audio) > 0 {
		mime := req.MIMEType
		if mime == "" {
			mime = "audio/mpeg"
		}
		audio.InlineData = &genai.Blob{Data: req.Audio, MIMEType: mime}
	} else {
		audio.FileData = &genai.FileData{FileURI: req.URL, MIMEType: req.MIMEType}
	}
	prompt := transcribePrompt
	if req.Language != "" {
		prompt += " The language is " + req.Language + "."
	}
	if req.Prompt != "" {
		prompt += " Context: " + req.Prompt
	}
	cfg := &genai.GenerateContentConfig{HTTPOptions: p.httpOptions(req.Model, req.Header, true, req.Extra)}
	if req.Timestamps {
		prompt += " Split it into segments with start and end times in seconds."
		cfg.ResponseMIMEType = "application/json"
		cfg.ResponseJsonSchema = segmentSchema
	}
	contents := []*genai.Content{{Role: "user", Parts: []*genai.Part{audio, {Text: prompt}}}}
	r, err := p.client.Models.GenerateContent(ctx, req.Model, contents, cfg)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	out := &llm.TranscribeResp{Model: req.Model, Provider: p.cfg.Name, Language: req.Language, Usage: usage(r.UsageMetadata)}
	text := strings.TrimSpace(r.Text())
	if !req.Timestamps {
		out.Text = text
		return out, nil
	}
	var segs struct {
		Segments []struct {
			Start float64 `json:"start"`
			End   float64 `json:"end"`
			Text  string  `json:"text"`
		} `json:"segments"`
	}
	if err := json.Unmarshal([]byte(llm.StripCodeFence(text)), &segs); err != nil {
		return nil, &llm.Error{Provider: p.cfg.Name, Model: req.Model, Message: "malformed segment JSON: " + err.Error()}
	}
	parts := make([]string, 0, len(segs.Segments))
	for _, s := range segs.Segments {
		out.Segments = append(out.Segments, llm.Segment{Start: s.Start, End: s.End, Text: s.Text})
		parts = append(parts, strings.TrimSpace(s.Text))
		out.Duration = max(out.Duration, s.End)
	}
	out.Text = strings.Join(parts, " ")
	return out, nil
}

var segmentSchema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"segments": map[string]any{
			"type": "array",
			"items": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"start": map[string]any{"type": "number"},
					"end":   map[string]any{"type": "number"},
					"text":  map[string]any{"type": "string"},
				},
				"required": []string{"start", "end", "text"},
			},
		},
	},
	"required": []string{"segments"},
}
