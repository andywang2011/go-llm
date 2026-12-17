package qwen

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"strconv"
	"strings"

	llm "github.com/andywang2011/go-llm"
)

// Speech and transcription endpoints and limits.
const (
	// pathSpeech is the native Qwen-TTS endpoint, relative to NativeBaseURL.
	pathSpeech = "/services/aigc/multimodal-generation/generation"
	// pathSynthesizer is the SpeechSynthesizer endpoint of the qwen-audio and
	// cosyvoice models.
	pathSynthesizer = "/services/audio/tts/SpeechSynthesizer"
	// DefaultVoice is used when llm.SpeechReq.Voice is empty.
	DefaultVoice = "Cherry"
	// maxSpeechBytes caps a downloaded speech file.
	maxSpeechBytes = 100 << 20
)

var (
	_ llm.SpeechProvider     = (*Provider)(nil)
	_ llm.TranscribeProvider = (*Provider)(nil)
)

// Speech implements llm.SpeechProvider with the native Qwen-TTS API
// (qwen3-tts-flash, qwen-tts, ...). DashScope returns a download URL (valid
// about 24 hours); the provider downloads it, so Audio is filled and URL is
// kept. Language maps to language_type ("Chinese", "English", ...). Format,
// Instructions and Speed are not supported by these models and are ignored;
// pass other parameters through Extra.
//
// qwen-audio-* and cosyvoice-* models use the SpeechSynthesizer endpoint
// instead, which also honours Format (mp3, wav, pcm, opus), Speed (rate),
// Instructions and Language (language_hints).
//
// API reference: https://platform.qianwenai.com/docs/api-reference/speech-synthesis/qwen-tts.md
func (p *Provider) Speech(ctx context.Context, req llm.SpeechReq) (*llm.SpeechResp, error) {
	path, input := speechInput(req)
	raw, err := p.call(ctx, http.MethodPost, p.cfg.NativeBaseURL+path, req.Model, req.Header,
		map[string]any{"model": req.Model, "input": input})
	if err != nil {
		return nil, err
	}
	var r struct {
		Output struct {
			Audio struct {
				URL  string `json:"url"`
				Data string `json:"data"`
			} `json:"audio"`
			// MiniMax models return the audio under data.audio (a URL here).
			Data struct {
				Audio string `json:"audio"`
			} `json:"data"`
			Base struct {
				Code int    `json:"status_code"`
				Msg  string `json:"status_msg"`
			} `json:"base_resp"`
		} `json:"output"`
		Usage struct {
			InputTokens  int64 `json:"input_tokens"`
			OutputTokens int64 `json:"output_tokens"`
			TotalTokens  int64 `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "malformed response: " + err.Error()}
	}
	if c := r.Output.Base.Code; c != 0 {
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Code: strconv.Itoa(c), Message: r.Output.Base.Msg}
	}
	if r.Output.Audio.URL == "" && strings.HasPrefix(r.Output.Data.Audio, "http") {
		r.Output.Audio.URL = r.Output.Data.Audio
	}
	out := &llm.SpeechResp{Model: req.Model, Provider: p.Name(), URL: r.Output.Audio.URL,
		Usage: llm.Usage{InputTokens: r.Usage.InputTokens, OutputTokens: r.Usage.OutputTokens, TotalTokens: r.Usage.TotalTokens}}
	switch {
	case r.Output.Audio.Data != "":
		b, err := base64.StdEncoding.DecodeString(r.Output.Audio.Data)
		if err != nil {
			return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "bad audio base64: " + err.Error()}
		}
		out.Audio, out.MIMEType = b, "audio/wav"
	case out.URL != "":
		b, mime, err := p.fetch(ctx, out.URL)
		if err != nil {
			return nil, err
		}
		out.Audio, out.MIMEType = b, mime
	default:
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "no audio in the response"}
	}
	return out, nil
}

// speechInput builds the endpoint path and "input" object of a speech request.
func speechInput(req llm.SpeechReq) (string, map[string]any) {
	voice := req.Voice
	if voice == "" {
		voice = DefaultVoice
	}
	if isMiniMax(req.Model) {
		vs := map[string]any{"voice_id": req.Voice}
		if req.Speed > 0 {
			vs["speed"] = req.Speed
		}
		input := map[string]any{"text": req.Text, "voice_setting": vs, "output_format": "url"}
		if req.Format != "" {
			input["audio_setting"] = map[string]any{"format": string(req.Format)}
		}
		maps.Copy(input, req.Extra)
		return pathMultimodal, input
	}
	input := map[string]any{"text": req.Text, "voice": voice}
	path := pathSpeech
	if usesSynthesizer(req.Model) {
		path = pathSynthesizer
		if req.Format != "" {
			input["format"] = string(req.Format)
		}
		if req.Speed > 0 {
			input["rate"] = req.Speed
		}
		if req.Instructions != "" {
			input["instruction"] = req.Instructions
		}
		if req.Language != "" {
			input["language_hints"] = []string{req.Language}
		}
	} else if req.Language != "" {
		input["language_type"] = req.Language
	}
	maps.Copy(input, req.Extra)
	return path, input
}

// isMiniMax reports whether model is a MiniMax speech model served through
// the platform.
func isMiniMax(model string) bool { return strings.HasPrefix(model, "MiniMax/speech-") }

// usesSynthesizer reports whether model is served by the SpeechSynthesizer
// endpoint rather than the multimodal one.
func usesSynthesizer(model string) bool {
	return strings.HasPrefix(model, "qwen-audio-") || strings.HasPrefix(model, "cosyvoice")
}

// fetch downloads a result URL without the provider's credentials.
func (p *Provider) fetch(ctx context.Context, url string) ([]byte, string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, "", fmt.Errorf("qwen: %w", err)
	}
	resp, err := p.hc.Do(req)
	if err != nil {
		return nil, "", fmt.Errorf("qwen: download audio: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, "", fmt.Errorf("qwen: download audio: %s", resp.Status)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxSpeechBytes+1))
	if err != nil {
		return nil, "", fmt.Errorf("qwen: download audio: %w", err)
	}
	if len(b) > maxSpeechBytes {
		return nil, "", fmt.Errorf("qwen: audio larger than %d bytes", maxSpeechBytes)
	}
	mime := strings.TrimSpace(strings.Split(resp.Header.Get("Content-Type"), ";")[0])
	if !strings.HasPrefix(mime, "audio/") {
		mime = "audio/wav"
	}
	return b, mime, nil
}

// Transcribe implements llm.TranscribeProvider with Qwen-ASR
// (qwen3-asr-flash) through the compatible-mode chat API: the audio goes in
// an input_audio part, as a data URL or a public URL. Prompt becomes the
// system message (context such as names and terms); Language is passed in
// asr_options. Timestamps are not supported. Extra keys are merged into
// asr_options.
//
// API reference: https://platform.qianwenai.com/docs/openapi-qwen-asr-api-reference.json
func (p *Provider) Transcribe(ctx context.Context, req llm.TranscribeReq) (*llm.TranscribeResp, error) {
	data := req.URL
	if len(req.Audio) > 0 {
		mime := req.MIMEType
		if mime == "" {
			mime = "audio/mpeg"
		}
		data = "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(req.Audio)
	}
	msgs := []any{}
	if req.Prompt != "" {
		msgs = append(msgs, map[string]any{"role": "system", "content": []any{map[string]any{"text": req.Prompt}}})
	}
	msgs = append(msgs, map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": data}},
	}})
	asr := map[string]any{}
	if req.Language != "" {
		asr["language"] = req.Language
	}
	maps.Copy(asr, req.Extra)
	body := map[string]any{"model": req.Model, "messages": msgs, "stream": false}
	if len(asr) > 0 {
		body["asr_options"] = asr
	}
	raw, err := p.call(ctx, http.MethodPost, strings.TrimRight(p.cfg.BaseURL, "/")+"/chat/completions", req.Model, req.Header, body)
	if err != nil {
		return nil, err
	}
	var r struct {
		Choices []struct {
			Message struct {
				Content     string `json:"content"`
				Annotations []struct {
					Language string `json:"language"`
				} `json:"annotations"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int64   `json:"prompt_tokens"`
			CompletionTokens int64   `json:"completion_tokens"`
			TotalTokens      int64   `json:"total_tokens"`
			Seconds          float64 `json:"seconds"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "malformed response: " + err.Error()}
	}
	out := &llm.TranscribeResp{Model: req.Model, Provider: p.Name(), Language: req.Language, Duration: r.Usage.Seconds,
		Usage: llm.Usage{InputTokens: r.Usage.PromptTokens, OutputTokens: r.Usage.CompletionTokens, TotalTokens: r.Usage.TotalTokens}}
	if len(r.Choices) > 0 {
		out.Text = strings.TrimSpace(r.Choices[0].Message.Content)
		for _, a := range r.Choices[0].Message.Annotations {
			if a.Language != "" {
				out.Language = a.Language
			}
		}
	}
	return out, nil
}
