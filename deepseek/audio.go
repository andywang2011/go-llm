package deepseek

import (
	"bytes"
	"context"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
	"unicode"

	llm "github.com/andywang2011/go-llm"
)

const maxSpeechBytes = 100 << 20

// Voices of the text-to-speech tool.
const (
	VoiceStella = "stella" // female, the default
	VoiceTide   = "tide"   // male
)

func (p *Provider) speechBody(req llm.SpeechReq, format llm.AudioFormat) (map[string]any, string, error) {
	if strings.TrimSpace(req.Text) == "" {
		return nil, "", llm.InvalidRequest("deepseek: SpeechReq.Text is required")
	}
	if n := billableChars(req.Text); n > 10000 {
		return nil, "", llm.InvalidRequest("deepseek: speech text is %d billable characters; the limit is 10000 (a Han character counts 2)", n)
	}
	format = llm.AudioFormat(strings.ToLower(string(format)))
	switch format {
	case "", llm.AudioWAV:
		format = llm.AudioWAV
	case llm.AudioPCM:
	default:
		return nil, "", llm.InvalidRequest("deepseek: speech format %q not supported (use wav or pcm)", format)
	}
	b := map[string]any{"text": req.Text, "format": string(format)}
	if req.Voice != "" {
		b["voice_id"] = req.Voice
	}
	for k, v := range req.Extra { // filter_markdown and future fields
		b[k] = v
	}
	mime := "audio/wav"
	if format == llm.AudioPCM {
		mime = "audio/pcm" // 24 kHz, 16-bit signed, mono
	}
	return b, mime, nil
}

// Speech implements llm.SpeechProvider with the text-to-speech tool. Voice is
// "stella" (default) or "tide"; Format is "wav" (default) or "pcm" (raw
// 24 kHz 16-bit mono). Markdown in Text is stripped before reading unless
// Extra["filter_markdown"] is false. Instructions, Speed and Language are not
// supported and ignored. SpeechReq.Model only routes the call.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/tts/
func (p *Provider) Speech(ctx context.Context, req llm.SpeechReq) (*llm.SpeechResp, error) {
	body, mime, err := p.speechBody(req, req.Format)
	if err != nil {
		return nil, err
	}
	raw, _, err := p.doBytes(ctx, http.MethodPost, p.cfg.BaseURL, "/v1/tools/tts", req.Model, req.Header, jsonReader(body), "application/json", maxSpeechBytes)
	if err != nil {
		return nil, err
	}
	return &llm.SpeechResp{Model: req.Model, Provider: p.Name(), Audio: raw, MIMEType: mime}, nil
}

// SpeechStream is Speech for long texts: audio arrives while it is being
// synthesized. The caller closes the reader.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/tts/
func (p *Provider) SpeechStream(ctx context.Context, req llm.SpeechReq) (io.ReadCloser, string, error) {
	body, mime, err := p.speechBody(req, req.Format)
	if err != nil {
		return nil, "", err
	}
	resp, err := p.do(ctx, http.MethodPost, p.cfg.BaseURL, "/v1/tools/tts", req.Model, req.Header, body)
	if err != nil {
		return nil, "", err
	}
	return resp.Body, mime, nil
}

// Transcribe implements llm.TranscribeProvider with the speech recognition
// tool. Audio must be 16-bit PCM WAV or Ogg Opus, sent whole. URL input,
// Language, Prompt and Timestamps are not supported (Timestamps returns
// llm.ErrUnsupported; the others are ignored).
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/asr/
func (p *Provider) Transcribe(ctx context.Context, req llm.TranscribeReq) (*llm.TranscribeResp, error) {
	if len(req.Audio) == 0 {
		if req.URL != "" {
			return nil, llm.InvalidRequest("deepseek: Transcribe needs Audio bytes; audio URLs are not supported")
		}
		return nil, llm.InvalidRequest("deepseek: TranscribeReq.Audio is required")
	}
	if len(req.Audio) > 8<<20 {
		return nil, llm.InvalidRequest("deepseek: audio is limited to 8 MiB and 120 seconds")
	}
	if req.Timestamps {
		return nil, llm.Unsupported(p.Name(), "transcription timestamps")
	}
	name := req.Filename
	if name == "" {
		name = "audio.wav"
	}
	body, ct := multipartBody(func(w *multipart.Writer) error {
		return writeFile(w, "file", name, req.MIMEType, bytes.NewReader(req.Audio))
	})
	raw, _, err := p.doBytes(ctx, http.MethodPost, p.cfg.BaseURL, "/v1/tools/asr", req.Model, req.Header, body, ct, maxBody)
	if err != nil {
		return nil, err
	}
	var out struct {
		Text       string `json:"text"`
		DurationMS int64  `json:"duration_ms"`
	}
	if err := decode(raw, &out); err != nil {
		return nil, err
	}
	return &llm.TranscribeResp{Model: req.Model, Provider: p.Name(), Text: out.Text, Duration: float64(out.DurationMS) / 1000}, nil
}

// billableChars counts characters the way DeepSeek bills them: a CJK
// character is 2, everything else 1.
func billableChars(s string) int {
	n := 0
	for _, r := range s {
		if unicode.Is(unicode.Han, r) || unicode.Is(unicode.Hiragana, r) || unicode.Is(unicode.Katakana, r) || unicode.Is(unicode.Hangul, r) {
			n += 2
		} else {
			n++
		}
	}
	return n
}
