package qwen

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"iter"
	"net/http"
	"strings"

	llm "github.com/andywang2011/go-llm"
)

// SpeechStream yields audio chunks as the model produces them (server-sent
// events), for qwen3-tts-flash, qwen-audio-* and cosyvoice-* models. The chunks
// are in the requested Format (the synthesizer models) or 24 kHz WAV/PCM data
// (qwen3-tts-flash) and join into one audio stream.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/speech-synthesis/qwen-audio-tts/http-api.md
func (p *Provider) SpeechStream(ctx context.Context, req llm.SpeechReq) iter.Seq2[[]byte, error] {
	return func(yield func([]byte, error) bool) {
		if isMiniMax(req.Model) {
			yield(nil, llm.Unsupported(p.Name(), "streaming speech on "+req.Model))
			return
		}
		path, input := speechInput(req)
		h := req.Header.Clone()
		if h == nil {
			h = http.Header{}
		}
		h.Set("X-DashScope-SSE", "enable")
		resp, err := p.open(ctx, p.cfg.NativeBaseURL+path, req.Model, h, map[string]any{"model": req.Model, "input": input})
		if err != nil {
			yield(nil, err)
			return
		}
		defer resp.Body.Close()
		sc := bufio.NewScanner(resp.Body)
		sc.Buffer(make([]byte, 0, 64<<10), 16<<20)
		for sc.Scan() {
			data, ok := strings.CutPrefix(sc.Text(), "data:")
			if !ok {
				continue
			}
			var ev struct {
				Code    string `json:"code"`
				Message string `json:"message"`
				Output  struct {
					Audio struct {
						Data string `json:"data"`
					} `json:"audio"`
				} `json:"output"`
			}
			if err := json.Unmarshal([]byte(strings.TrimSpace(data)), &ev); err != nil {
				continue
			}
			if ev.Code != "" {
				yield(nil, &llm.Error{Provider: p.Name(), Model: req.Model, Code: ev.Code, Message: ev.Message})
				return
			}
			if ev.Output.Audio.Data == "" {
				continue
			}
			chunk, err := base64.StdEncoding.DecodeString(ev.Output.Audio.Data)
			if err != nil {
				yield(nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "undecodable audio chunk"})
				return
			}
			if !yield(chunk, nil) {
				return
			}
		}
		if err := sc.Err(); err != nil {
			yield(nil, err)
		}
	}
}
