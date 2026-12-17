package gemini

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"iter"
	"maps"
	"net/http"
	"strconv"
	"strings"

	llm "github.com/andywang2011/go-llm"
)

// The Gemini 3 TTS models (gemini-3.*-tts) are served by the Interactions
// API (POST /v1beta/interactions) instead of generateContent. Speech,
// SpeechDialogue and SpeechStream build its requests.
//
// API reference: https://aistudio.google.com/docs/speech-generation

const pathInteractions = "/interactions"

// maxDialogueSpeakers is the number of speakers one request may name.
const maxDialogueSpeakers = 2

// usesInteractions reports whether model is a Gemini 3 TTS model.
func usesInteractions(model string) bool {
	return strings.HasPrefix(model, "gemini-3") && strings.Contains(model, "tts")
}

// DialogueTurn is one line of a multi-speaker script.
type DialogueTurn struct {
	// Speaker names the speaker; it must be a key of DialogueReq.Voices.
	Speaker string
	// Text is read verbatim. Inline tags such as <short pause> or <laugh>
	// and CAPITALISED emphasis control delivery.
	Text string
	// Style is an optional short delivery direction for this turn
	// ("whispered urgently", "speaking slowly").
	Style string
}

// DialogueReq asks for a spoken conversation of up to two speakers.
type DialogueReq struct {
	// Model is a Gemini 3 TTS model. Required.
	Model string
	// Turns is the script, in order. Required.
	Turns []DialogueTurn
	// Voices maps each speaker to a prebuilt voice name ("Kore", "Puck").
	// One or two entries; custom voices are not supported in dialogues.
	Voices map[string]string
	// Format is wav (default), pcm, mulaw or alaw.
	Format llm.AudioFormat
	// Extra is merged into the request body.
	Extra  map[string]any
	Header http.Header
}

// audioMIME maps a format to the Interactions mime_type.
func audioMIME(f llm.AudioFormat) (string, error) {
	switch f {
	case "", llm.AudioWAV:
		return "audio/wav", nil
	case llm.AudioPCM:
		return "audio/l16", nil
	case llm.AudioMuLaw:
		return "audio/mulaw", nil
	case llm.AudioALaw:
		return "audio/alaw", nil
	}
	return "", llm.InvalidRequest("gemini speech returns wav, pcm, mulaw or alaw, not %q", f)
}

func textTurn(text, speaker, style string) map[string]any {
	c := map[string]any{"type": "text", "text": text}
	if speaker != "" || style != "" {
		meta := map[string]any{"type": "speech_metadata"}
		if speaker != "" {
			meta["speaker"] = speaker
		}
		if style != "" {
			meta["style"] = style
		}
		c["annotations"] = []any{meta}
	}
	return c
}

func interactionBody(model string, content []any, speechConfig any, mime string, extra map[string]any) map[string]any {
	body := map[string]any{
		"model":             model,
		"input":             []any{map[string]any{"type": "user_input", "content": content}},
		"response_format":   map[string]any{"type": "audio", "mime_type": mime},
		"generation_config": map[string]any{"speech_config": speechConfig},
	}
	maps.Copy(body, extra)
	return body
}

// speechInteractions is Speech for Gemini 3 TTS models. Instructions become
// the turn's style; Speed and Language are not supported.
func (p *Provider) speechInteractions(ctx context.Context, req llm.SpeechReq) (*llm.SpeechResp, error) {
	mime, err := audioMIME(req.Format)
	if err != nil {
		return nil, err
	}
	voice := req.Voice
	if voice == "" {
		voice = DefaultVoice
	}
	body := interactionBody(req.Model, []any{textTurn(req.Text, "", req.Instructions)},
		[]any{map[string]any{"voice": voice}}, mime, req.Extra)
	return p.interact(ctx, req.Model, req.Header, body, req.Format)
}

// SpeechDialogue reads a script of up to two speakers with a Gemini 3 TTS
// model.
//
// API reference: https://aistudio.google.com/docs/speech-generation
func (p *Provider) SpeechDialogue(ctx context.Context, req DialogueReq) (*llm.SpeechResp, error) {
	if !usesInteractions(req.Model) {
		return nil, llm.Unsupported(p.cfg.Name, "dialogues on "+req.Model+" (use a gemini-3.*-tts model)")
	}
	if len(req.Turns) == 0 || len(req.Voices) == 0 || len(req.Voices) > maxDialogueSpeakers {
		return nil, llm.InvalidRequest("gemini: a dialogue needs turns and one or two speaker voices")
	}
	mime, err := audioMIME(req.Format)
	if err != nil {
		return nil, err
	}
	content := make([]any, 0, len(req.Turns))
	for i, t := range req.Turns {
		if _, ok := req.Voices[t.Speaker]; !ok || t.Text == "" {
			return nil, llm.InvalidRequest("gemini: Turns[%d] needs Text and a Speaker named in Voices", i)
		}
		content = append(content, textTurn(t.Text, t.Speaker, t.Style))
	}
	var speakers []any
	for name, voice := range req.Voices {
		speakers = append(speakers, map[string]any{"speaker": name, "voice": voice})
	}
	body := interactionBody(req.Model, content, map[string]any{"speakers": speakers}, mime, req.Extra)
	return p.interact(ctx, req.Model, req.Header, body, req.Format)
}

type interactionReply struct {
	Steps []struct {
		Type    string `json:"type"`
		Content []struct {
			Type     string `json:"type"`
			Data     string `json:"data"`
			MIMEType string `json:"mime_type"`
		} `json:"content"`
	} `json:"steps"`
	Usage struct {
		Input  int64 `json:"total_input_tokens"`
		Output int64 `json:"total_output_tokens"`
		Total  int64 `json:"total_tokens"`
	} `json:"usage"`
}

func (p *Provider) interact(ctx context.Context, model string, header http.Header, body map[string]any, format llm.AudioFormat) (*llm.SpeechResp, error) {
	raw, err := p.post(ctx, pathInteractions, model, header, body, true)
	if err != nil {
		return nil, err
	}
	var r interactionReply
	if err := json.Unmarshal(raw, &r); err != nil {
		return nil, &llm.Error{Provider: p.cfg.Name, Model: model, Message: "unreadable Interactions reply: " + truncate(string(raw), 200)}
	}
	var audio []byte
	mime := ""
	for _, st := range r.Steps {
		if st.Type != "model_output" {
			continue
		}
		for _, c := range st.Content {
			if c.Type != "audio" || c.Data == "" {
				continue
			}
			data, err := base64.StdEncoding.DecodeString(c.Data)
			if err != nil {
				return nil, &llm.Error{Provider: p.cfg.Name, Model: model, Message: "undecodable audio in the reply"}
			}
			if mime == "" {
				mime = c.MIMEType
			}
			if format == llm.AudioWAV || format == "" {
				if audio == nil { // a WAV file is not concatenable: keep the first
					audio = data
				}
				continue
			}
			audio = append(audio, data...)
		}
	}
	if len(audio) == 0 {
		return nil, &llm.Error{Provider: p.cfg.Name, Model: model, Message: "no audio in the response"}
	}
	if mime == "" {
		mime, _ = audioMIME(format)
	}
	if format == llm.AudioPCM {
		mime = "audio/pcm;rate=" + strconv.Itoa(defaultSampleRate)
	}
	return &llm.SpeechResp{Model: model, Provider: p.cfg.Name, Audio: audio, MIMEType: mime,
		Usage: llm.Usage{InputTokens: r.Usage.Input, OutputTokens: r.Usage.Output, TotalTokens: r.Usage.Total}}, nil
}

// SpeechStream yields the audio of a Gemini 3 TTS model as it is produced:
// headerless 16-bit mono PCM at 24 kHz (audio/l16), which the chunks join
// into. Instructions become the turn's style.
//
// API reference: https://aistudio.google.com/docs/speech-generation
func (p *Provider) SpeechStream(ctx context.Context, req llm.SpeechReq) iter.Seq2[[]byte, error] {
	return func(yield func([]byte, error) bool) {
		if !usesInteractions(req.Model) {
			yield(nil, llm.Unsupported(p.cfg.Name, "streaming speech on "+req.Model+" (use a gemini-3.*-tts model)"))
			return
		}
		voice := req.Voice
		if voice == "" {
			voice = DefaultVoice
		}
		body := interactionBody(req.Model, []any{textTurn(req.Text, "", req.Instructions)},
			[]any{map[string]any{"voice": voice}}, "audio/l16", req.Extra)
		body["stream"] = true
		resp, cancel, err := p.send(ctx, pathInteractions, req.Model, req.Header, body, false)
		if err != nil {
			yield(nil, err)
			return
		}
		defer cancel()
		defer resp.Body.Close()
		sc := bufio.NewScanner(resp.Body)
		sc.Buffer(make([]byte, 0, 64<<10), 8<<20)
		for sc.Scan() {
			data, ok := strings.CutPrefix(sc.Text(), "data:")
			if !ok {
				continue
			}
			var ev struct {
				EventType string `json:"event_type"`
				Delta     struct {
					Type string `json:"type"`
					Data string `json:"data"`
				} `json:"delta"`
			}
			if json.Unmarshal([]byte(strings.TrimSpace(data)), &ev) != nil || ev.EventType != "step.delta" || ev.Delta.Type != "audio" {
				continue
			}
			chunk, err := base64.StdEncoding.DecodeString(ev.Delta.Data)
			if err != nil {
				yield(nil, &llm.Error{Provider: p.cfg.Name, Model: req.Model, Message: "undecodable audio chunk"})
				return
			}
			if !yield(chunk, nil) {
				return
			}
		}
		if err := sc.Err(); err != nil {
			yield(nil, p.wrapErr(req.Model, err))
		}
	}
}
