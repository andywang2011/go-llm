package qwen

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"strconv"

	llm "github.com/andywang2011/go-llm"
)

// pathVoice manages cloned and designed voices.
const pathVoice = "/services/audio/tts/customization"

// voiceModel is the model name the customization API requires.
const voiceModel = "voice-enrollment"

// Voice is a custom voice.
type Voice struct {
	ID          string
	TargetModel string
	Status      string
}

// CloneVoiceReq creates a voice from a short recording.
type CloneVoiceReq struct {
	// TargetModel is the TTS model that will speak with the voice. Required.
	TargetModel string
	// Prefix names the voice, up to ten letters or digits. Required.
	Prefix string
	// AudioURL or Audio (wav, mp3, m4a bytes) is the sample, 10 to 20 seconds
	// of clear speech.
	AudioURL string
	Audio    []byte
	MIMEType string
	// Language is one language hint such as "zh" or "en".
	Language string
	Header   http.Header
}

// CreateVoice clones a voice and returns its id for [llm.SpeechReq.Voice].
//
// API reference: https://platform.qianwenai.com/docs/openapi-voice-clone-design-http-api.json
func (p *Provider) CreateVoice(ctx context.Context, req CloneVoiceReq) (*Voice, error) {
	if req.TargetModel == "" || req.Prefix == "" {
		return nil, llm.InvalidRequest("qwen: a voice needs TargetModel and Prefix")
	}
	audio := req.AudioURL
	if audio == "" && len(req.Audio) > 0 {
		mime := req.MIMEType
		if mime == "" {
			mime = "audio/wav"
		}
		audio = "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(req.Audio)
	}
	if audio == "" {
		return nil, llm.InvalidRequest("qwen: a voice needs AudioURL or Audio")
	}
	input := map[string]any{"action": "create_voice", "target_model": req.TargetModel, "prefix": req.Prefix, "audio": map[string]any{"data": audio}}
	if req.Language != "" {
		input["language_hints"] = []string{req.Language}
	}
	var out voiceReply
	if err := p.voiceCall(ctx, req.Header, input, &out); err != nil {
		return nil, err
	}
	return &Voice{ID: out.Output.VoiceID, TargetModel: req.TargetModel}, nil
}

type voiceReply struct {
	Output struct {
		VoiceID   string `json:"voice_id"`
		VoiceList []struct {
			VoiceID     string `json:"voice_id"`
			TargetModel string `json:"target_model"`
			Status      string `json:"status"`
		} `json:"voice_list"`
		Base struct {
			Code int    `json:"status_code"`
			Msg  string `json:"status_msg"`
		} `json:"base_resp"`
	} `json:"output"`
}

func (p *Provider) voiceCall(ctx context.Context, h http.Header, input map[string]any, out *voiceReply) error {
	raw, err := p.call(ctx, http.MethodPost, p.cfg.NativeBaseURL+pathVoice, voiceModel, h, map[string]any{"model": voiceModel, "input": input})
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return &llm.Error{Provider: p.Name(), Model: voiceModel, Message: "malformed response: " + err.Error()}
	}
	if c := out.Output.Base.Code; c != 0 {
		return &llm.Error{Provider: p.Name(), Model: voiceModel, Code: strconv.Itoa(c), Message: out.Output.Base.Msg}
	}
	return nil
}

// ListVoices lists the custom voices whose id starts with prefix.
//
// API reference: https://platform.qianwenai.com/docs/openapi-voice-clone-design-http-api.json
func (p *Provider) ListVoices(ctx context.Context, prefix string) ([]Voice, error) {
	input := map[string]any{"action": "list_voice", "page_size": 100, "page_index": 0}
	if prefix != "" {
		input["prefix"] = prefix
	}
	var out voiceReply
	if err := p.voiceCall(ctx, nil, input, &out); err != nil {
		return nil, err
	}
	voices := make([]Voice, 0, len(out.Output.VoiceList))
	for _, v := range out.Output.VoiceList {
		voices = append(voices, Voice{ID: v.VoiceID, TargetModel: v.TargetModel, Status: v.Status})
	}
	return voices, nil
}

// DeleteVoice deletes a custom voice.
//
// API reference: https://platform.qianwenai.com/docs/openapi-voice-clone-design-http-api.json
func (p *Provider) DeleteVoice(ctx context.Context, id string) error {
	var out voiceReply
	return p.voiceCall(ctx, nil, map[string]any{"action": "delete_voice", "voice_id": id}, &out)
}
