package qwen

import (
	"context"
	"encoding/base64"
	"maps"
	"net/http"

	llm "github.com/andywang2011/go-llm"
)

// pathMusic is the Fun-Music generation endpoint.
const pathMusic = "/services/audio/music/generation"

// Audio generation models.
const (
	// ModelAudioGen generates speech, podcasts and sound from a text prompt and
	// up to three reference voices (qwen-audio-3.1-tts-next).
	ModelAudioGen = "qwen-audio-3.1-tts-next"
	// ModelMusic and ModelMusicPreview generate songs.
	ModelMusic        = "fun-music-v1"
	ModelMusicPreview = "fun-music-preview"
)

// Gender picks the vocalist of [MusicReq].
type Gender string

// Vocalist genders.
const (
	GenderFemale Gender = "female"
	GenderMale   Gender = "male"
)

// Reference is a reference voice for [AudioGenReq]: at most 30 seconds and
// 10 MB of wav, mp3 or ogg opus.
type Reference struct {
	URL      string
	Data     []byte
	MIMEType string
}

// AudioGenReq asks qwen-audio-3.1-tts-next for audio. The prompt cites the
// reference voices in order as @voice1, @voice2, @voice3.
type AudioGenReq struct {
	Model string
	// TextPrompt describes the audio or holds the text to speak (up to 3000
	// characters).
	TextPrompt string
	References []Reference
	// Format is wav (default), mp3 or pcm.
	Format llm.AudioFormat
	// SampleRate defaults to 48000; Channels to 2; Volume to 50 (0 to 100);
	// Rate to 1.0 (0.5 to 2.0). Zero values keep the defaults.
	SampleRate, Channels, Volume int
	Rate                         float64
	// Extra is merged into "input" (seed, enable_aigc_tag, bit_rate, quality).
	Extra  map[string]any
	Header http.Header
}

// AudioResp is generated audio, downloaded from the 24-hour result URL.
type AudioResp struct {
	Model    string
	Audio    []byte
	MIMEType string
	URL      string
	// Duration is in seconds; Lyrics is set by music models.
	Duration float64
	Lyrics   string
}

// GenerateAudio creates audio from a text prompt and optional reference voices.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/audio-generation
func (p *Provider) GenerateAudio(ctx context.Context, req AudioGenReq) (*AudioResp, error) {
	if req.TextPrompt == "" {
		return nil, llm.InvalidRequest("qwen: audio generation needs a TextPrompt")
	}
	if len(req.References) > 3 {
		return nil, llm.InvalidRequest("qwen: at most three reference voices")
	}
	model := req.Model
	if model == "" {
		model = ModelAudioGen
	}
	input := map[string]any{"text_prompt": req.TextPrompt}
	if len(req.References) > 0 {
		refs := make([]any, len(req.References))
		for i, r := range req.References {
			switch {
			case r.URL != "":
				refs[i] = map[string]any{"audio_url": r.URL}
			case len(r.Data) > 0:
				mime := r.MIMEType
				if mime == "" {
					mime = "audio/wav"
				}
				refs[i] = map[string]any{"audio_data": "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(r.Data)}
			default:
				return nil, llm.InvalidRequest("References[%d] needs URL or Data", i)
			}
		}
		input["references"] = refs
	}
	if req.Format != "" {
		input["format"] = string(req.Format)
	}
	if req.SampleRate > 0 {
		input["sample_rate"] = req.SampleRate
	}
	if req.Channels > 0 {
		input["channels"] = req.Channels
	}
	if req.Volume > 0 {
		input["volume"] = req.Volume
	}
	if req.Rate > 0 {
		input["rate"] = req.Rate
	}
	maps.Copy(input, req.Extra)
	return p.generated(ctx, pathSynthesizer, model, req.Header, input)
}

// MusicReq asks Fun-Music for a song from a description, lyrics or both.
type MusicReq struct {
	// Model is ModelMusic (default) or ModelMusicPreview.
	Model string
	// Prompt describes the style (v1 needs Prompt or Lyrics; preview needs
	// Prompt). Lyrics wins when both are given.
	Prompt string
	Lyrics string
	// Instrumental drops the vocals.
	Instrumental bool
	// Gender is the vocalist (v1 only); default female.
	Gender Gender
	// Format is mp3 (default) or wav.
	Format llm.AudioFormat
	Extra  map[string]any
	Header http.Header
}

// GenerateMusic creates a song.
//
// API reference: https://platform.qianwenai.com/docs/openapi-fun-music.json
func (p *Provider) GenerateMusic(ctx context.Context, req MusicReq) (*AudioResp, error) {
	if req.Prompt == "" && req.Lyrics == "" {
		return nil, llm.InvalidRequest("qwen: music needs a Prompt or Lyrics")
	}
	model := req.Model
	if model == "" {
		model = ModelMusic
	}
	input := map[string]any{}
	if req.Prompt != "" {
		input["prompt"] = req.Prompt
	}
	if req.Lyrics != "" {
		input["lyrics"] = req.Lyrics
	}
	if req.Instrumental {
		input["is_instrumental"] = true
	}
	if req.Gender != "" {
		input["gender"] = string(req.Gender)
	}
	if req.Format != "" {
		input["format"] = string(req.Format)
	}
	maps.Copy(input, req.Extra)
	return p.generated(ctx, pathMusic, model, req.Header, input)
}

// generated posts a generation request, then downloads the result URL.
func (p *Provider) generated(ctx context.Context, path, model string, header http.Header, input map[string]any) (*AudioResp, error) {
	var out struct {
		Output struct {
			Audio struct {
				URL      string  `json:"url"`
				Duration float64 `json:"duration"`
			} `json:"audio"`
			ExtraInfo struct {
				Lyrics string `json:"lyrics"`
			} `json:"extra_info"`
		} `json:"output"`
	}
	if err := p.postJSON(ctx, path, model, header, map[string]any{"model": model, "input": input}, &out); err != nil {
		return nil, err
	}
	if out.Output.Audio.URL == "" {
		return nil, &llm.Error{Provider: p.Name(), Model: model, Message: "no audio in the response"}
	}
	data, mime, err := p.fetch(ctx, out.Output.Audio.URL)
	if err != nil {
		return nil, err
	}
	return &AudioResp{Model: model, Audio: data, MIMEType: mime, URL: out.Output.Audio.URL,
		Duration: out.Output.Audio.Duration, Lyrics: out.Output.ExtraInfo.Lyrics}, nil
}
