package llm

import (
	"context"
	"net/http"
	"strings"
)

// AudioFormat is an audio container or encoding.
type AudioFormat string

// Audio formats.
const (
	AudioMP3  AudioFormat = "mp3"
	AudioWAV  AudioFormat = "wav"
	AudioOpus AudioFormat = "opus"
	AudioAAC  AudioFormat = "aac"
	AudioFLAC AudioFormat = "flac"
	AudioPCM  AudioFormat = "pcm"
	// AudioMuLaw and AudioALaw are the G.711 telephony encodings.
	AudioMuLaw AudioFormat = "mulaw"
	AudioALaw  AudioFormat = "alaw"
)

// SpeechReq asks for text to be spoken (text to speech).
type SpeechReq struct {
	// Model is the speech model or alias (gpt-4o-mini-tts,
	// gemini-2.5-flash-preview-tts, qwen3-tts-flash, ...). Required.
	Model string
	// Provider bypasses routing when set.
	Provider string
	// Text is the text to speak. Required.
	Text string
	// Voice is the vendor's voice name (alloy, Kore, Cherry, ...); empty uses
	// the provider default.
	Voice string
	// Format is the audio format (AudioFormat constants). Empty uses the
	// provider default; vendors that support one format ignore it.
	Format AudioFormat
	// Instructions steer tone and style where supported ("cheerful, slow").
	Instructions string
	// Speed is the playback rate where supported; 0 leaves the default.
	Speed float64
	// Language is a language hint where supported (BCP 47 or the vendor's name).
	Language string
	// Extra holds vendor fields merged into the request body.
	Extra map[string]any
	// Header holds extra headers for this call.
	Header http.Header
}

// SpeechResp is the spoken audio.
type SpeechResp struct {
	Model    string
	Provider string
	// Audio is the encoded audio.
	Audio []byte
	// MIMEType describes Audio ("audio/mpeg", "audio/wav", ...).
	MIMEType string
	// URL is set when the vendor returns a download link (it may expire).
	URL   string
	Usage Usage
}

// TranscribeReq asks for audio to be turned into text (speech to text).
type TranscribeReq struct {
	// Model is the transcription model or alias (gpt-4o-transcribe,
	// whisper-1, qwen3-asr-flash, gemini-2.5-flash, ...). Required.
	Model string
	// Provider bypasses routing when set.
	Provider string
	// Audio is the audio file content. Audio or URL is required.
	Audio []byte
	// Filename names the audio ("meeting.mp3"); vendors use its extension
	// to detect the format when MIMEType is empty.
	Filename string
	// MIMEType of Audio ("audio/mpeg", "audio/wav", ...).
	MIMEType string
	// URL is a public URL of the audio, for vendors that fetch it.
	URL string
	// Language is the spoken language (ISO 639-1, "en", "zh"); empty detects it.
	Language string
	// Prompt gives context: names, terms, style of the previous segment.
	Prompt string
	// Timestamps asks for segment timestamps where supported.
	Timestamps bool
	// Extra holds vendor fields merged into the request.
	Extra map[string]any
	// Header holds extra headers for this call.
	Header http.Header
}

// Segment is a timed piece of a transcript.
type Segment struct {
	// Start and End are seconds from the beginning of the audio.
	Start, End float64
	Text       string
}

// TranscribeResp is the transcript.
type TranscribeResp struct {
	Model    string
	Provider string
	Text     string
	// Language is the detected or given language, when reported.
	Language string
	// Duration is the audio length in seconds, when reported.
	Duration float64
	// Segments are set when Timestamps was requested and supported.
	Segments []Segment
	Usage    Usage
}

// AudioMIMEType returns the MIME type for an audio format name or file
// extension ("mp3", ".wav", ...); "" when unknown.
func AudioMIMEType(format string) string {
	switch strings.ToLower(strings.TrimPrefix(format, ".")) {
	case "mp3", "mpeg", "mpga":
		return "audio/mpeg"
	case "wav", "wave":
		return "audio/wav"
	case "opus", "ogg", "oga":
		return "audio/ogg"
	case "aac":
		return "audio/aac"
	case "flac":
		return "audio/flac"
	case "m4a", "mp4":
		return "audio/mp4"
	case "webm":
		return "audio/webm"
	case "pcm":
		return "audio/pcm"
	}
	return ""
}

// Speech implements [Client].
func (c *client) Speech(ctx context.Context, req SpeechReq) (*SpeechResp, error) {
	if req.Model == "" && req.Provider == "" {
		return nil, InvalidRequest("Model is required")
	}
	if strings.TrimSpace(req.Text) == "" {
		return nil, InvalidRequest("Text is required")
	}
	return invoke(ctx, c, OpSpeech, req.Model, req.Provider, CapSpeech, retryAll,
		func(p Provider, model string) (*SpeechResp, error) {
			r := req
			r.Model = model
			resp, err := p.(SpeechProvider).Speech(ctx, r)
			if err != nil {
				return nil, err
			}
			if resp.Provider == "" {
				resp.Provider = p.Name()
			}
			return resp, nil
		},
		func(r *SpeechResp) Usage { return r.Usage })
}

// Transcribe implements [Client].
func (c *client) Transcribe(ctx context.Context, req TranscribeReq) (*TranscribeResp, error) {
	if req.Model == "" && req.Provider == "" {
		return nil, InvalidRequest("Model is required")
	}
	if len(req.Audio) == 0 && req.URL == "" {
		return nil, InvalidRequest("Audio or URL is required")
	}
	if req.MIMEType == "" {
		if i := strings.LastIndexByte(req.Filename, '.'); i >= 0 {
			req.MIMEType = AudioMIMEType(req.Filename[i:])
		}
	}
	return invoke(ctx, c, OpTranscribe, req.Model, req.Provider, CapTranscribe, retryAll,
		func(p Provider, model string) (*TranscribeResp, error) {
			r := req
			r.Model = model
			resp, err := p.(TranscribeProvider).Transcribe(ctx, r)
			if err != nil {
				return nil, err
			}
			if resp.Provider == "" {
				resp.Provider = p.Name()
			}
			return resp, nil
		},
		func(r *TranscribeResp) Usage { return r.Usage })
}
