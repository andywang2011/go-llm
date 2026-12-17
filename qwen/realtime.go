package qwen

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"iter"
	"net/http"
	"net/url"
	"strings"
	"sync"

	llm "github.com/andywang2011/go-llm"
	"github.com/coder/websocket"
)

// pathRealtime is the realtime WebSocket path, relative to the host root.
const pathRealtime = "/api-ws/v1/realtime"

// RealtimeEventType names a client or server event of the realtime protocol.
type RealtimeEventType string

// Client events.
const (
	EventSessionUpdate        RealtimeEventType = "session.update"
	EventSessionFinish        RealtimeEventType = "session.finish"
	EventAudioAppend          RealtimeEventType = "input_audio_buffer.append"
	EventAudioCommit          RealtimeEventType = "input_audio_buffer.commit"
	EventAudioClear           RealtimeEventType = "input_audio_buffer.clear"
	EventImageAppend          RealtimeEventType = "input_image_buffer.append"
	EventTextAppend           RealtimeEventType = "input_text_buffer.append"
	EventTextCommit           RealtimeEventType = "input_text_buffer.commit"
	EventTextClear            RealtimeEventType = "input_text_buffer.clear"
	EventResponseCreate       RealtimeEventType = "response.create"
	EventResponseCancel       RealtimeEventType = "response.cancel"
	EventConversationItemSend RealtimeEventType = "conversation.item.create"
)

// Server events.
const (
	EventError                RealtimeEventType = "error"
	EventSessionCreated       RealtimeEventType = "session.created"
	EventSessionUpdated       RealtimeEventType = "session.updated"
	EventSessionFinished      RealtimeEventType = "session.finished"
	EventSpeechStarted        RealtimeEventType = "input_audio_buffer.speech_started"
	EventSpeechStopped        RealtimeEventType = "input_audio_buffer.speech_stopped"
	EventAudioCommitted       RealtimeEventType = "input_audio_buffer.committed"
	EventItemCreated          RealtimeEventType = "conversation.item.created"
	EventInputTranscriptDelta RealtimeEventType = "conversation.item.input_audio_transcription.delta"
	// EventInputTranscriptText is the streaming result of the ASR models (they
	// name it .text, not .delta).
	EventInputTranscriptText RealtimeEventType = "conversation.item.input_audio_transcription.text"
	EventInputTranscriptDone RealtimeEventType = "conversation.item.input_audio_transcription.completed"
	EventResponseCreated     RealtimeEventType = "response.created"
	EventTextDelta           RealtimeEventType = "response.text.delta"
	EventAudioDelta          RealtimeEventType = "response.audio.delta"
	EventAudioDone           RealtimeEventType = "response.audio.done"
	EventTranscriptDelta     RealtimeEventType = "response.audio_transcript.delta"
	EventTranscriptDone      RealtimeEventType = "response.audio_transcript.done"
	EventToolCallDone        RealtimeEventType = "response.function_call_arguments.done"
	EventResponseDone        RealtimeEventType = "response.done"
)

// RealtimeOpts opens a realtime session.
type RealtimeOpts struct {
	// Model selects the family: qwen3.5-omni-plus-realtime and
	// qwen3.8-omni-flash-realtime (voice and video conversation),
	// qwen-audio-3.1-realtime-plus and -flash (voice conversation),
	// qwen3-tts-flash-realtime (text to speech) or qwen3-asr-flash-realtime
	// (speech recognition). Required.
	Model  string
	Header http.Header
}

// RealtimeSession is one open realtime WebSocket. The protocol is the same
// for every family: configure with [RealtimeSession.Update], send audio or
// text, and read [RealtimeSession.Events]. Sends may run concurrently with
// Events; sends are serialized internally.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/realtime-api/overview.md
type RealtimeSession struct {
	p    *Provider
	conn *websocket.Conn
	mu   sync.Mutex
	done bool
}

// Realtime opens a realtime session and returns once the connection is up; the
// first event is session.created. Close the session when done.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/real-time-multimodal/websocket-access.md
func (p *Provider) Realtime(ctx context.Context, opts RealtimeOpts) (*RealtimeSession, error) {
	if opts.Model == "" {
		return nil, llm.InvalidRequest("qwen: a realtime session needs a Model")
	}
	root := strings.TrimSuffix(p.cfg.NativeBaseURL, "/api/v1")
	u, err := url.Parse(root + pathRealtime)
	if err != nil {
		return nil, fmt.Errorf("qwen: %w", err)
	}
	switch u.Scheme {
	case "https":
		u.Scheme = "wss"
	case "http":
		u.Scheme = "ws"
	}
	u.RawQuery = url.Values{"model": {opts.Model}}.Encode()
	h := http.Header{}
	for k, v := range llm.MergeHeaders(p.cfg.Headers, p.cfg.HeaderFunc, opts.Model, opts.Header) {
		h[k] = v
	}
	h.Set("Authorization", "Bearer "+p.cfg.APIKey)
	conn, resp, err := websocket.Dial(ctx, u.String(), &websocket.DialOptions{HTTPClient: p.hc, HTTPHeader: h})
	if err != nil {
		if resp != nil {
			return nil, &llm.Error{Provider: p.Name(), Model: opts.Model, StatusCode: resp.StatusCode,
				Message: "websocket handshake failed: " + resp.Status, RetryAfter: llm.RetryAfterHeader(resp.Header)}
		}
		return nil, err
	}
	conn.SetReadLimit(16 << 20)
	return &RealtimeSession{p: p, conn: conn}, nil
}

// Send writes one client event. fields are merged into the event object next
// to its type.
func (s *RealtimeSession) Send(ctx context.Context, typ RealtimeEventType, fields map[string]any) error {
	ev := map[string]any{"type": string(typ), "event_id": newEventID()}
	for k, v := range fields {
		ev[k] = v
	}
	b, err := json.Marshal(ev)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.conn.Write(ctx, websocket.MessageText, b)
}

// Update sends session.update with the given session settings (voice,
// modalities, instructions, turn_detection, tools, audio formats, ...); see
// the documentation of the model family for the fields.
func (s *RealtimeSession) Update(ctx context.Context, session map[string]any) error {
	return s.Send(ctx, EventSessionUpdate, map[string]any{"session": session})
}

// AppendAudio sends a chunk of 16 kHz, 16-bit, mono PCM (20 to 100 ms works
// well).
func (s *RealtimeSession) AppendAudio(ctx context.Context, pcm []byte) error {
	return s.Send(ctx, EventAudioAppend, map[string]any{"audio": base64.StdEncoding.EncodeToString(pcm)})
}

// AppendImage sends a JPEG frame for the omni models (after some audio).
func (s *RealtimeSession) AppendImage(ctx context.Context, jpeg []byte) error {
	return s.Send(ctx, EventImageAppend, map[string]any{"image": base64.StdEncoding.EncodeToString(jpeg)})
}

// CommitAudio ends the user's turn when turn detection is off.
func (s *RealtimeSession) CommitAudio(ctx context.Context) error {
	return s.Send(ctx, EventAudioCommit, nil)
}

// AppendText adds text for a text-to-speech session.
func (s *RealtimeSession) AppendText(ctx context.Context, text string) error {
	return s.Send(ctx, EventTextAppend, map[string]any{"text": text})
}

// CommitText forces synthesis of the buffered text.
func (s *RealtimeSession) CommitText(ctx context.Context) error {
	return s.Send(ctx, EventTextCommit, nil)
}

// CreateResponse asks the model to answer now (needed with turn detection off
// and after a tool result).
func (s *RealtimeSession) CreateResponse(ctx context.Context) error {
	return s.Send(ctx, EventResponseCreate, nil)
}

// CancelResponse stops the response in progress.
func (s *RealtimeSession) CancelResponse(ctx context.Context) error {
	return s.Send(ctx, EventResponseCancel, nil)
}

// SendToolResult returns the output of a function call; follow it with
// [RealtimeSession.CreateResponse].
func (s *RealtimeSession) SendToolResult(ctx context.Context, callID, output string) error {
	return s.Send(ctx, EventConversationItemSend, map[string]any{"item": map[string]any{
		"type": "function_call_output", "call_id": callID, "output": output}})
}

// Finish tells the server no more input follows (text to speech and speech
// recognition sessions); the server delivers what is pending, sends
// session.finished and the events end.
func (s *RealtimeSession) Finish(ctx context.Context) error {
	return s.Send(ctx, EventSessionFinish, nil)
}

// Close closes the connection.
func (s *RealtimeSession) Close() error {
	s.mu.Lock()
	s.done = true
	s.mu.Unlock()
	return s.conn.Close(websocket.StatusNormalClosure, "")
}

// RealtimeEvent is one server event. Raw holds the whole JSON; the other
// fields are filled for the events that carry them.
type RealtimeEvent struct {
	Type RealtimeEventType
	Raw  json.RawMessage
	// ItemID names the conversation item of the event.
	ItemID string
	// Delta is the text of a text, transcript or transcription delta; Text
	// (transcripts and tool arguments) is the complete value of the matching
	// ".done" or ".completed" event.
	Delta string
	Text  string
	// Audio is the decoded PCM of response.audio.delta (24 kHz, 16-bit, mono
	// unless the session says otherwise).
	Audio []byte
	// Stash is the unconfirmed tail of a streaming transcription: the preview
	// is Delta followed by Stash.
	Stash string
	// ToolCall is set by response.function_call_arguments.done.
	ToolCall *llm.ToolCall
	// Usage is set by response.done.
	Usage *llm.Usage
	// Status is the response status of response.created and response.done.
	Status string
	// Err is set by error events; invalid_request_error keeps the session open.
	Err *llm.Error
}

// Events yields server events until the session finishes, the connection
// closes or ctx ends. Error events are yielded as events with Err set.
func (s *RealtimeSession) Events(ctx context.Context) iter.Seq2[*RealtimeEvent, error] {
	return func(yield func(*RealtimeEvent, error) bool) {
		for {
			typ, data, err := s.conn.Read(ctx)
			if err != nil {
				s.mu.Lock()
				closed := s.done
				s.mu.Unlock()
				if closed || websocket.CloseStatus(err) == websocket.StatusNormalClosure {
					return
				}
				yield(nil, err)
				return
			}
			if typ != websocket.MessageText {
				continue
			}
			ev, err := s.p.parseRealtime(data)
			if err != nil {
				if !yield(nil, err) {
					return
				}
				continue
			}
			if !yield(ev, nil) {
				return
			}
			if ev.Type == EventSessionFinished {
				return
			}
		}
	}
}

func (p *Provider) parseRealtime(data []byte) (*RealtimeEvent, error) {
	var m struct {
		Type       string `json:"type"`
		ItemID     string `json:"item_id"`
		Delta      string `json:"delta"`
		Text       string `json:"text"`
		Stash      string `json:"stash"`
		Transcript string `json:"transcript"`
		CallID     string `json:"call_id"`
		Name       string `json:"name"`
		Arguments  string `json:"arguments"`
		Error      struct {
			Type    string `json:"type"`
			Code    string `json:"code"`
			Message string `json:"message"`
			Param   string `json:"param"`
		} `json:"error"`
		Response struct {
			Status string `json:"status"`
			Usage  *struct {
				Total  int64 `json:"total_tokens"`
				Input  int64 `json:"input_tokens"`
				Output int64 `json:"output_tokens"`
			} `json:"usage"`
		} `json:"response"`
	}
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, &llm.Error{Provider: p.Name(), Message: "malformed realtime event: " + err.Error()}
	}
	ev := &RealtimeEvent{Type: RealtimeEventType(m.Type), Raw: json.RawMessage(data), ItemID: m.ItemID, Stash: m.Stash, Status: m.Response.Status}
	switch ev.Type {
	case EventAudioDelta:
		b, err := base64.StdEncoding.DecodeString(m.Delta)
		if err != nil {
			return nil, &llm.Error{Provider: p.Name(), Message: "undecodable audio in a realtime event"}
		}
		ev.Audio = b
	case EventTextDelta, EventTranscriptDelta, EventInputTranscriptDelta:
		ev.Delta = m.Delta
		if ev.Delta == "" {
			ev.Delta = m.Text
		}
	case EventInputTranscriptText:
		ev.Delta = m.Text
	case EventTranscriptDone, EventInputTranscriptDone:
		ev.Text = m.Transcript
	case EventToolCallDone:
		ev.Text = m.Arguments
		ev.ToolCall = &llm.ToolCall{ID: m.CallID, Name: m.Name, Arguments: m.Arguments}
	case EventResponseDone:
		if u := m.Response.Usage; u != nil {
			ev.Usage = &llm.Usage{InputTokens: u.Input, OutputTokens: u.Output, TotalTokens: u.Total}
		}
	case EventError:
		ev.Err = &llm.Error{Provider: p.Name(), Type: m.Error.Type, Code: m.Error.Code, Message: m.Error.Message}
	}
	return ev, nil
}

// newEventID returns a client event id.
func newEventID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return fmt.Sprintf("event_%x", b)
}
