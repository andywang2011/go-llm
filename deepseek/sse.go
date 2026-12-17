package deepseek

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"iter"
)

// SSEEvent is one server-sent event of a raw stream. Event is the "event:"
// name (empty for chat-style streams that only use "data:") and Data the
// JSON payload.
type SSEEvent struct {
	Event string
	Data  json.RawMessage
}

// readSSE yields events until "data: [DONE]" or EOF and closes body.
func readSSE(body io.ReadCloser) iter.Seq2[*SSEEvent, error] {
	return func(yield func(*SSEEvent, error) bool) {
		defer body.Close()
		sc := bufio.NewScanner(body)
		sc.Buffer(make([]byte, 0, 64<<10), 4<<20)
		var event string
		for sc.Scan() {
			line := bytes.TrimSpace(sc.Bytes())
			if name, ok := bytes.CutPrefix(line, []byte("event:")); ok {
				event = string(bytes.TrimSpace(name))
				continue
			}
			data, ok := bytes.CutPrefix(line, []byte("data:"))
			if !ok {
				continue
			}
			data = bytes.TrimSpace(data)
			if string(data) == "[DONE]" {
				return
			}
			ev := &SSEEvent{Event: event, Data: append(json.RawMessage(nil), data...)}
			event = ""
			if !yield(ev, nil) {
				return
			}
		}
		if err := sc.Err(); err != nil {
			yield(nil, err)
		}
	}
}
