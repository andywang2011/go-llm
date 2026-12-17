// Stream a chat answer to a browser as Server-Sent Events, and keep the full
// answer (for storage or billing) with a StreamAccumulator. Closing the
// browser tab cancels the request context, which stops the upstream stream.
//
//	OPENAI_API_KEY=... go run ./04-stream-sse
//	curl -N 'localhost:8080/chat?q=write+a+haiku'
package main

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

func main() {
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	if err != nil {
		log.Fatal(err)
	}
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()

	http.HandleFunc("/chat", func(w http.ResponseWriter, r *http.Request) {
		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "streaming unsupported", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")

		var acc llm.StreamAccumulator
		stream := c.ChatStream(r.Context(), llm.ChatReq{
			Model:    "gpt-4o-mini",
			Messages: []llm.Message{llm.User(r.URL.Query().Get("q"))},
		})
		for ev, err := range stream {
			if err != nil {
				writeEvent(w, "error", map[string]string{"message": err.Error()})
				flusher.Flush()
				return
			}
			acc.Add(ev)
			if ev.TextDelta != "" {
				writeEvent(w, "delta", map[string]string{"text": ev.TextDelta})
				flusher.Flush()
			}
		}
		full := acc.Resp()
		writeEvent(w, "done", map[string]any{"finish": full.FinishReason, "tokens": full.Usage.TotalTokens})
		flusher.Flush()
		log.Printf("answered %d chars, %d tokens", len(full.Text()), full.Usage.TotalTokens)
	})
	srv := &http.Server{Addr: ":8080", ReadHeaderTimeout: 5 * time.Second}
	log.Fatal(srv.ListenAndServe())
}

func writeEvent(w http.ResponseWriter, name string, v any) {
	b, _ := json.Marshal(v)
	fmt.Fprintf(w, "event: %s\ndata: %s\n\n", name, b)
}
