// Meeting recording to structured minutes: transcribe the audio, then turn
// the transcript into fixed-format JSON (decisions, action items with owner
// and due date) and speak a short summary back.
//
//	OPENAI_API_KEY=... go run ./28-audio-meeting-minutes meeting.mp3
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openai"
)

type Minutes struct {
	Title       string   `json:"title"`
	Summary     string   `json:"summary" desc:"three sentences at most"`
	Decisions   []string `json:"decisions"`
	ActionItems []struct {
		Task  string  `json:"task"`
		Owner *string `json:"owner" desc:"person responsible; null when nobody was named"`
		Due   *string `json:"due" desc:"YYYY-MM-DD; null when no date was given"`
	} `json:"action_items"`
	OpenQuestions []string `json:"open_questions"`
	Sentiment     string   `json:"sentiment" enum:"positive,neutral,tense"`
}

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: 28-audio-meeting-minutes <recording>")
	}
	audio, err := os.ReadFile(os.Args[1])
	must(err)
	p, err := openai.New(openai.Config{APIKey: os.Getenv("OPENAI_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	must(err)
	ctx := context.Background()

	// 1. Speech to text (files over 25 MB must be split first).
	tr, err := c.Transcribe(ctx, llm.TranscribeReq{
		Model:    "gpt-4o-transcribe",
		Audio:    audio,
		Filename: filepath.Base(os.Args[1]),
		Prompt:   "Weekly product meeting. Names: Maria, Kenji, Ahmed.",
	})
	must(err)
	fmt.Printf("transcript: %d characters\n", len(tr.Text))

	// 2. Transcript to fixed-format JSON.
	m, _, err := llm.ChatJSON[Minutes](ctx, c, llm.ChatReq{
		Model: "gpt-4o-mini",
		Messages: []llm.Message{
			llm.System("Write meeting minutes from the transcript. Do not invent owners or dates."),
			llm.User(tr.Text),
		},
	})
	must(err)
	fmt.Printf("%s\n%s\n", m.Title, m.Summary)
	for _, d := range m.Decisions {
		fmt.Println("decision:", d)
	}
	for _, a := range m.ActionItems {
		fmt.Printf("todo: %s (owner %v, due %v)\n", a.Task, deref(a.Owner), deref(a.Due))
	}

	// 3. Spoken summary for people who missed the meeting.
	sp, err := c.Speech(ctx, llm.SpeechReq{Model: "gpt-4o-mini-tts", Text: m.Summary, Voice: "sage", Format: llm.AudioMP3})
	must(err)
	must(os.WriteFile("summary.mp3", sp.Audio, 0o600))
	fmt.Println("wrote summary.mp3")
}

func deref(s *string) string {
	if s == nil {
		return "-"
	}
	return *s
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
