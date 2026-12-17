package claude_test

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	llm "github.com/andywang2011/go-llm"
)

func TestCountTokens(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) { writeJSON(w, 200, map[string]any{"input_tokens": 321}) })
	c := newClient(t, f)
	resp, err := c.CountTokens(context.Background(), llm.CountTokensReq{Model: "claude-sonnet-4-5",
		Messages: []llm.Message{llm.System("Be brief."), llm.User("Why is the sky blue?")},
		Tools:    []llm.Tool{{Name: "lookup", Parameters: map[string]any{"type": "object"}}}})
	if err != nil || resp.InputTokens != 321 || resp.Provider != "claude" {
		t.Fatalf("%v %+v", err, resp)
	}
	r := f.req(0)
	if r.Path != "/v1/messages/count_tokens" || r.Body["system"] == nil || r.Body["tools"] == nil || r.Body["max_tokens"] != nil {
		t.Fatalf("request %s %v", r.Path, r.Body)
	}
}

func TestFiles(t *testing.T) {
	meta := `{"id":"file_01","type":"file","filename":"a.pdf","mime_type":"application/pdf","size_bytes":4,"created_at":"2026-12-01T10:00:00Z","downloadable":true}`
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost:
			if !strings.HasPrefix(r.Header.Get("Content-Type"), "multipart/form-data") {
				t.Errorf("upload content type %q", r.Header.Get("Content-Type"))
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, meta)
		case r.Method == http.MethodDelete:
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"file_01","type":"file_deleted"}`)
		case strings.HasSuffix(r.URL.Path, "/content"):
			_, _ = io.WriteString(w, "%PDF")
		default:
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, meta)
		}
	})
	c := newClient(t, f)
	ctx := context.Background()
	file, err := c.UploadFile(ctx, llm.FileUploadReq{Model: "claude-sonnet-4-5", Reader: strings.NewReader("%PDF"), Filename: "a.pdf", MIMEType: "application/pdf"})
	if err != nil || file.ID != "file_01" || file.Bytes != 4 || file.MIMEType != "application/pdf" || file.Provider != "claude" {
		t.Fatalf("%v %+v", err, file)
	}
	got, err := c.GetFile(ctx, llm.FileRef{Model: "claude-sonnet-4-5", ID: "file_01"})
	if err != nil || got.Filename != "a.pdf" {
		t.Fatalf("%v %+v", err, got)
	}
	rc, err := c.FileContent(ctx, llm.FileRef{Model: "claude-sonnet-4-5", ID: "file_01"})
	if err != nil {
		t.Fatal(err)
	}
	data, _ := io.ReadAll(rc)
	rc.Close()
	if string(data) != "%PDF" {
		t.Fatalf("content %q", data)
	}
	if err := c.DeleteFile(ctx, llm.FileRef{Model: "claude-sonnet-4-5", ID: "file_01"}); err != nil {
		t.Fatal(err)
	}
}

func TestCapabilities(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) { http.NotFound(w, nil) })
	c := newClient(t, f)
	for _, cp := range []llm.Capability{llm.CapChat, llm.CapBatch, llm.CapFile, llm.CapCountTokens} {
		if !c.Supports("claude-sonnet-4-5", cp) {
			t.Fatalf("%s must be supported", cp)
		}
	}
	for _, cp := range []llm.Capability{llm.CapEmbed, llm.CapImage, llm.CapSpeech, llm.CapTranscribe, llm.CapRerank} {
		if c.Supports("claude-sonnet-4-5", cp) {
			t.Fatalf("%s must be unsupported", cp)
		}
	}
	if _, err := c.Embed(context.Background(), llm.EmbedReq{Model: "claude-sonnet-4-5", Inputs: []string{"x"}}); !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("embed: %v", err)
	}
	if len(f.reqs) != 0 {
		t.Fatal("unsupported call reached the network")
	}
}
