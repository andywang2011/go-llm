package openaicompat_test

import (
	"context"
	"encoding/base64"
	"io"
	"net/http"
	"strings"
	"testing"

	llm "github.com/andywang2011/go-llm"
)

func TestGenerateImage(t *testing.T) {
	png := []byte("\x89PNG fake")
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/images/generations": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"created": 1, "output_format": "png",
				"data":  []any{map[string]any{"b64_json": base64.StdEncoding.EncodeToString(png)}},
				"usage": map[string]any{"input_tokens": 5, "output_tokens": 100, "total_tokens": 105, "input_tokens_details": map[string]any{}}})
		},
		"POST /v1/images/edits": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"created": 1, "data": []any{map[string]any{"url": "https://img/x.png"}}})
		},
	})
	c := newClient(t, newProvider(t, s, nil))
	ctx := context.Background()
	resp, err := c.GenerateImage(ctx, llm.ImageReq{Model: "gpt-image-2", Prompt: "a cat", Size: "1024x1024", Quality: "low", N: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Images) != 1 || string(resp.Images[0].Data) != string(png) || resp.Images[0].MIMEType != "image/png" || resp.Usage.TotalTokens != 105 {
		t.Fatalf("resp %+v", resp)
	}
	body := s.last(t).json(t)
	if body["size"] != "1024x1024" || body["quality"] != "low" || body["prompt"] != "a cat" {
		t.Fatalf("body %v", body)
	}

	resp, err = c.GenerateImage(ctx, llm.ImageReq{Model: "gpt-image-2", Prompt: "add a hat",
		Inputs: []llm.ImageInput{{Data: png, MIMEType: "image/png"}}, Mask: &llm.ImageInput{Data: png}})
	if err != nil || resp.Images[0].URL != "https://img/x.png" {
		t.Fatalf("edit %v %+v", err, resp)
	}
	r := s.last(t)
	if !strings.HasPrefix(r.Header.Get("Content-Type"), "multipart/form-data") || !strings.Contains(string(r.Body), `name="mask"`) {
		t.Fatalf("edit request %s", r.Header.Get("Content-Type"))
	}
	if _, err := c.GenerateImage(ctx, llm.ImageReq{Model: "m", Prompt: "x", Inputs: []llm.ImageInput{{URL: "https://x"}}}); err == nil {
		t.Fatal("URL input must be rejected")
	}
}

func TestFiles(t *testing.T) {
	obj := map[string]any{"id": "file-1", "object": "file", "bytes": 4, "created_at": 1700000000,
		"filename": "a.pdf", "purpose": "user_data", "status": "processed"}
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/files":               func(w http.ResponseWriter, _ *http.Request) { writeJSON(w, 200, obj) },
		"GET /v1/files/file-1":         func(w http.ResponseWriter, _ *http.Request) { writeJSON(w, 200, obj) },
		"GET /v1/files/file-1/content": func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte("%PDF")) },
		"DELETE /v1/files/file-1": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"id": "file-1", "object": "file", "deleted": true})
		},
	})
	c := newClient(t, newProvider(t, s, nil))
	ctx := context.Background()
	f, err := c.UploadFile(ctx, llm.FileUploadReq{Model: "m", Reader: strings.NewReader("%PDF"), Filename: "a.pdf", MIMEType: "application/pdf"})
	if err != nil || f.ID != "file-1" || f.CreatedAt.Unix() != 1700000000 || f.MIMEType != "application/pdf" {
		t.Fatalf("upload %v %+v", err, f)
	}
	ref := llm.FileRef{Model: "m", ID: f.ID}
	rc, err := c.FileContent(ctx, ref)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(rc)
	_ = rc.Close()
	if string(b) != "%PDF" {
		t.Fatalf("content %q", b)
	}
	if _, err := c.GetFile(ctx, ref); err != nil {
		t.Fatal(err)
	}
	if err := c.DeleteFile(ctx, ref); err != nil {
		t.Fatal(err)
	}
	// The file part references the id.
	part := llm.FileRefPart(f)
	if part.FileID != "file-1" {
		t.Fatalf("part %+v", part)
	}
}

func TestImageOptionsAndURLInputs(t *testing.T) {
	png := []byte("\x89PNG-source")
	s := newServer(t, map[string]http.HandlerFunc{
		"POST /v1/images/generations": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"created": 1, "output_format": "webp",
				"data": []any{map[string]any{"b64_json": base64.StdEncoding.EncodeToString([]byte("img"))}}})
		},
		"POST /v1/images/edits": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"created": 1,
				"data": []any{map[string]any{"b64_json": base64.StdEncoding.EncodeToString([]byte("edited"))}}})
		},
		"GET /assets/source.png": func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Authorization") != "" {
				t.Error("credentials sent to the image host")
			}
			w.Header().Set("Content-Type", "image/png")
			_, _ = w.Write(png)
		},
	})
	c := newClient(t, newProvider(t, s, nil))
	ctx := context.Background()
	resp, err := c.GenerateImage(ctx, llm.ImageReq{Model: "gpt-image-1", Prompt: "logo", Background: "transparent",
		Format: "webp", Compression: 80, Moderation: "low"})
	if err != nil || resp.Images[0].MIMEType != "image/webp" {
		t.Fatalf("%v %+v", err, resp)
	}
	b := s.last(t).json(t)
	if b["background"] != "transparent" || b["output_compression"] != float64(80) || b["moderation"] != "low" {
		t.Fatalf("body %v", b)
	}

	resp, err = c.EditImage(ctx, llm.ImageReq{Model: "gpt-image-1", Prompt: "add a hat", InputFidelity: "high",
		Inputs: []llm.ImageInput{{URL: s.URL + "/assets/source.png"}}})
	if err != nil || string(resp.Images[0].Data) != "edited" {
		t.Fatalf("%v %+v", err, resp)
	}
	edit := s.last(t)
	fields, files := form(t, edit)
	if fields["input_fidelity"] != "high" || files["image[]"] == "" && files["image"] == "" {
		t.Fatalf("fields %v files %v", fields, files)
	}
	if !strings.Contains(string(edit.Body), "\x89PNG-source") {
		t.Fatal("downloaded image not uploaded")
	}
}
