package gemini_test

import (
	"context"
	"encoding/base64"
	"errors"
	"net/http"
	"strings"
	"testing"

	llm "github.com/andywang2011/go-llm"
)

func TestGeminiImageTextAndReferenceInputs(t *testing.T) {
	png := base64.StdEncoding.EncodeToString([]byte("PNGDATA"))
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :generateContent": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"candidates": []any{map[string]any{"finishReason": "STOP", "content": map[string]any{
				"role": "model", "parts": []any{map[string]any{"text": "Here you go."}, map[string]any{"inlineData": map[string]any{"mimeType": "image/png", "data": png}}}}}}})
		},
	})
	c, _ := newClient(t, f, nil)
	ctx := context.Background()
	resp, err := c.GenerateImage(ctx, llm.ImageReq{Model: "gemini-2.5-flash-image", Prompt: "a red bicycle", AspectRatio: "16:9"})
	if err != nil || len(resp.Images) != 1 || string(resp.Images[0].Data) != "PNGDATA" || resp.Text != "Here you go." {
		t.Fatalf("%v %+v", err, resp)
	}
	r := f.last(t)
	gen := r.Body["generationConfig"].(map[string]any)
	if gen["responseModalities"] == nil || gen["imageConfig"].(map[string]any)["aspectRatio"] != "16:9" {
		t.Fatalf("text to image body %v", r.Body)
	}
	// image plus text: the edit entry point sends the input as an inline part before the prompt
	_, err = c.EditImage(ctx, llm.ImageReq{Model: "gemini-2.5-flash-image", Prompt: "make it blue",
		Inputs: []llm.ImageInput{{Data: []byte("SRC"), MIMEType: "image/png"}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := f.last(t).Body["contents"].([]any)[0].(map[string]any)["parts"].([]any)
	if len(parts) != 2 || parts[0].(map[string]any)["inlineData"] == nil || parts[1].(map[string]any)["text"] != "make it blue" {
		t.Fatalf("edit parts %v", parts)
	}
}

func TestImagen(t *testing.T) {
	png := base64.StdEncoding.EncodeToString([]byte("IMAGEN"))
	f := newFake(t, map[string]func(http.ResponseWriter, *http.Request){
		"POST :predict": func(w http.ResponseWriter, _ *http.Request) {
			writeJSON(w, 200, map[string]any{"predictions": []any{
				map[string]any{"bytesBase64Encoded": png, "mimeType": "image/png"},
				map[string]any{"raiFilteredReason": "blocked"}}})
		},
	})
	c, _ := newClient(t, f, nil)
	ctx := context.Background()
	resp, err := c.GenerateImage(ctx, llm.ImageReq{Model: "imagen-4.0-generate-001", Prompt: "a lighthouse", N: 2,
		AspectRatio: "3:4", Size: "2K", Format: llm.ImageJPEG, NegativePrompt: "text"})
	if err != nil || len(resp.Images) != 1 || string(resp.Images[0].Data) != "IMAGEN" {
		t.Fatalf("%v %+v", err, resp)
	}
	r := f.last(t)
	inst := r.Body["instances"].([]any)[0].(map[string]any)
	params := r.Body["parameters"].(map[string]any)
	if !strings.HasSuffix(r.Path, "/models/imagen-4.0-generate-001:predict") || r.Header.Get("X-Goog-Api-Key") == "" || !strings.Contains(inst["prompt"].(string), "a lighthouse") ||
		!strings.Contains(inst["prompt"].(string), "Avoid: text") || params["sampleCount"] != float64(2) ||
		params["aspectRatio"] != "3:4" || params["imageSize"] != "2K" {
		t.Fatalf("request %s %v", r.Path, r.Body)
	}
	if _, err := c.EditImage(ctx, llm.ImageReq{Model: "imagen-4.0-generate-001", Prompt: "x", Inputs: []llm.ImageInput{{URL: "u"}}}); !errors.Is(err, llm.ErrUnsupported) {
		t.Fatalf("imagen input: %v", err)
	}
	if _, err := c.GenerateImage(ctx, llm.ImageReq{Model: "imagen-4.0-generate-001", Prompt: "x", N: 5}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("n: %v", err)
	}
}
