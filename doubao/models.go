package doubao

import (
	"context"
	"encoding/json"
	"net/http"
	"slices"
)

// ModelInfo describes one model the Ark account can see.
type ModelInfo struct {
	// ID is the name to put in a request, with its version suffix.
	ID      string
	Name    string
	Version string
	// Domain is the kind of model: "LLM", "VLM", "Embedding",
	// "ImageGeneration", "VideoGeneration", "Audio", ...
	Domain string
	// Status is "Published" or "Retiring".
	Status string
	// APIs lists the endpoints that accept the model, such as
	// "chat/completions", "responses", "embeddings/multimodal",
	// "images/generations" or "contents/generations".
	APIs []string
	// ContextWindow and MaxOutputTokens are token limits; zero when unknown.
	ContextWindow   int64
	MaxOutputTokens int64
	// EffortLevels are the llm.Reasoning efforts the model accepts, and
	// DefaultEffort the one it uses when none is set.
	EffortLevels  []string
	DefaultEffort string
	// InputModalities and OutputModalities are "text", "image", "video", ...
	InputModalities  []string
	OutputModalities []string
	// Raw is the full entry (features, token limits, task types).
	Raw json.RawMessage
}

// Models lists the models Ark offers. The list covers every model of the
// platform, not only the ones the account has activated: an inactive model
// fails with a "ModelNotOpen" error until it is opened in the Ark console.
func (p *Provider) Models(ctx context.Context) ([]ModelInfo, error) {
	var out struct {
		Data []json.RawMessage `json:"data"`
	}
	if err := p.doJSON(ctx, http.MethodGet, p.cfg.BaseURL, "/models", "", nil, nil, &out); err != nil {
		return nil, err
	}
	models := make([]ModelInfo, 0, len(out.Data))
	for _, raw := range out.Data {
		var w struct {
			ID           string          `json:"id"`
			Name         string          `json:"name"`
			Version      string          `json:"version"`
			Domain       string          `json:"domain"`
			Status       string          `json:"status"`
			APISupported map[string]bool `json:"api_supported"`
			Context      int64           `json:"context_window"`
			MaxOutput    int64           `json:"max_output_tokens"`
			Effort       struct {
				Default string   `json:"default_level"`
				Levels  []string `json:"supported_levels"`
			} `json:"effort"`
			Modalities struct {
				In  []string `json:"input_modalities"`
				Out []string `json:"output_modalities"`
			} `json:"modalities"`
		}
		if err := json.Unmarshal(raw, &w); err != nil {
			return nil, err
		}
		m := ModelInfo{ID: w.ID, Name: w.Name, Version: w.Version, Domain: w.Domain, Status: w.Status,
			ContextWindow: w.Context, MaxOutputTokens: w.MaxOutput, EffortLevels: w.Effort.Levels, DefaultEffort: w.Effort.Default,
			InputModalities: w.Modalities.In, OutputModalities: w.Modalities.Out, Raw: raw}
		for api, ok := range w.APISupported {
			if ok {
				m.APIs = append(m.APIs, api)
			}
		}
		slices.Sort(m.APIs)
		models = append(models, m)
	}
	return models, nil
}
