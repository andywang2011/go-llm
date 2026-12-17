package openai

import "github.com/andywang2011/go-llm/openaicompat"

// Provider is the OpenAI provider. It is the shared OpenAI-protocol engine
// configured with OpenAI's dialect, so it implements every capability
// interface the engine does; see [openaicompat.Provider].
type Provider = openaicompat.Provider

// New builds an OpenAI provider from cfg.
func New(cfg Config) (*Provider, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return openaicompat.New(cfg.compat())
}
