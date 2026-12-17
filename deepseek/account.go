package deepseek

import (
	"context"
	"net/http"
)

// ModelInfo describes one model returned by [Provider.Models].
type ModelInfo struct {
	ID      string `json:"id"`
	Name    string `json:"name"`
	OwnedBy string `json:"owned_by"`
	// ContextWindow is the total of input and output tokens.
	ContextWindow int64 `json:"context_window"`
	// MaxOutputTokens is the upper limit of ChatReq.MaxTokens.
	MaxOutputTokens  int64    `json:"max_output_tokens"`
	InputModalities  []string `json:"input_modalities"`
	OutputModalities []string `json:"output_modalities"`
	Effort           struct {
		// SupportedLevels are the reasoning_effort values the model accepts.
		SupportedLevels []string `json:"supported_levels"`
		DefaultLevel    string   `json:"default_level"`
	} `json:"effort"`
}

// Models lists the models the API serves, with their limits.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/list-models/
func (p *Provider) Models(ctx context.Context) ([]ModelInfo, error) {
	var out struct {
		Data []ModelInfo `json:"data"`
	}
	if err := p.doJSON(ctx, http.MethodGet, p.cfg.BaseURL, "/models", "", nil, nil, &out); err != nil {
		return nil, err
	}
	return out.Data, nil
}

// BalanceInfo is the balance in one currency. DeepSeek returns the amounts
// as decimal strings; they are kept as strings to avoid float rounding.
type BalanceInfo struct {
	// Currency is "CNY" or "USD".
	Currency        string `json:"currency"`
	TotalBalance    string `json:"total_balance"`
	GrantedBalance  string `json:"granted_balance"`
	ToppedUpBalance string `json:"topped_up_balance"`
}

// Balance is the account balance.
type Balance struct {
	// IsAvailable reports whether the balance is enough to call the API.
	IsAvailable  bool          `json:"is_available"`
	BalanceInfos []BalanceInfo `json:"balance_infos"`
}

// Balance returns the account balance.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/get-user-balance/
func (p *Provider) Balance(ctx context.Context) (*Balance, error) {
	var out Balance
	if err := p.doJSON(ctx, http.MethodGet, p.cfg.BaseURL, "/user/balance", "", nil, nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}
