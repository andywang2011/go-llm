package qwen

import (
	"context"
	"iter"
	"net/http"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/openaicompat"
)

// Provider is the DashScope provider. Chat, embeddings, batches and files
// come from the embedded OpenAI-compatible provider; images use the native
// API. It implements llm.ChatProvider, llm.EmbedProvider, llm.ImageProvider,
// llm.ImageTaskProvider, llm.BatchProvider and llm.FileProvider.
type Provider struct {
	*openaicompat.Provider
	cfg Config
	hc  *http.Client
}

var (
	_ llm.ChatProvider      = (*Provider)(nil)
	_ llm.EmbedProvider     = (*Provider)(nil)
	_ llm.ImageProvider     = (*Provider)(nil)
	_ llm.ImageTaskProvider = (*Provider)(nil)
	_ llm.BatchProvider     = (*Provider)(nil)
	_ llm.FileProvider      = (*Provider)(nil)
)

// Dialect is the OpenAI-compatible dialect of DashScope.
func Dialect() openaicompat.Dialect {
	d := openaicompat.Compatible()
	d.Reasoning = func(r llm.Reasoning) map[string]any {
		if r.Effort == llm.EffortNone {
			return map[string]any{"enable_thinking": false}
		}
		m := map[string]any{"enable_thinking": true}
		switch {
		case r.BudgetTokens > 0:
			m["thinking_budget"] = r.BudgetTokens
		case r.Effort != "":
			// Qwen 3.8 and 4 take an effort level; the two cannot be combined.
			m["reasoning_effort"] = string(r.Effort)
		}
		return m
	}
	return d
}

// New builds a provider from cfg.
func New(cfg Config) (*Provider, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	hc := cfg.HTTPClient
	if hc == nil {
		hc = &http.Client{}
	}
	d := Dialect()
	d.JSONObjectOnly = cfg.JSONObjectOnly
	op, err := openaicompat.New(openaicompat.Config{
		Name:           cfg.Name,
		BaseURL:        cfg.BaseURL,
		APIKey:         cfg.APIKey,
		Headers:        cfg.Headers,
		HeaderFunc:     cfg.HeaderFunc,
		Timeout:        cfg.Timeout,
		HTTPClient:     hc,
		Dialect:        d,
		MaxEmbedInputs: cfg.MaxEmbedInputs,
	})
	if err != nil {
		return nil, err
	}
	return &Provider{Provider: op, cfg: cfg, hc: hc}, nil
}

// String redacts credentials.
func (p *Provider) String() string { return p.cfg.String() }

// Chat implements llm.ChatProvider; file references become fileid:// system messages.
//
// API reference: https://platform.qianwenai.com/docs/openapi-openai-chat.json
func (p *Provider) Chat(ctx context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	r, err := fileIDsToSystem(req)
	if err != nil {
		return nil, err
	}
	return p.Provider.Chat(ctx, r)
}

// ChatStream implements llm.ChatProvider; file references become fileid:// system messages.
//
// API reference: https://platform.qianwenai.com/docs/openapi-openai-chat.json
func (p *Provider) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	r, err := fileIDsToSystem(req)
	if err != nil {
		return func(yield func(*llm.StreamEvent, error) bool) { yield(nil, err) }
	}
	return p.Provider.ChatStream(ctx, r)
}

// CreateBatch implements llm.BatchProvider; file references in items become
// fileid:// system messages as in Chat.
func (p *Provider) CreateBatch(ctx context.Context, req llm.BatchCreateReq) (*llm.Batch, error) {
	items := make([]llm.BatchItem, len(req.Items))
	for i, it := range req.Items {
		chat, err := fileIDsToSystem(it.Chat)
		if err != nil {
			return nil, llm.InvalidRequest("Items[%d]: %v", i, err)
		}
		items[i] = llm.BatchItem{CustomID: it.CustomID, Chat: chat}
	}
	req.Items = items
	return p.Provider.CreateBatch(ctx, req)
}

// fileIDsToSystem moves user file parts that reference uploaded files into
// "fileid://" system messages, placed after the existing system messages.
// The input is not modified.
func fileIDsToSystem(req llm.ChatReq) (llm.ChatReq, error) {
	var ids []string
	msgs := make([]llm.Message, 0, len(req.Messages)+1)
	for _, m := range req.Messages {
		if m.Role != llm.RoleUser {
			msgs = append(msgs, m)
			continue
		}
		kept := make([]llm.Part, 0, len(m.Parts))
		for _, part := range m.Parts {
			if part.Type == llm.PartFile && part.FileID != "" {
				ids = append(ids, part.FileID)
				continue
			}
			if part.Type == llm.PartFile {
				return req, llm.InvalidRequest("qwen reads documents by file id: upload with llm.PurposeFileExtract and use llm.FileRefPart")
			}
			kept = append(kept, part)
		}
		if len(kept) == 0 {
			continue
		}
		m.Parts = kept
		msgs = append(msgs, m)
	}
	if len(ids) == 0 {
		return req, nil
	}
	insert := 0
	for insert < len(msgs) && msgs[insert].Role == llm.RoleSystem {
		insert++
	}
	files := make([]llm.Message, 0, len(ids))
	for _, id := range ids {
		files = append(files, llm.System("fileid://"+id))
	}
	out := append(append(append([]llm.Message{}, msgs[:insert]...), files...), msgs[insert:]...)
	req.Messages = out
	return req, nil
}
