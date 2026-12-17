package gemini

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"iter"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"google.golang.org/genai"
)

// Chat implements llm.ChatProvider.
//
// API reference: https://ai.google.dev/api/generate-content
func (p *Provider) Chat(ctx context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	contents, cfg, err := p.chatRequest(req)
	if err != nil {
		return nil, err
	}
	cfg.HTTPOptions = p.httpOptions(req.Model, req.Header, true, req.Extra)
	r, err := p.client.Models.GenerateContent(ctx, req.Model, contents, cfg)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	return p.chatResp(req.Model, r), nil
}

// ChatStream implements llm.ChatProvider.
//
// API reference: https://ai.google.dev/api/generate-content
func (p *Provider) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	return func(yield func(*llm.StreamEvent, error) bool) {
		contents, cfg, err := p.chatRequest(req)
		if err != nil {
			yield(nil, err)
			return
		}
		cfg.HTTPOptions = p.httpOptions(req.Model, req.Header, false, req.Extra)
		toolIndex := 0
		for chunk, err := range p.client.Models.GenerateContentStream(ctx, req.Model, contents, cfg) {
			if err != nil {
				yield(nil, p.wrapErr(req.Model, err))
				return
			}
			for _, ev := range p.chunkEvents(req.Model, chunk, &toolIndex) {
				if !yield(ev, nil) {
					return
				}
			}
		}
	}
}

// chatRequest translates a request into contents and a config without HTTP options.
func (p *Provider) chatRequest(req llm.ChatReq) ([]*genai.Content, *genai.GenerateContentConfig, error) {
	cfg := &genai.GenerateContentConfig{}
	contents, system, err := p.toContents(req.Messages)
	if err != nil {
		return nil, nil, err
	}
	if system != "" {
		cfg.SystemInstruction = &genai.Content{Parts: []*genai.Part{{Text: system}}}
	}
	if req.MaxTokens > 0 {
		cfg.MaxOutputTokens = int32(min(req.MaxTokens, 1<<30)) //nolint:gosec // bounded
	}
	if req.Temperature != nil {
		cfg.Temperature = genai.Ptr(float32(*req.Temperature))
	}
	if req.TopP != nil {
		cfg.TopP = genai.Ptr(float32(*req.TopP))
	}
	if req.Seed != nil {
		cfg.Seed = genai.Ptr(int32(*req.Seed)) //nolint:gosec // vendor field is int32
	}
	cfg.StopSequences = req.Stop
	if rf := req.ResponseFormat; rf != nil {
		switch rf.Type {
		case llm.FormatJSONObject:
			cfg.ResponseMIMEType = "application/json"
		case llm.FormatJSONSchema:
			schema, err := llm.SchemaMap(rf.Schema)
			if err != nil {
				return nil, nil, llm.InvalidRequest("response schema: %v", err)
			}
			cfg.ResponseMIMEType = "application/json"
			cfg.ResponseJsonSchema = schema
		case "text", "":
		default:
			return nil, nil, llm.InvalidRequest("unknown response format %q", rf.Type)
		}
	}
	tools, err := toTools(req.Tools)
	if err != nil {
		return nil, nil, err
	}
	cfg.Tools = tools
	if tc := req.ToolChoice; tc.Mode != "" {
		fc := &genai.FunctionCallingConfig{}
		switch tc.Mode {
		case llm.ToolModeAuto:
			fc.Mode = genai.FunctionCallingConfigModeAuto
		case llm.ToolModeNone:
			fc.Mode = genai.FunctionCallingConfigModeNone
		case llm.ToolModeRequired:
			fc.Mode = genai.FunctionCallingConfigModeAny
		case "tool":
			fc.Mode = genai.FunctionCallingConfigModeAny
			fc.AllowedFunctionNames = []string{tc.Name}
		default:
			return nil, nil, llm.InvalidRequest("unknown tool choice %q", tc.Mode)
		}
		cfg.ToolConfig = &genai.ToolConfig{FunctionCallingConfig: fc}
	}
	if r := req.Reasoning; r != nil {
		tc := &genai.ThinkingConfig{IncludeThoughts: !r.Exclude}
		switch {
		case r.Effort == llm.EffortNone:
			tc.ThinkingBudget = genai.Ptr[int32](0)
			tc.IncludeThoughts = false
		case r.BudgetTokens > 0:
			tc.ThinkingBudget = genai.Ptr(int32(min(r.BudgetTokens, 1<<30))) //nolint:gosec // bounded
		case r.Effort != "":
			tc.ThinkingLevel = genai.ThinkingLevel(strings.ToUpper(string(r.Effort)))
		}
		cfg.ThinkingConfig = tc
	}
	return contents, cfg, nil
}

// toContents translates messages; system messages are joined into one instruction.
func (p *Provider) toContents(msgs []llm.Message) ([]*genai.Content, string, error) {
	var system []string
	out := make([]*genai.Content, 0, len(msgs))
	callNames := map[string]string{}
	for i, m := range msgs {
		switch m.Role {
		case llm.RoleSystem:
			system = append(system, m.Text())
		case llm.RoleUser:
			c := &genai.Content{Role: genai.RoleUser}
			for _, part := range m.Parts {
				gp, err := p.toPart(part)
				if err != nil {
					return nil, "", llm.InvalidRequest("Messages[%d]: %v", i, err)
				}
				if gp != nil {
					c.Parts = append(c.Parts, gp)
				}
			}
			out = append(out, c)
		case llm.RoleAssistant:
			c := &genai.Content{Role: genai.RoleModel}
			for _, part := range m.Parts {
				switch part.Type {
				case llm.PartReasoning:
					if part.Signature != "" || part.Text != "" {
						c.Parts = append(c.Parts, &genai.Part{Text: part.Text, Thought: true, ThoughtSignature: decodeSig(part.Signature)})
					}
				case llm.PartText:
					c.Parts = append(c.Parts, &genai.Part{Text: part.Text, ThoughtSignature: decodeSig(part.Signature)})
				}
			}
			for _, tc := range m.ToolCalls {
				args := map[string]any{}
				if strings.TrimSpace(tc.Arguments) != "" {
					if err := json.Unmarshal([]byte(tc.Arguments), &args); err != nil {
						return nil, "", llm.InvalidRequest("Messages[%d]: tool call %q arguments: %v", i, tc.Name, err)
					}
				}
				callNames[tc.ID] = tc.Name
				c.Parts = append(c.Parts, &genai.Part{
					FunctionCall:     &genai.FunctionCall{ID: tc.ID, Name: tc.Name, Args: args},
					ThoughtSignature: decodeSig(tc.Signature),
				})
			}
			out = append(out, c)
		case llm.RoleTool:
			name := m.Name
			if name == "" {
				name = callNames[m.ToolCallID]
			}
			if name == "" {
				return nil, "", llm.InvalidRequest("Messages[%d]: Gemini needs the tool name (use llm.ToolResult)", i)
			}
			resp := map[string]any{}
			if err := json.Unmarshal([]byte(m.Text()), &resp); err != nil {
				resp = map[string]any{"result": m.Text()}
			}
			fr := &genai.FunctionResponse{ID: m.ToolCallID, Name: name, Response: resp}
			// Consecutive tool results belong in one user turn.
			if n := len(out); n > 0 && out[n-1].Role == genai.RoleUser && isFunctionResponses(out[n-1]) {
				out[n-1].Parts = append(out[n-1].Parts, &genai.Part{FunctionResponse: fr})
			} else {
				out = append(out, &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: fr}}})
			}
		default:
			return nil, "", llm.InvalidRequest("Messages[%d]: unknown role %q", i, m.Role)
		}
	}
	return out, strings.Join(system, "\n\n"), nil
}

func isFunctionResponses(c *genai.Content) bool {
	for _, p := range c.Parts {
		if p.FunctionResponse == nil {
			return false
		}
	}
	return len(c.Parts) > 0
}

// toPart translates a user part; nil means skip.
func (p *Provider) toPart(part llm.Part) (*genai.Part, error) {
	switch part.Type {
	case llm.PartText:
		return &genai.Part{Text: part.Text}, nil
	case llm.PartReasoning:
		return nil, nil
	case llm.PartImage, llm.PartFile, llm.PartAudio:
	default:
		return nil, fmt.Errorf("unknown part type %q", part.Type)
	}
	mime := part.MIMEType
	if mime == "" {
		mime = map[llm.PartType]string{llm.PartImage: "image/png", llm.PartFile: "application/pdf", llm.PartAudio: "audio/wav"}[part.Type]
	}
	switch {
	case len(part.Data) > 0:
		return &genai.Part{InlineData: &genai.Blob{Data: part.Data, MIMEType: mime}}, nil
	case strings.HasPrefix(part.URL, "data:"):
		data, dmime, err := decodeDataURL(part.URL)
		if err != nil {
			return nil, err
		}
		return &genai.Part{InlineData: &genai.Blob{Data: data, MIMEType: dmime}}, nil
	case part.URL != "":
		return &genai.Part{FileData: &genai.FileData{FileURI: part.URL, MIMEType: mime}}, nil
	case part.FileID != "":
		return &genai.Part{FileData: &genai.FileData{FileURI: p.fileURI(part.FileID), MIMEType: mime}}, nil
	}
	return nil, fmt.Errorf("%s part needs Data, URL or FileID", part.Type)
}

// fileURI turns a file name ("files/abc") into the URI the API expects.
func (p *Provider) fileURI(id string) string {
	if strings.HasPrefix(id, "http://") || strings.HasPrefix(id, "https://") {
		return id
	}
	return p.cfg.BaseURL + p.cfg.APIVersion + "/" + id
}

func decodeDataURL(u string) ([]byte, string, error) {
	meta, data, ok := strings.Cut(strings.TrimPrefix(u, "data:"), ",")
	if !ok || !strings.HasSuffix(meta, ";base64") {
		return nil, "", fmt.Errorf("unsupported data URL")
	}
	b, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return nil, "", fmt.Errorf("data URL: %w", err)
	}
	return b, strings.TrimSuffix(meta, ";base64"), nil
}

func decodeSig(s string) []byte {
	if s == "" {
		return nil
	}
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		return nil
	}
	return b
}

func encodeSig(b []byte) string {
	if len(b) == 0 {
		return ""
	}
	return base64.StdEncoding.EncodeToString(b)
}

// chatResp translates a response.
func (p *Provider) chatResp(model string, r *genai.GenerateContentResponse) *llm.ChatResp {
	resp := &llm.ChatResp{
		ID:       r.ResponseID,
		Model:    model,
		Provider: p.cfg.Name,
		Message:  llm.Message{Role: llm.RoleAssistant},
		Usage:    usage(r.UsageMetadata),
	}
	if r.ModelVersion != "" {
		resp.Model = r.ModelVersion
	}
	if raw, err := json.Marshal(r); err == nil {
		resp.Raw = raw
	}
	if len(r.Candidates) == 0 {
		if pf := r.PromptFeedback; pf != nil && pf.BlockReason != "" {
			resp.FinishReason, resp.RawFinishReason = llm.FinishContentFilter, string(pf.BlockReason)
		}
		return resp
	}
	cand := r.Candidates[0]
	if cand.Content != nil {
		for i, part := range cand.Content.Parts {
			switch {
			case part.FunctionCall != nil:
				resp.Message.ToolCalls = append(resp.Message.ToolCalls, toolCall(part, i))
			case part.Thought:
				resp.Message.Parts = append(resp.Message.Parts, llm.Part{Type: llm.PartReasoning, Text: part.Text, Signature: encodeSig(part.ThoughtSignature)})
			case part.InlineData != nil:
				resp.Message.Parts = append(resp.Message.Parts, llm.Part{Type: partType(part.InlineData.MIMEType),
					Data: part.InlineData.Data, MIMEType: part.InlineData.MIMEType})
			case part.Text != "" || len(part.ThoughtSignature) > 0:
				resp.Message.Parts = append(resp.Message.Parts, llm.Part{Type: llm.PartText, Text: part.Text, Signature: encodeSig(part.ThoughtSignature)})
			}
		}
	}
	resp.RawFinishReason = string(cand.FinishReason)
	resp.FinishReason = finishReason(cand.FinishReason)
	if len(resp.Message.ToolCalls) > 0 {
		resp.FinishReason = llm.FinishToolCalls
	}
	return resp
}

func toolCall(part *genai.Part, i int) llm.ToolCall {
	fc := part.FunctionCall
	args, _ := json.Marshal(fc.Args)
	if fc.Args == nil {
		args = []byte("{}")
	}
	id := fc.ID
	if id == "" {
		id = fmt.Sprintf("call_%d_%s", i, fc.Name)
	}
	return llm.ToolCall{ID: id, Name: fc.Name, Arguments: string(args), Signature: encodeSig(part.ThoughtSignature)}
}

func partType(mime string) llm.PartType {
	switch {
	case strings.HasPrefix(mime, "image/"):
		return llm.PartImage
	case strings.HasPrefix(mime, "audio/"):
		return llm.PartAudio
	}
	return llm.PartFile
}

// chunkEvents translates one streamed response.
func (p *Provider) chunkEvents(model string, r *genai.GenerateContentResponse, toolIndex *int) []*llm.StreamEvent {
	ev := &llm.StreamEvent{ID: r.ResponseID, Model: model}
	if r.ModelVersion != "" {
		ev.Model = r.ModelVersion
	}
	if r.UsageMetadata != nil {
		u := usage(r.UsageMetadata)
		ev.Usage = &u
	}
	var extra []*llm.StreamEvent
	if len(r.Candidates) > 0 {
		cand := r.Candidates[0]
		hasCall := false
		if cand.Content != nil {
			for _, part := range cand.Content.Parts {
				switch {
				case part.FunctionCall != nil:
					hasCall = true
					tc := toolCall(part, *toolIndex)
					extra = append(extra, &llm.StreamEvent{ToolCall: &llm.ToolCallDelta{
						Index: *toolIndex, ID: tc.ID, Name: tc.Name, ArgumentsDelta: tc.Arguments, Signature: tc.Signature}})
					*toolIndex++
				case part.Thought:
					ev.ReasoningDelta += part.Text
					if s := encodeSig(part.ThoughtSignature); s != "" {
						ev.ReasoningSignature = s
					}
				case part.InlineData != nil && strings.HasPrefix(part.InlineData.MIMEType, "image/"):
					ev.Images = append(ev.Images, llm.Image{Data: part.InlineData.Data, MIMEType: part.InlineData.MIMEType})
				default:
					ev.TextDelta += part.Text
				}
			}
		}
		if cand.FinishReason != "" {
			ev.FinishReason = finishReason(cand.FinishReason)
			ev.RawFinishReason = string(cand.FinishReason)
			if hasCall || *toolIndex > 0 {
				ev.FinishReason = llm.FinishToolCalls
			}
		}
	}
	return append([]*llm.StreamEvent{ev}, extra...)
}

func usage(u *genai.GenerateContentResponseUsageMetadata) llm.Usage {
	if u == nil {
		return llm.Usage{}
	}
	return llm.Usage{
		InputTokens:       int64(u.PromptTokenCount),
		OutputTokens:      int64(u.CandidatesTokenCount) + int64(u.ThoughtsTokenCount),
		CachedInputTokens: int64(u.CachedContentTokenCount),
		ReasoningTokens:   int64(u.ThoughtsTokenCount),
		TotalTokens:       int64(u.TotalTokenCount),
	}
}

func finishReason(r genai.FinishReason) llm.FinishReason {
	switch r {
	case "":
		return ""
	case genai.FinishReasonStop:
		return llm.FinishStop
	case genai.FinishReasonMaxTokens:
		return llm.FinishLength
	case genai.FinishReasonSafety, genai.FinishReasonRecitation, genai.FinishReasonBlocklist,
		genai.FinishReasonProhibitedContent, genai.FinishReasonSPII, genai.FinishReasonImageSafety,
		genai.FinishReasonImageProhibitedContent, genai.FinishReasonImageRecitation:
		return llm.FinishContentFilter
	}
	return llm.FinishOther
}

// toTools translates function tools into one Gemini tool.
func toTools(in []llm.Tool) ([]*genai.Tool, error) {
	if len(in) == 0 {
		return nil, nil
	}
	decls := make([]*genai.FunctionDeclaration, 0, len(in))
	for _, t := range in {
		schema, err := llm.SchemaMap(t.Parameters)
		if err != nil {
			return nil, llm.InvalidRequest("tool %q: %v", t.Name, err)
		}
		d := &genai.FunctionDeclaration{Name: t.Name, Description: t.Description}
		if schema != nil {
			d.ParametersJsonSchema = schema
		}
		decls = append(decls, d)
	}
	return []*genai.Tool{{FunctionDeclarations: decls}}, nil
}
