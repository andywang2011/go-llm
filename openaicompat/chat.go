package openaicompat

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"iter"
	"maps"
	"slices"
	"strings"

	llm "github.com/andywang2011/go-llm"
	sdk "github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/packages/param"
	"github.com/openai/openai-go/v4/packages/respjson"
	"github.com/openai/openai-go/v4/shared"
)

// Chat implements llm.ChatProvider.
//
// API reference: https://platform.openai.com/docs/api-reference/chat/create
func (p *Provider) Chat(ctx context.Context, req llm.ChatReq) (*llm.ChatResp, error) {
	params, err := p.chatParams(req, false)
	if err != nil {
		return nil, err
	}
	c, err := p.chat.New(ctx, params, p.timed(p.RequestOptions(req.Model, req.Header))...)
	if err != nil {
		return nil, p.wrapErr(req.Model, err)
	}
	return p.chatResp(c), nil
}

// ChatStream implements llm.ChatProvider.
//
// API reference: https://platform.openai.com/docs/api-reference/chat/create
func (p *Provider) ChatStream(ctx context.Context, req llm.ChatReq) iter.Seq2[*llm.StreamEvent, error] {
	return func(yield func(*llm.StreamEvent, error) bool) {
		params, err := p.chatParams(req, true)
		if err != nil {
			yield(nil, err)
			return
		}
		stream := p.chat.NewStreaming(ctx, params, p.RequestOptions(req.Model, req.Header)...)
		defer stream.Close()
		for stream.Next() {
			for _, ev := range p.chunkEvents(stream.Current()) {
				if !yield(ev, nil) {
					return
				}
			}
		}
		if err := stream.Err(); err != nil {
			yield(nil, p.wrapErr(req.Model, err))
		}
	}
}

// chatParams translates a request. stream adds stream options.
func (p *Provider) chatParams(req llm.ChatReq, stream bool) (sdk.ChatCompletionNewParams, error) {
	var params sdk.ChatCompletionNewParams
	params.Model = req.Model
	if rf := req.ResponseFormat; rf != nil && p.cfg.Dialect.JSONObjectOnly && (rf.Type == llm.FormatJSONSchema || rf.Type == llm.FormatJSONObject) {
		instr, err := llm.SchemaInstruction(rf)
		if err != nil {
			return params, llm.InvalidRequest("response schema: %v", err)
		}
		req.Messages = append([]llm.Message{llm.System(instr)}, req.Messages...)
		req.ResponseFormat = llm.JSONObject()
	}
	msgs, err := p.toMessages(req.Messages)
	if err != nil {
		return params, err
	}
	params.Messages = msgs

	for _, t := range req.Tools {
		schema, err := llm.SchemaMap(t.Parameters)
		if err != nil {
			return params, llm.InvalidRequest("tool %q: %v", t.Name, err)
		}
		def := shared.FunctionDefinitionParam{Name: t.Name, Parameters: schema}
		if t.Description != "" {
			def.Description = param.NewOpt(t.Description)
		}
		if t.Strict {
			def.Strict = param.NewOpt(true)
		}
		params.Tools = append(params.Tools, sdk.ChatCompletionFunctionTool(def))
	}
	switch req.ToolChoice.Mode {
	case "":
	case llm.ToolModeTool:
		params.ToolChoice = sdk.ToolChoiceOptionFunctionToolChoice(
			sdk.ChatCompletionNamedToolChoiceFunctionParam{Name: req.ToolChoice.Name})
	default:
		params.ToolChoice = sdk.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt(string(req.ToolChoice.Mode))}
	}

	if rf := req.ResponseFormat; rf != nil {
		switch rf.Type {
		case llm.FormatJSONObject:
			params.ResponseFormat.OfJSONObject = &shared.ResponseFormatJSONObjectParam{}
		case llm.FormatJSONSchema:
			schema, err := llm.SchemaMap(rf.Schema)
			if err != nil {
				return params, llm.InvalidRequest("response schema: %v", err)
			}
			name := rf.Name
			if name == "" {
				name = "response"
			}
			js := shared.ResponseFormatJSONSchemaJSONSchemaParam{Name: name, Schema: schema}
			if rf.Strict {
				js.Strict = param.NewOpt(true)
			}
			params.ResponseFormat.OfJSONSchema = &shared.ResponseFormatJSONSchemaParam{JSONSchema: js}
		case "text", "":
		default:
			return params, llm.InvalidRequest("unknown response format %q", rf.Type)
		}
	}

	extra := map[string]any{}
	if req.MaxTokens > 0 {
		if p.cfg.Dialect.MaxTokensField == "max_tokens" {
			params.MaxTokens = param.NewOpt(int64(req.MaxTokens))
		} else {
			params.MaxCompletionTokens = param.NewOpt(int64(req.MaxTokens))
		}
	}
	if req.Temperature != nil {
		params.Temperature = param.NewOpt(*req.Temperature)
	}
	if req.TopP != nil {
		params.TopP = param.NewOpt(*req.TopP)
	}
	if req.Seed != nil {
		params.Seed = param.NewOpt(*req.Seed)
	}
	if len(req.Stop) > 0 {
		params.Stop.OfStringArray = req.Stop
	}
	if req.User != "" {
		params.User = param.NewOpt(req.User)
	}
	if r := req.Reasoning; r != nil {
		if p.cfg.Dialect.Reasoning != nil {
			maps.Copy(extra, p.cfg.Dialect.Reasoning(*r))
		} else if r.Effort != "" {
			params.ReasoningEffort = shared.ReasoningEffort(r.Effort)
		}
	}
	if stream && !p.cfg.Dialect.NoStreamUsage {
		params.StreamOptions.IncludeUsage = param.NewOpt(true)
	}
	maps.Copy(extra, req.Extra)
	if len(extra) > 0 {
		params.SetExtraFields(extra)
	}
	return params, nil
}

// toMessages translates the conversation.
func (p *Provider) toMessages(in []llm.Message) ([]sdk.ChatCompletionMessageParamUnion, error) {
	out := make([]sdk.ChatCompletionMessageParamUnion, 0, len(in))
	for i, m := range in {
		switch m.Role {
		case llm.RoleSystem:
			out = append(out, sdk.SystemMessage(m.Text()))
		case llm.RoleUser:
			if onlyText(m.Parts) {
				out = append(out, sdk.UserMessage(m.Text()))
				continue
			}
			parts := make([]sdk.ChatCompletionContentPartUnionParam, 0, len(m.Parts))
			for _, part := range m.Parts {
				cp, ok, err := toContentPart(part)
				if err != nil {
					return nil, llm.InvalidRequest("Messages[%d]: %v", i, err)
				}
				if ok {
					parts = append(parts, cp)
				}
			}
			out = append(out, sdk.UserMessage(parts))
		case llm.RoleAssistant:
			var a sdk.ChatCompletionAssistantMessageParam
			if text := m.Text(); text != "" {
				a.Content.OfString = param.NewOpt(text)
			}
			fields := map[string]any{}
			if d := p.cfg.Dialect; d.EchoReasoning && d.ReasoningField != "" {
				if r := m.Reasoning(); r != "" {
					fields[d.ReasoningField] = r
				}
			}
			maps.Copy(fields, m.Extra)
			if len(fields) > 0 {
				a.SetExtraFields(fields)
			}
			for _, tc := range m.ToolCalls {
				call := &sdk.ChatCompletionMessageFunctionToolCallParam{
					ID:       tc.ID,
					Function: sdk.ChatCompletionMessageFunctionToolCallFunctionParam{Name: tc.Name, Arguments: tc.Arguments},
				}
				if p.cfg.Dialect.ThoughtSignatures && tc.Signature != "" {
					call.SetExtraFields(map[string]any{"extra_content": map[string]any{
						"google": map[string]any{"thought_signature": tc.Signature}}})
				}
				a.ToolCalls = append(a.ToolCalls, sdk.ChatCompletionMessageToolCallUnionParam{OfFunction: call})
			}
			out = append(out, sdk.ChatCompletionMessageParamUnion{OfAssistant: &a})
		case llm.RoleTool:
			out = append(out, sdk.ToolMessage(m.Text(), m.ToolCallID))
		default:
			if !slices.Contains(p.cfg.Dialect.ExtraRoles, m.Role) {
				return nil, llm.InvalidRequest("Messages[%d]: unknown role %q", i, m.Role)
			}
			out = append(out, param.Override[sdk.ChatCompletionMessageParamUnion](
				map[string]any{"role": string(m.Role), "content": m.Text()}))
		}
	}
	return out, nil
}

func onlyText(parts []llm.Part) bool {
	for _, p := range parts {
		if p.Type != llm.PartText {
			return false
		}
	}
	return true
}

// toContentPart translates one user part; ok is false for parts that are
// not sent (reasoning).
func toContentPart(part llm.Part) (sdk.ChatCompletionContentPartUnionParam, bool, error) {
	switch part.Type {
	case llm.PartText:
		return sdk.TextContentPart(part.Text), true, nil
	case llm.PartImage:
		if part.FileID != "" && len(part.Data) == 0 && part.URL == "" {
			// Vendors with a files API (Doubao) accept {"image_url": {"file_id": ...}}.
			return param.Override[sdk.ChatCompletionContentPartUnionParam](map[string]any{
				"type": "image_url", "image_url": map[string]any{"file_id": part.FileID}}), true, nil
		}
		url := part.URL
		if len(part.Data) > 0 {
			url = dataURL(part.MIMEType, "image/png", part.Data)
		}
		if url == "" {
			return sdk.ChatCompletionContentPartUnionParam{}, false, errString("image part needs Data or URL")
		}
		return sdk.ImageContentPart(sdk.ChatCompletionContentPartImageImageURLParam{URL: url, Detail: part.Detail}), true, nil
	case llm.PartFile:
		var f sdk.ChatCompletionContentPartFileFileParam
		switch {
		case len(part.Data) > 0:
			f.FileData = param.NewOpt(dataURL(part.MIMEType, "application/pdf", part.Data))
			f.Filename = param.NewOpt(defaultName(part.Filename, "document.pdf"))
		case part.FileID != "":
			f.FileID = param.NewOpt(part.FileID)
		case strings.HasPrefix(part.URL, "data:"):
			f.FileData = param.NewOpt(part.URL)
			f.Filename = param.NewOpt(defaultName(part.Filename, "document.pdf"))
		default:
			return sdk.ChatCompletionContentPartUnionParam{}, false,
				errString("file part needs Data or FileID (file URLs are not supported by Chat Completions)")
		}
		return sdk.FileContentPart(f), true, nil
	case llm.PartAudio:
		if len(part.Data) == 0 {
			return sdk.ChatCompletionContentPartUnionParam{}, false, errString("audio part needs Data")
		}
		return sdk.InputAudioContentPart(sdk.ChatCompletionContentPartInputAudioInputAudioParam{
			Data:   base64.StdEncoding.EncodeToString(part.Data),
			Format: audioFormat(part.MIMEType),
		}), true, nil
	case llm.PartReasoning:
		return sdk.ChatCompletionContentPartUnionParam{}, false, nil
	}
	return sdk.ChatCompletionContentPartUnionParam{}, false, errString("unknown part type " + string(part.Type))
}

type errString string

func (e errString) Error() string { return string(e) }

func dataURL(mime, def string, data []byte) string {
	if mime == "" {
		mime = def
	}
	return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data)
}

func defaultName(name, def string) string {
	if name == "" {
		return def
	}
	return name
}

func audioFormat(mime string) string {
	switch {
	case strings.Contains(mime, "mpeg"), strings.Contains(mime, "mp3"):
		return "mp3"
	default:
		return "wav"
	}
}

// chatResp translates a completion.
func (p *Provider) chatResp(c *sdk.ChatCompletion) *llm.ChatResp {
	resp := &llm.ChatResp{
		ID:       c.ID,
		Model:    c.Model,
		Provider: p.cfg.Name,
		Message:  llm.Message{Role: llm.RoleAssistant},
		Usage:    usage(c.Usage),
	}
	if raw := c.RawJSON(); raw != "" {
		resp.Raw = json.RawMessage(raw)
	}
	if len(c.Choices) == 0 {
		return resp
	}
	ch := c.Choices[0]
	if r := p.extraString(ch.Message.JSON.ExtraFields); r != "" {
		resp.Message.Parts = append(resp.Message.Parts, llm.Part{Type: llm.PartReasoning, Text: r})
	}
	if ch.Message.Content != "" {
		resp.Message.Parts = append(resp.Message.Parts, llm.Text(ch.Message.Content))
	}
	for _, tc := range ch.Message.ToolCalls {
		resp.Message.ToolCalls = append(resp.Message.ToolCalls,
			llm.ToolCall{ID: tc.ID, Name: tc.Function.Name, Arguments: tc.Function.Arguments, Signature: p.thoughtSignature(tc.RawJSON())})
	}
	resp.RawFinishReason = ch.FinishReason
	resp.FinishReason = finishReason(ch.FinishReason)
	return resp
}

// chunkEvents translates one stream chunk; a chunk with several tool call
// fragments becomes several events.
func (p *Provider) chunkEvents(ch sdk.ChatCompletionChunk) []*llm.StreamEvent {
	ev := &llm.StreamEvent{ID: ch.ID, Model: ch.Model}
	if ch.JSON.Usage.Valid() && ch.Usage.TotalTokens > 0 {
		u := usage(ch.Usage)
		ev.Usage = &u
	}
	var extra []*llm.StreamEvent
	if len(ch.Choices) > 0 {
		c := ch.Choices[0]
		ev.TextDelta = c.Delta.Content
		ev.ReasoningDelta = p.extraString(c.Delta.JSON.ExtraFields)
		if c.FinishReason != "" {
			ev.FinishReason = finishReason(c.FinishReason)
			ev.RawFinishReason = c.FinishReason
		}
		for i, tc := range c.Delta.ToolCalls {
			d := &llm.ToolCallDelta{Index: int(tc.Index), ID: tc.ID, Name: tc.Function.Name, ArgumentsDelta: tc.Function.Arguments, Signature: p.thoughtSignature(tc.RawJSON())}
			if i == 0 {
				ev.ToolCall = d
			} else {
				extra = append(extra, &llm.StreamEvent{ToolCall: d})
			}
		}
	}
	return append([]*llm.StreamEvent{ev}, extra...)
}

// thoughtSignature reads the signature of a tool call from its raw JSON.
func (p *Provider) thoughtSignature(call string) string {
	if !p.cfg.Dialect.ThoughtSignatures {
		return ""
	}
	var c struct {
		ExtraContent struct {
			Google struct {
				ThoughtSignature string `json:"thought_signature"`
			} `json:"google"`
		} `json:"extra_content"`
	}
	if err := json.Unmarshal([]byte(call), &c); err != nil {
		return ""
	}
	return c.ExtraContent.Google.ThoughtSignature
}

// extraString reads the dialect's reasoning field from undeclared JSON fields.
func (p *Provider) extraString(fields map[string]respjson.Field) string {
	name := p.cfg.Dialect.ReasoningField
	if name == "" {
		return ""
	}
	f, ok := fields[name]
	if !ok {
		return ""
	}
	var s string
	if err := json.Unmarshal([]byte(f.Raw()), &s); err != nil {
		return ""
	}
	return s
}

func usage(u sdk.CompletionUsage) llm.Usage {
	return llm.Usage{
		InputTokens:       u.PromptTokens,
		OutputTokens:      u.CompletionTokens,
		CachedInputTokens: u.PromptTokensDetails.CachedTokens,
		ReasoningTokens:   u.CompletionTokensDetails.ReasoningTokens,
		TotalTokens:       u.TotalTokens,
	}
}

func finishReason(s string) llm.FinishReason {
	switch s {
	case "stop":
		return llm.FinishStop
	case "length":
		return llm.FinishLength
	case "tool_calls", "function_call":
		return llm.FinishToolCalls
	case "content_filter":
		return llm.FinishContentFilter
	case "":
		return ""
	}
	return llm.FinishOther
}
