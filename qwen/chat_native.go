package qwen

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"maps"
	"net/http"
	"strconv"
	"strings"

	llm "github.com/andywang2011/go-llm"
)

// Native chat endpoints, relative to NativeBaseURL.
const (
	pathTextGeneration = "/services/aigc/text-generation/generation"
	// pathMultimodal is declared with the image code.
)

// NativeEndpoint picks the DashScope chat endpoint of [NativeOptions].
type NativeEndpoint string

// Native chat endpoints.
const (
	// NativeAuto uses the multimodal endpoint for Qwen 3.5 and later, vision
	// and omni models, and the text endpoint for the rest.
	NativeAuto NativeEndpoint = ""
	// NativeText is text-generation: text-only models, with tools and JSON mode.
	NativeText NativeEndpoint = "text"
	// NativeMultimodal is multimodal-generation: required by qwen4-max even for
	// text, and by vision models; it takes no tools.
	NativeMultimodal NativeEndpoint = "multimodal"
)

// NativeOptions tunes [Provider.ChatNative] and [Provider.ChatNativeStream].
type NativeOptions struct {
	Endpoint NativeEndpoint
	// InspectInput and InspectOutput add the AI security guardrail
	// (X-DashScope-DataInspection) to the request or the reply. The account
	// must have the guardrail enabled, or the call fails with 403.
	InspectInput, InspectOutput bool
}

func (o NativeOptions) multimodal(model string) bool {
	switch o.Endpoint {
	case NativeText:
		return false
	case NativeMultimodal:
		return true
	}
	if strings.Contains(model, "-vl") || strings.Contains(model, "omni") {
		return true
	}
	// qwen3.5-plus, qwen3.7-plus, qwen4-max: the text endpoint rejects them.
	rest, ok := strings.CutPrefix(model, "qwen")
	if !ok {
		return false
	}
	end := 0
	for end < len(rest) && (rest[end] == '.' || rest[end] >= '0' && rest[end] <= '9') {
		end++
	}
	v, err := strconv.ParseFloat(strings.TrimSuffix(rest[:end], "."), 64)
	return err == nil && v >= 3.5
}

func (o NativeOptions) header(h http.Header, stream bool) http.Header {
	out := h.Clone()
	if out == nil {
		out = http.Header{}
	}
	if stream {
		out.Set("X-DashScope-SSE", "enable")
	}
	if o.InspectInput || o.InspectOutput {
		insp := map[string]string{}
		if o.InspectInput {
			insp["input"] = "cip"
		}
		if o.InspectOutput {
			insp["output"] = "cip"
		}
		b, _ := json.Marshal(insp)
		out.Set("X-DashScope-DataInspection", string(b))
	}
	return out
}

// ChatNative sends a chat request through the native DashScope API instead of
// the OpenAI-compatible one. Tools, JSON mode, reasoning and every ChatReq
// field work as in Chat; ChatReq.Extra entries go into "parameters", so
// [ChatOptions] applies unchanged. Use it for features that only the native API
// has, such as the AI security guardrail ([NativeOptions]), search sources
// and citations (Extra enable_source, enable_citation).
//
// API reference: https://platform.qianwenai.com/docs/api-reference/chat/dashscope.md
func (p *Provider) ChatNative(ctx context.Context, req llm.ChatReq, opt NativeOptions) (*llm.ChatResp, error) {
	body, path, err := p.nativeBody(req, opt, false)
	if err != nil {
		return nil, err
	}
	raw, err := p.call(ctx, http.MethodPost, p.cfg.NativeBaseURL+path, req.Model, opt.header(req.Header, false), body)
	if err != nil {
		return nil, err
	}
	var r nativeReply
	if err := json.Unmarshal(raw, &r); err != nil {
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "malformed response: " + err.Error()}
	}
	resp := &llm.ChatResp{ID: r.RequestID, Model: req.Model, Provider: p.Name(), Message: llm.Message{Role: llm.RoleAssistant},
		Usage: r.Usage.usage(), Raw: raw}
	if len(r.Output.Choices) == 0 {
		return nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "no choices in the response"}
	}
	c := r.Output.Choices[0]
	if rc := c.Message.ReasoningContent; rc != "" {
		resp.Message.Parts = append(resp.Message.Parts, llm.Part{Type: llm.PartReasoning, Text: rc})
	}
	if text := c.Message.text(); text != "" {
		resp.Message.Parts = append(resp.Message.Parts, llm.Text(text))
	}
	for _, tc := range c.Message.ToolCalls {
		resp.Message.ToolCalls = append(resp.Message.ToolCalls, llm.ToolCall{ID: tc.ID, Name: tc.Function.Name, Arguments: tc.Function.Arguments})
	}
	resp.RawFinishReason = c.FinishReason
	resp.FinishReason = nativeFinish(c.FinishReason)
	return resp, nil
}

// ChatNativeStream streams a native chat request. Text, reasoning and tool-call
// fragments arrive as they are produced; the last event carries the finish
// reason and usage.
//
// API reference: https://platform.qianwenai.com/docs/api-reference/chat/dashscope.md
func (p *Provider) ChatNativeStream(ctx context.Context, req llm.ChatReq, opt NativeOptions) iter.Seq2[*llm.StreamEvent, error] {
	return func(yield func(*llm.StreamEvent, error) bool) {
		body, path, err := p.nativeBody(req, opt, true)
		if err != nil {
			yield(nil, err)
			return
		}
		resp, err := p.open(ctx, p.cfg.NativeBaseURL+path, req.Model, opt.header(req.Header, true), body)
		if err != nil {
			yield(nil, err)
			return
		}
		defer resp.Body.Close()
		sc := bufio.NewScanner(resp.Body)
		sc.Buffer(make([]byte, 0, 64<<10), 8<<20)
		var id string
		for sc.Scan() {
			data, ok := strings.CutPrefix(sc.Text(), "data:")
			if !ok {
				continue
			}
			data = strings.TrimSpace(data)
			if data == "" || data == "[DONE]" {
				continue
			}
			var r nativeReply
			if err := json.Unmarshal([]byte(data), &r); err != nil {
				yield(nil, &llm.Error{Provider: p.Name(), Model: req.Model, Message: "malformed stream event: " + err.Error()})
				return
			}
			if r.Code != "" && r.StatusCode >= 400 {
				yield(nil, &llm.Error{Provider: p.Name(), Model: req.Model, StatusCode: r.StatusCode, Code: r.Code, Message: r.Message, RequestID: r.RequestID})
				return
			}
			if id == "" {
				id = r.RequestID
			}
			if len(r.Output.Choices) == 0 {
				continue
			}
			c := r.Output.Choices[0]
			ev := &llm.StreamEvent{ID: id, Model: req.Model, TextDelta: c.Message.text(), ReasoningDelta: c.Message.ReasoningContent}
			if !emit(yield, ev) {
				return
			}
			for _, tc := range c.Message.ToolCalls {
				d := &llm.ToolCallDelta{Index: tc.Index, ID: tc.ID, Name: tc.Function.Name, ArgumentsDelta: tc.Function.Arguments}
				if !emit(yield, &llm.StreamEvent{ID: id, Model: req.Model, ToolCall: d}) {
					return
				}
			}
			if c.FinishReason != "" && c.FinishReason != "null" {
				u := r.Usage.usage()
				if !yield(&llm.StreamEvent{ID: id, Model: req.Model, FinishReason: nativeFinish(c.FinishReason), RawFinishReason: c.FinishReason, Usage: &u}, nil) {
					return
				}
			}
		}
		if err := sc.Err(); err != nil {
			yield(nil, err)
		}
	}
}

// emit yields ev unless it carries nothing.
func emit(yield func(*llm.StreamEvent, error) bool, ev *llm.StreamEvent) bool {
	if ev.TextDelta == "" && ev.ReasoningDelta == "" && ev.ToolCall == nil {
		return true
	}
	return yield(ev, nil)
}

// open sends a streaming request and returns the response for reading.
func (p *Provider) open(ctx context.Context, url, model string, header http.Header, body any) (*http.Response, error) {
	b, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("qwen: encode request: %w", err)
	}
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("qwen: %w", err)
	}
	for k, v := range llm.MergeHeaders(p.cfg.Headers, p.cfg.HeaderFunc, model, header) {
		r.Header[k] = v
	}
	r.Header.Set("Authorization", "Bearer "+p.cfg.APIKey)
	r.Header.Set("Content-Type", "application/json")
	resp, err := p.hc.Do(r)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 300 {
		return resp, nil
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return nil, p.errorFrom(model, resp, raw)
}

type nativeReply struct {
	StatusCode int    `json:"status_code"`
	RequestID  string `json:"request_id"`
	Code       string `json:"code"`
	Message    string `json:"message"`
	Output     struct {
		Choices []struct {
			FinishReason string        `json:"finish_reason"`
			Message      nativeMessage `json:"message"`
		} `json:"choices"`
	} `json:"output"`
	Usage nativeUsage `json:"usage"`
}

type nativeMessage struct {
	Content          json.RawMessage `json:"content"`
	ReasoningContent string          `json:"reasoning_content"`
	ToolCalls        []struct {
		Index    int    `json:"index"`
		ID       string `json:"id"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	} `json:"tool_calls"`
}

// text returns the content as a string; vision models send a list of parts.
func (m nativeMessage) text() string {
	if len(m.Content) == 0 {
		return ""
	}
	var s string
	if json.Unmarshal(m.Content, &s) == nil {
		return s
	}
	var parts []struct {
		Text string `json:"text"`
	}
	if json.Unmarshal(m.Content, &parts) == nil {
		var sb strings.Builder
		for _, p := range parts {
			sb.WriteString(p.Text)
		}
		return sb.String()
	}
	return ""
}

type nativeUsage struct {
	InputTokens         int64 `json:"input_tokens"`
	OutputTokens        int64 `json:"output_tokens"`
	TotalTokens         int64 `json:"total_tokens"`
	OutputTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
	PromptTokensDetails struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

func (u nativeUsage) usage() llm.Usage {
	total := u.TotalTokens
	if total == 0 {
		total = u.InputTokens + u.OutputTokens
	}
	return llm.Usage{InputTokens: u.InputTokens, OutputTokens: u.OutputTokens, TotalTokens: total,
		ReasoningTokens: u.OutputTokensDetails.ReasoningTokens, CachedInputTokens: u.PromptTokensDetails.CachedTokens}
}

func nativeFinish(s string) llm.FinishReason {
	switch s {
	case "stop":
		return llm.FinishStop
	case "length":
		return llm.FinishLength
	case "tool_calls":
		return llm.FinishToolCalls
	case "", "null":
		return ""
	}
	return llm.FinishOther
}

// nativeBody builds the request and picks the endpoint path.
func (p *Provider) nativeBody(req llm.ChatReq, opt NativeOptions, stream bool) (map[string]any, string, error) {
	msgs, err := nativeMessages(req.Messages)
	if err != nil {
		return nil, "", err
	}
	params := map[string]any{"result_format": "message"}
	if len(req.Tools) > 0 {
		tools := make([]any, len(req.Tools))
		for i, t := range req.Tools {
			schema, err := llm.SchemaMap(t.Parameters)
			if err != nil {
				return nil, "", llm.InvalidRequest("Tools[%d]: %v", i, err)
			}
			if schema == nil {
				schema = map[string]any{}
			}
			tools[i] = map[string]any{"type": "function", "function": map[string]any{"name": t.Name, "description": t.Description, "parameters": schema}}
		}
		params["tools"] = tools
	}
	switch tc := req.ToolChoice; tc.Mode {
	case "":
	case llm.ToolModeAuto, llm.ToolModeNone, llm.ToolModeRequired:
		params["tool_choice"] = string(tc.Mode)
	case llm.ToolModeTool:
		params["tool_choice"] = map[string]any{"type": "function", "function": map[string]any{"name": tc.Name}}
	}
	if rf := req.ResponseFormat; rf != nil {
		switch rf.Type {
		case llm.FormatJSONObject:
			params["response_format"] = map[string]any{"type": "json_object"}
		case llm.FormatJSONSchema:
			schema, err := llm.SchemaMap(rf.Schema)
			if err != nil {
				return nil, "", llm.InvalidRequest("response schema: %v", err)
			}
			params["response_format"] = map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": rf.Name, "schema": schema, "strict": rf.Strict}}
		}
	}
	if req.MaxTokens > 0 {
		params["max_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		params["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		params["top_p"] = *req.TopP
	}
	if req.Seed != nil {
		params["seed"] = *req.Seed
	}
	if len(req.Stop) > 0 {
		params["stop"] = req.Stop
	}
	if r := req.Reasoning; r != nil {
		maps.Copy(params, Dialect().Reasoning(*r))
	}
	if stream {
		params["stream"] = true
		params["incremental_output"] = true
	}
	maps.Copy(params, req.Extra)
	path := pathTextGeneration
	if opt.multimodal(req.Model) {
		path = pathMultimodal
	}
	return map[string]any{"model": req.Model, "input": map[string]any{"messages": msgs}, "parameters": params}, path, nil
}

func nativeMessages(in []llm.Message) ([]any, error) {
	out := make([]any, 0, len(in))
	for i, m := range in {
		switch m.Role {
		case llm.RoleSystem:
			out = append(out, map[string]any{"role": "system", "content": m.Text()})
		case llm.RoleUser:
			parts := make([]any, 0, len(m.Parts))
			for _, part := range m.Parts {
				switch part.Type {
				case llm.PartText:
					parts = append(parts, map[string]any{"text": part.Text})
				case llm.PartImage:
					parts = append(parts, map[string]any{"image": nativeSource(part, "image/png")})
				case llm.PartAudio:
					parts = append(parts, map[string]any{"audio": nativeSource(part, "audio/wav")})
				case llm.PartFile:
					if part.URL != "" {
						parts = append(parts, map[string]any{"file_url": part.URL})
					} else if len(part.Data) > 0 {
						parts = append(parts, map[string]any{"file_data": "data:" + orDefault(part.MIMEType, "application/pdf") + ";base64," + base64.StdEncoding.EncodeToString(part.Data), "filename": orDefault(part.Filename, "document.pdf")})
					} else {
						return nil, llm.InvalidRequest("Messages[%d]: a native file part needs URL or Data", i)
					}
				default:
					return nil, llm.InvalidRequest("Messages[%d]: unsupported part type %q", i, part.Type)
				}
			}
			if len(parts) == 1 {
				if t, ok := parts[0].(map[string]any)["text"].(string); ok {
					out = append(out, map[string]any{"role": "user", "content": t})
					continue
				}
			}
			out = append(out, map[string]any{"role": "user", "content": parts})
		case llm.RoleAssistant:
			msg := map[string]any{"role": "assistant", "content": m.Text()}
			for _, part := range m.Parts {
				if part.Type == llm.PartReasoning && part.Text != "" {
					msg["reasoning_content"] = part.Text
				}
			}
			if len(m.ToolCalls) > 0 {
				calls := make([]any, len(m.ToolCalls))
				for j, tc := range m.ToolCalls {
					calls[j] = map[string]any{"id": tc.ID, "type": "function", "function": map[string]any{"name": tc.Name, "arguments": tc.Arguments}}
				}
				msg["tool_calls"] = calls
			}
			maps.Copy(msg, m.Extra) // for example "partial": true
			out = append(out, msg)
		case llm.RoleTool:
			out = append(out, map[string]any{"role": "tool", "tool_call_id": m.ToolCallID, "content": m.Text()})
		default:
			return nil, llm.InvalidRequest("Messages[%d]: unknown role %q", i, m.Role)
		}
	}
	return out, nil
}

func nativeSource(part llm.Part, defMIME string) string {
	if len(part.Data) > 0 {
		return "data:" + orDefault(part.MIMEType, defMIME) + ";base64," + base64.StdEncoding.EncodeToString(part.Data)
	}
	return part.URL
}

func orDefault(s, def string) string {
	if s == "" {
		return def
	}
	return s
}
