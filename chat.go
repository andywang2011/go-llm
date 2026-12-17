package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
)

// Role is the author of a [Message].
type Role string

// Roles.
const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// Other Role values are vendor-defined roles. Providers that do not know a
// role return an invalid-request error.

// PartType is the kind of a [Part].
type PartType string

// Part types.
const (
	PartText      PartType = "text"
	PartImage     PartType = "image"
	PartFile      PartType = "file"
	PartAudio     PartType = "audio"
	PartReasoning PartType = "reasoning"
)

// Part is one piece of message content. Media parts carry their bytes in
// Data, a public or vendor URL in URL, or a vendor file id in FileID: set
// exactly one.
type Part struct {
	Type PartType
	// Text is the text of a text or reasoning part.
	Text string
	// Data is inline media bytes (image, PDF, audio).
	Data []byte
	// MIMEType describes Data or URL ("image/png", "application/pdf", "audio/wav").
	MIMEType string
	// URL is an http(s) URL or a vendor file URI.
	URL string
	// FileID is a file id returned by [Client.UploadFile].
	FileID string
	// Filename is the file name sent with a file part.
	Filename string
	// Detail is the image detail hint ("low", "high", "auto"), where supported.
	Detail string
	// Signature is an opaque signature the vendor attached to this part
	// (reasoning blocks, Gemini thought signatures). Vendors that sign parts
	// require it to be sent back unchanged on later turns.
	Signature string
}

// Message is one turn of a conversation.
type Message struct {
	Role  Role
	Parts []Part
	// ToolCalls are the tool invocations requested by an assistant message.
	ToolCalls []ToolCall
	// ToolCallID links a tool message to the [ToolCall] it answers.
	ToolCallID string
	// Name is the tool name of a tool message (required by some vendors).
	Name string
	// Extra is merged into this message's vendor JSON, for per-message
	// fields this library does not model (DeepSeek's "prefix"). Only
	// OpenAI-compatible providers read it, and only on assistant messages.
	Extra map[string]any
}

// Text returns the concatenated text parts of m.
func (m Message) Text() string {
	var b strings.Builder
	for _, p := range m.Parts {
		if p.Type == PartText {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

// Reasoning returns the concatenated reasoning parts of m.
func (m Message) Reasoning() string {
	var b strings.Builder
	for _, p := range m.Parts {
		if p.Type == PartReasoning {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

// System builds a system message.
func System(text string) Message { return Message{Role: RoleSystem, Parts: []Part{Text(text)}} }

// User builds a user message from text.
func User(text string) Message { return Message{Role: RoleUser, Parts: []Part{Text(text)}} }

// UserParts builds a user message from mixed parts (text, images, files).
func UserParts(parts ...Part) Message { return Message{Role: RoleUser, Parts: parts} }

// Assistant builds an assistant message from text, for few-shot prompts and history.
func Assistant(text string) Message { return Message{Role: RoleAssistant, Parts: []Part{Text(text)}} }

// ToolResult builds the tool message that answers call with content
// (usually JSON).
func ToolResult(call ToolCall, content string) Message {
	return Message{Role: RoleTool, ToolCallID: call.ID, Name: call.Name, Parts: []Part{Text(content)}}
}

// Text builds a text part.
func Text(text string) Part { return Part{Type: PartText, Text: text} }

// ImageURL builds an image part from an http(s) or data URL.
func ImageURL(url string) Part { return Part{Type: PartImage, URL: url} }

// ImageData builds an image part from bytes; mimeType is e.g. "image/png".
func ImageData(data []byte, mimeType string) Part {
	return Part{Type: PartImage, Data: data, MIMEType: mimeType}
}

// PDF builds a file part from PDF bytes.
func PDF(data []byte, filename string) Part {
	return Part{Type: PartFile, Data: data, MIMEType: "application/pdf", Filename: filename}
}

// FileData builds a file part from bytes.
func FileData(data []byte, mimeType, filename string) Part {
	return Part{Type: PartFile, Data: data, MIMEType: mimeType, Filename: filename}
}

// FileURL builds a file part from a URL or vendor file URI.
func FileURL(url, mimeType string) Part { return Part{Type: PartFile, URL: url, MIMEType: mimeType} }

// FileRefPart builds a file part from a file uploaded with [Client.UploadFile].
func FileRefPart(f *File) Part {
	return Part{Type: PartFile, FileID: f.ID, URL: f.URI, MIMEType: f.MIMEType, Filename: f.Filename}
}

// AudioData builds an audio input part; mimeType is e.g. "audio/wav" or "audio/mpeg".
func AudioData(data []byte, mimeType string) Part {
	return Part{Type: PartAudio, Data: data, MIMEType: mimeType}
}

// Tool declares a function the model may call.
type Tool struct {
	Name        string
	Description string
	// Parameters is the JSON Schema of the arguments: a map, a struct that
	// marshals to a schema, or json.RawMessage. Nil means no arguments.
	Parameters any
	// Strict asks for exact schema adherence where the vendor supports it.
	Strict bool
}

// ToolCall is a function invocation requested by the model.
type ToolCall struct {
	// ID identifies the call; echo it in [ToolResult]. Providers synthesise
	// one when the vendor does not.
	ID   string
	Name string
	// Arguments is the JSON object of arguments, as produced by the model.
	Arguments string
	// Signature is an opaque vendor signature for this call (Gemini thought
	// signature); keep the assistant message intact when sending it back.
	Signature string
}

// Decode unmarshals the arguments into v.
func (tc ToolCall) Decode(v any) error {
	args := tc.Arguments
	if strings.TrimSpace(args) == "" {
		args = "{}"
	}
	return json.Unmarshal([]byte(args), v)
}

// ToolChoice constrains tool use. The zero value lets the model decide.
type ToolChoice struct {
	// Mode is empty (the model decides) or one of the ToolMode constants.
	Mode ToolChoiceMode
	// Name is the tool to call when Mode is "tool".
	Name string
}

// ToolChoiceMode is how the model may use tools.
type ToolChoiceMode string

// Tool choice modes.
const (
	ToolModeAuto     ToolChoiceMode = "auto"
	ToolModeNone     ToolChoiceMode = "none"
	ToolModeRequired ToolChoiceMode = "required"
	ToolModeTool     ToolChoiceMode = "tool"
)

// Tool choice presets.
var (
	ToolChoiceAuto     = ToolChoice{Mode: ToolModeAuto}
	ToolChoiceNone     = ToolChoice{Mode: ToolModeNone}
	ToolChoiceRequired = ToolChoice{Mode: ToolModeRequired}
)

// ToolChoiceTool forces a call to the named tool.
func ToolChoiceTool(name string) ToolChoice { return ToolChoice{Mode: ToolModeTool, Name: name} }

// ResponseFormatType selects the kind of structured output.
type ResponseFormatType string

// Response format types.
const (
	FormatText       ResponseFormatType = "text"
	FormatJSONObject ResponseFormatType = "json_object"
	FormatJSONSchema ResponseFormatType = "json_schema"
)

// ResponseFormat asks for structured output.
type ResponseFormat struct {
	// Type is one of the Format constants.
	Type ResponseFormatType
	// Name names the schema (json_schema only).
	Name string
	// Schema is the JSON Schema (json_schema only); same forms as [Tool.Parameters].
	Schema any
	// Strict asks for exact schema adherence where supported.
	Strict bool
}

// JSONObject asks for any valid JSON object.
func JSONObject() *ResponseFormat { return &ResponseFormat{Type: FormatJSONObject} }

// JSONSchema asks for JSON that matches schema.
func JSONSchema(name string, schema any) *ResponseFormat {
	return &ResponseFormat{Type: FormatJSONSchema, Name: name, Schema: schema, Strict: true}
}

// Effort is how hard a thinking model should think.
type Effort string

// Reasoning effort levels. A model accepts the levels it supports.
const (
	EffortNone    Effort = "none"
	EffortMinimal Effort = "minimal"
	EffortLow     Effort = "low"
	EffortMedium  Effort = "medium"
	EffortHigh    Effort = "high"
	EffortXHigh   Effort = "xhigh"
	EffortMax     Effort = "max"
)

// Reasoning configures "thinking" models. Providers map it to the vendor's
// parameter (reasoning_effort, thinkingConfig, enable_thinking, ...).
type Reasoning struct {
	// Effort is one of the Effort constants (a vendor-specific tier such as
	// "ultra" also works); empty leaves the model default. EffortNone
	// disables thinking where possible.
	Effort Effort
	// BudgetTokens caps thinking tokens for vendors that take a budget; 0
	// leaves the default.
	BudgetTokens int
	// Exclude asks the vendor not to return reasoning text (it may still think).
	Exclude bool
}

// ChatReq is a vendor-neutral chat completion request.
type ChatReq struct {
	// Model is the model or alias to call. Required.
	Model string
	// Provider forces a provider by name and skips routing.
	Provider string
	// Messages is the conversation. System messages may appear anywhere;
	// providers that need one system prompt join them.
	Messages []Message
	Tools    []Tool
	// ToolChoice constrains tool use.
	ToolChoice ToolChoice
	// ResponseFormat asks for JSON output.
	ResponseFormat *ResponseFormat
	// MaxTokens caps output tokens; 0 leaves the vendor default.
	MaxTokens int
	// Temperature, TopP and Seed are left to the vendor default when nil; use [Ptr].
	Temperature *float64
	TopP        *float64
	Seed        *int64
	// Stop lists stop sequences.
	Stop []string
	// Reasoning configures thinking models.
	Reasoning *Reasoning
	// User is an opaque end-user id for vendor abuse monitoring.
	User string
	// Extra is merged into the vendor request body as-is, for parameters this
	// library does not model ({"enable_search": true}). Keys win over modelled fields.
	Extra map[string]any
	// Header adds HTTP headers to this call only.
	Header http.Header
}

// FinishReason says why generation stopped.
type FinishReason string

// Finish reasons.
const (
	FinishStop          FinishReason = "stop"
	FinishLength        FinishReason = "length"
	FinishToolCalls     FinishReason = "tool_calls"
	FinishContentFilter FinishReason = "content_filter"
	FinishOther         FinishReason = "other"
)

// Usage is token usage, normalised across vendors.
type Usage struct {
	InputTokens  int64
	OutputTokens int64
	// CachedInputTokens is the part of InputTokens served from a prompt cache.
	CachedInputTokens int64
	// ReasoningTokens is the part of OutputTokens spent on thinking.
	ReasoningTokens int64
	TotalTokens     int64
}

// Add returns u + o.
func (u Usage) Add(o Usage) Usage {
	return Usage{
		InputTokens:       u.InputTokens + o.InputTokens,
		OutputTokens:      u.OutputTokens + o.OutputTokens,
		CachedInputTokens: u.CachedInputTokens + o.CachedInputTokens,
		ReasoningTokens:   u.ReasoningTokens + o.ReasoningTokens,
		TotalTokens:       u.TotalTokens + o.TotalTokens,
	}
}

// ChatResp is a complete chat response.
type ChatResp struct {
	ID       string
	Model    string
	Provider string
	// Message is the assistant message: text, reasoning and tool calls.
	Message      Message
	FinishReason FinishReason
	// RawFinishReason is the vendor's own value.
	RawFinishReason string
	Usage           Usage
	// Raw is the vendor's response body, when available.
	Raw json.RawMessage
}

// Text returns the answer text.
func (r *ChatResp) Text() string { return r.Message.Text() }

// Reasoning returns the reasoning text, when the vendor returned any.
func (r *ChatResp) Reasoning() string { return r.Message.Reasoning() }

// ToolCalls returns the requested tool calls.
func (r *ChatResp) ToolCalls() []ToolCall { return r.Message.ToolCalls }

// DecodeJSON unmarshals the answer text into v. It tolerates a surrounding
// Markdown code fence, which some models add even in JSON mode.
func (r *ChatResp) DecodeJSON(v any) error {
	text := StripCodeFence(r.Text())
	if text == "" {
		return errors.New("llm: empty response text")
	}
	if err := json.Unmarshal([]byte(text), v); err != nil {
		return fmt.Errorf("llm: decode response JSON: %w", err)
	}
	return nil
}

// StripCodeFence removes one surrounding ``` or ```json fence and trims space.
func StripCodeFence(s string) string {
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "```") {
		return s
	}
	s = strings.TrimPrefix(s, "```")
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[i+1:]
	}
	s = strings.TrimSuffix(strings.TrimSpace(s), "```")
	return strings.TrimSpace(s)
}

// Ptr returns a pointer to v, for optional request fields.
func Ptr[T any](v T) *T { return &v }

// SchemaMap converts a schema given as a map, struct or JSON bytes into a
// map, for SDKs that want map[string]any. Nil stays nil.
func SchemaMap(schema any) (map[string]any, error) {
	switch s := schema.(type) {
	case nil:
		return nil, nil
	case map[string]any:
		return s, nil
	case json.RawMessage:
		return decodeMap(s)
	case []byte:
		return decodeMap(s)
	case string:
		return decodeMap([]byte(s))
	}
	b, err := json.Marshal(schema)
	if err != nil {
		return nil, fmt.Errorf("llm: marshal schema: %w", err)
	}
	return decodeMap(b)
}

func decodeMap(b []byte) (map[string]any, error) {
	var m map[string]any
	d := json.NewDecoder(bytes.NewReader(b))
	d.UseNumber()
	if err := d.Decode(&m); err != nil {
		return nil, fmt.Errorf("llm: schema is not a JSON object: %w", err)
	}
	return m, nil
}

// validateChat checks a request before routing.
func validateChat(req *ChatReq) error {
	if strings.TrimSpace(req.Model) == "" && req.Provider == "" {
		return InvalidRequest("Model is required")
	}
	if len(req.Messages) == 0 {
		return InvalidRequest("Messages is empty")
	}
	for i, m := range req.Messages {
		switch m.Role {
		case RoleSystem, RoleUser, RoleAssistant:
		case RoleTool:
			if m.ToolCallID == "" {
				return InvalidRequest("Messages[%d]: tool message needs ToolCallID", i)
			}
		case "":
			return InvalidRequest("Messages[%d]: role is empty", i)
		default:
			// A vendor-defined role (DeepSeek's "latest_reminder"): the
			// provider accepts it or rejects it with InvalidRequest.
		}
	}
	if req.ToolChoice.Mode == "tool" && req.ToolChoice.Name == "" {
		return InvalidRequest("ToolChoice mode \"tool\" needs Name")
	}
	if rf := req.ResponseFormat; rf != nil && rf.Type == "json_schema" && rf.Schema == nil {
		return InvalidRequest("ResponseFormat json_schema needs Schema")
	}
	return nil
}

// Chat implements [Client].
func (c *client) Chat(ctx context.Context, req ChatReq) (*ChatResp, error) {
	if err := validateChat(&req); err != nil {
		return nil, err
	}
	return invoke(ctx, c, OpChat, req.Model, req.Provider, CapChat, retryAll,
		func(p Provider, model string) (*ChatResp, error) {
			r := c.portable(req, req.Model, req.Provider, p)
			r.Model = model
			resp, err := p.(ChatProvider).Chat(ctx, r)
			if err != nil {
				return nil, err
			}
			if resp.Provider == "" {
				resp.Provider = p.Name()
			}
			return resp, nil
		},
		func(r *ChatResp) Usage { return r.Usage })
}
