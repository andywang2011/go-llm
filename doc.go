// Package llm is one client for many large-language-model vendors.
//
// Application code talks to a single [Client] and names a model; the client
// routes the call to the [Provider] that serves that model and translates the
// vendor-neutral request ([ChatReq], [EmbedReq], [ImageReq], [SpeechReq],
// [TranscribeReq], [BatchCreateReq], [FileUploadReq]) into that vendor's API.
//
//	c, err := llm.New(llm.Config{
//		Providers: []llm.Provider{openaiProvider, geminiProvider, qwenProvider},
//		Routes: []llm.Route{
//			{Pattern: "gpt-*", Provider: "openai"},
//			{Pattern: "gemini-*", Provider: "gemini"},
//			{Pattern: "qwen-*", Provider: "qwen"},
//		},
//		Aliases: map[string]string{"fast": "qwen-plus"},
//	})
//	resp, err := c.Chat(ctx, llm.ChatReq{Model: "fast", Messages: []llm.Message{llm.User("hi")}})
//
// # Layers
//
// This root module has no third-party dependency. It holds the shared types,
// the [Client] (routing, retries, observation) and the [Provider] capability
// interfaces. Each vendor lives in its own nested module, so an application
// only downloads the SDKs it uses:
//
//   - github.com/andywang2011/go-llm/openai: OpenAI, on the official openai-go SDK.
//   - github.com/andywang2011/go-llm/openaicompat: the shared OpenAI-protocol
//     engine behind openai, qwen, deepseek and doubao; with a dialect it also
//     serves any other OpenAI-compatible endpoint (Moonshot, vLLM, gateways).
//   - github.com/andywang2011/go-llm/gemini: the official google.golang.org/genai SDK.
//   - github.com/andywang2011/go-llm/qwen: Alibaba DashScope (OpenAI-compatible
//     mode plus the native image, speech and recognition APIs).
//   - github.com/andywang2011/go-llm/deepseek: DeepSeek chat.
//
// The llmtest sub-package is an in-memory provider for application tests.
//
// # Routing
//
// [Config.Aliases] is applied first, so business code can name a logical model
// ("summary", "pdf-parse") that operations remaps without a code change. The
// resolved name is then matched against [Config.Routes]: an exact pattern wins,
// then the wildcard pattern with the longest literal text, then
// [Config.Default]. A request may bypass routing by setting its Provider field.
//
// # Capabilities
//
// A provider implements only the capability interfaces it supports
// ([ChatProvider], [EmbedProvider], [ImageProvider], [ImageTaskProvider],
// [SpeechProvider], [TranscribeProvider], [BatchProvider], [FileProvider]). Calling a capability the routed provider
// lacks returns an error matching [ErrUnsupported]; [Client.Supports] reports it
// up front.
//
// # Structured output
//
// [ChatJSON] asks for JSON matching a Go type and decodes it: the schema comes
// from [SchemaFor] (json, desc and enum struct tags), [SchemaSetEnum] narrows
// values known only at run time, and [JSONObject] is plain JSON mode.
// Providers for vendors without JSON Schema support fall back to JSON mode
// with the schema in a system message ([SchemaInstruction]).
//
// # Gateways
//
// Every provider module accepts a BaseURL and a [HeaderFunc], so a call can go
// to the vendor directly or through an AI gateway that routes on a header.
// [HigressHeaders] is the preset for the Higress AI gateway.
//
// # Design constraints
//
//   - Configuration is injected. The library never reads environment variables,
//     files or flags, never calls log.Fatal and keeps no package-level state.
//     Provider modules pass every SDK setting explicitly so the SDKs' own
//     environment fallbacks are never reached.
//   - Every call takes a context.Context; streaming and batch results are
//     iterators that release their connection when the loop ends early.
//   - Retries happen once, in [Client], never also inside an SDK. Calls that
//     create remote state (batches, uploads, images) retry only on 429.
//   - Prompts and completions are never logged. Config and provider String
//     methods redact credentials.
//   - The library owns no queue or database: callers store batch and task ids
//     and poll on their own schedule.
package llm
