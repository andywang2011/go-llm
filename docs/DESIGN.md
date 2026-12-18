# go-llm design

## Goals

1. Business code names a model and calls one method; it does not know which
   vendor serves it.
2. Adding a vendor touches no existing code.
3. Every vendor feature stays reachable, even when the unified API does not
   cover it.
4. Applications download only the SDKs of the vendors they use.

## Layers

```
application
    |  llm.Client (routing, retries, observer, validation)
    |
llm.Provider + capability interfaces (ChatProvider, EmbedProvider, ...)
    |
provider modules: openai | gemini | qwen | claude | doubao | deepseek | your own
    |  (openai, qwen, doubao, deepseek share the openaicompat engine)
    |
official SDKs (openai-go, genai, anthropic-sdk-go) or plain HTTP (DashScope native)
```

The core module has no third-party dependencies. Each provider module
depends on the core and on one SDK.

## Routing

`Client` resolves a model name in this order:

1. `ChatReq.Provider` (or the same field on other requests) when set: no routing.
2. `Aliases`: a logical name ("summary") becomes a real model ("qwen-plus").
   Aliases may chain; cycles are rejected by `Config.Validate`.
3. Exact route patterns.
4. Wildcard patterns, longest literal part first (`gpt-4o-*` before `gpt-*`).
5. `Default`, or the only provider when there is one.

Batches, image tasks and files carry a `Model` (and optional `Provider`) in
their references (`BatchRef`, `TaskRef`, `FileRef`) so a later poll reaches
the same provider. Store the whole reference, not only the id.

## Capabilities

A provider implements the interfaces it supports. `Client.Supports(model,
cap)` answers before a call; an unsupported call returns `ErrUnsupported`.
Optional request fields a vendor cannot honour are either mapped to the
nearest equivalent or rejected with `ErrInvalidRequest`, never silently
dropped when they change the result (for example an HTTP file URL on OpenAI).

## Retries and errors

Retries happen in one place, `Client`, so SDK retries are disabled. The
policy depends on the operation:

| Operation | Retried on |
|---|---|
| chat, embed, get / cancel / delete / content calls, image task polls | 408, 409, 429, 5xx, network errors |
| chat stream | as chat, but only before the first event |
| image generation and submission, batch creation, file upload | 429 only (a retry after a 5xx may create a second, billed job) |
| upload from a non-seekable reader | never |

Every vendor error becomes `*llm.Error` with status, code, message, request
id and Retry-After. `errors.Is` matches the sentinels (`ErrRateLimited`,
`ErrContextTooLong`, ...) by status and code.

## Failover and switching vendors

Application code names a logical model (`smart`, `bulk`); `Config.Aliases`
maps it to a vendor model and `Config.Routes` to a provider, so moving to
another vendor is a configuration change. To survive an outage without a
deploy, `Config.Fallbacks` lists other models to try, in order, when the
primary cannot serve a call. Each fallback is routed like any model, so it
may live on any configured provider.

- Fallbacks are off unless configured, and should stay off behind an AI
  gateway that already retries and fails over: two layers multiply retries
  (3 x 3 attempts), keep separate breaker state, and make it unclear who
  switched. Let the gateway handle vendor outages and key pools, and use
  `Aliases` alone for model choice. Turn `Fallbacks` on when the application
  talks to vendors directly, and only list vendors the deployment is allowed
  to send data to, since a fallback sends the user's content to another
  company. Alert on `CallInfo.Failed`: a silent switch to a weaker model
  shows up first as worse results, not as errors. Breaker state is per
  process, not shared between instances.
- A call moves on provider-side failures after its retries: 401/402/403
  (bad key, exhausted quota), 429, 5xx and network errors. Calls that create
  state (batch, image task, file upload) move only on answers that mean
  nothing was created (429, 502, 503, 504, credentials), never on a timeout,
  so no job is created twice. A wrong request (400, content filter) never
  moves, and neither does a request that names `Provider`.
- A stream moves only before its first event.
- `Breaker` counts consecutive failures per provider; an open breaker is
  skipped at once (when a fallback exists) and retested after the cooldown.
- A fallback on another vendor does not receive `ChatReq.Extra` or
  `Message.Extra`, which carry one vendor's parameters. Prefer the shared
  fields (`Reasoning`, `Tools`, `ResponseFormat`) for anything that must survive
  a switch.
- Work that already exists at a vendor stays there. `Batch.Ref()` (and
  `File`, `ImageTask` references) names the vendor that accepted the work, and
  polling, cancelling and reading results go to it, so keep that provider
  configured until the work is collected. New batches follow the current
  configuration.
- A `Client` is immutable. To change configuration at runtime, build a new
  `Client` and swap it behind an `atomic.Pointer[llm.Client]`; in-flight calls
  finish on the old one.
- Core cannot construct providers (it has no vendor dependencies), so the
  application owns a small mapping from its configuration file to
  `openai.New`, `claude.New` and so on; `examples/35-failover` shows the shape.

## Streaming

`ChatStream` returns `iter.Seq2[*StreamEvent, error]`. Breaking out of the
loop closes the connection. `StreamAccumulator` rebuilds the full
`ChatResp` (text, reasoning, tool calls with signatures, usage) for storage.

## Batches

The unified flow is create, poll (`GetBatch` or `WaitBatch`) and stream
results (`BatchResults`). Per-item failures arrive as `BatchResult.Err`; a
loop error means reading the results failed and the whole read can be
retried.

| Vendor | Mechanism |
|---|---|
| OpenAI, Qwen | JSONL file upload + `/v1/batches`; the file is deleted if creation fails |
| Gemini | inline requests in `batchGenerateContent` (about 20 MB) |

## Embeddings

Every provider whose vendor has an embedding API implements `Embed` and
splits a large request into calls of at most `MaxEmbedInputs` inputs
(OpenAI 2048, Gemini 100, Qwen 10), joining vectors in input order and
summing usage. `llm.EmbedInChunks` gives custom providers the same
behaviour. DeepSeek has no embedding API, so its provider does not implement
`EmbedProvider`; route embedding models to another vendor. Vectors from
different models are not comparable.

## Rerank and token counting

`Rerank` orders candidate documents by relevance to a query, the second stage
after `Embed`: scores are comparable within one response only, results come
best first, and `TopN` and `ReturnDocuments` shape the reply. Today qwen
implements it (qwen3-rerank, gte-rerank-v2). `CountTokens` returns the input
tokens of a conversation without generating, for budgeting and truncation;
claude and gemini implement it. The OpenAI Chat Completions API and the
OpenAI-compatible vendors have no counting endpoint, so they return
`ErrUnsupported`.

## Structured output

`SchemaFor[T]` turns a Go type into the strict JSON Schema form (all
properties required, no additional properties, pointers nullable) so the
answer type is written once, as a struct. `ChatJSON[T]` sends it and
decodes; a truncated answer (finish reason length) is an error rather than
broken JSON. Vendors differ:

| Vendor | Mechanism |
|---|---|
| OpenAI | `response_format` json_schema, strict |
| Gemini | `responseJsonSchema` with JSON MIME type |
| Qwen | json_schema on qwen-plus / qwen-max; `JSONObjectOnly` for others |
| DeepSeek | JSON mode plus the schema in a system message (automatic) |

JSON mode guarantees syntax, not shape: validate business rules after
decoding.

## Audio

| Vendor | Speech | Transcribe |
|---|---|---|
| OpenAI | /audio/speech, any format | /audio/transcriptions, segments with whisper-1 |
| Gemini | TTS models, PCM wrapped as WAV | any audio model via generateContent |
| Qwen | native Qwen-TTS, URL downloaded | Qwen-ASR via compatible chat |
| DeepSeek | none | none |

## Gateways

`HeaderFunc` adds headers per model to every request. `HigressHeaders`
sets `X-Higress-LLM-Model` (and the provider header for native protocols), so
one OpenAI-compatible provider pointed at the gateway reaches every vendor
the gateway knows. Native protocols that the compatible API lacks (Gemini
image output, Qwen async images) use their provider module pointed at the
gateway.

## Escape hatches

1. `Extra` on requests: vendor fields merged into the body.
2. `Header` on requests: per-call headers.
3. `Raw` on responses: the vendor's original JSON.
4. `SDK()` on providers: the configured official SDK client.

## Adding a vendor

- OpenAI-compatible: `openaicompat.New` with a `Dialect` (field names for max
  tokens and reasoning). No new module. A vendor with its own extra
  endpoints (deepseek, qwen, doubao) wraps `openaicompat.Provider` in a module
  of its own; `openai` is the same engine with OpenAI's dialect.
- Otherwise: a new module `go-llm/<vendor>` with `config.go`, `client.go`
  and one file per capability, tested with `httptest.NewTLSServer` against
  the vendor's wire format.

## Roadmap

- Done in P2: Claude, Doubao, rerank, token counting, DeepSeek streaming speech.
- Open: Doubao batch inference and voice, rerank for more vendors.
- P3: video generation, realtime sessions, the OpenAI Responses API.
