# go-llm AI development context

> Single source of truth. `AGENTS.md` is a symlink to this file.
> This repository is self-contained: every rule that binds a change to it is in
> this file, in [CONTRIBUTING.md](CONTRIBUTING.md), in [doc.go](doc.go) and in
> [docs/DESIGN.md](docs/DESIGN.md).

## Scope

- Multi-module repository. Core `github.com/andywang2011/go-llm` (package `llm`, no third-party dependencies) plus provider modules `openaicompat` (the shared OpenAI-protocol engine), `openai`, `gemini`, `qwen`, `claude`, `doubao`, `deepseek`, each its own `go.mod`, and `examples` (not published).
- Consumers: applications that call several LLM vendors through one API, directly or through an AI gateway.
- `git tag` and the CHANGELOG are authoritative for versions. Tag order: core `v0.x.y` first, then `openaicompat/v0.x.y`, then `openai/`, `gemini/`, `qwen/`, `claude/`, `doubao/` and `deepseek/` (openai, qwen, doubao and deepseek require openaicompat).

## Commands

```bash
scripts/each_module.sh go vet ./...
scripts/each_module.sh go test -race -count=1 ./...
go doc .                  # query the API in preference to reading the implementation
python3 scripts/check_no_han.py && python3 scripts/check_readme_headings.py
```

## API overview

| Area | Entry point |
|---|---|
| Construction | `llm.New(Config)`; providers from `openai.New`, `openaicompat.New`, `gemini.New`, `qwen.New`, `claude.New`, `doubao.New`, `deepseek.New` |
| Routing | `Config.Routes`, `Aliases`, `Default`; `Client.Resolve`, `Supports` |
| Chat | `Chat`, `ChatStream`, `CollectStream`, `StreamAccumulator`; builders `System`, `User`, `UserParts`, `ToolResult`, `PDF`, `ImageURL`, ... |
| Embeddings | `Embed` (providers split to their per-call limit), `EmbedInChunks`, `CosineSimilarity`, `Chunk` |
| Images | `GenerateImage`, `EditImage`; async `SubmitImage`, `GetImageTask` |
| Audio | `Speech`, `Transcribe`, `AudioMIMEType` |
| Retrieval | `Rerank` (after `Embed`) |
| Tokens | `CountTokens` |
| Structured output | `ChatJSON[T]`, `SchemaFor[T]`, `SchemaSetEnum`, `JSONSchema`, `JSONObject` |
| Batches | `CreateBatch`, `GetBatch`, `CancelBatch`, `WaitBatch`, `BatchResults` |
| Files | `UploadFile`, `GetFile`, `DeleteFile`, `FileContent` |
| Errors | `*llm.Error`, sentinels `ErrRateLimited`, `ErrAuth`, ... |
| Testing | `llmtest.Fake` |

## Design constraints

- Config is injected. No viper, no environment reads (the SDKs' env fallbacks are bypassed), no `log.Fatal`, no package-level singletons.
- Retries happen once, in `llm.Client`; provider modules disable SDK retries.
- A provider implements only the capability interfaces it supports; the client returns `ErrUnsupported` for the rest.
- `HeaderFunc` headers go on every request, batch and file calls included, so gateways can route by model.
- The Observer never receives prompt or completion content.

## Rules for changing this library

- A request or response field with a closed set of values gets a named string type and exported constants next to its feature file; provider code compares against the constants, never bare literals.
- Every exported provider method that maps to one vendor endpoint ends its doc comment with `// API reference: <URL>` (only a URL that was read, never guessed); package docs list the vendor docs under "API documentation".
- File boundaries: `config.go` holds Config, defaults, validation and redaction; `client.go` holds the struct, constructor and transport helpers only; `*_iface.go` holds interfaces; each feature (`chat.go`, `stream.go`, `structured.go`, `embedding.go`, `image.go`, `audio.go`, `batch.go`, `file.go`) holds its request and response types and methods. No `types.go`. The same layout applies inside each provider module.
- New vendor: a new nested module named after the vendor, or an `openaicompat.Dialect` when the vendor is OpenAI-compatible. Add it to `scripts/each_module.sh`, dependabot and the README table.
- A new shared type or capability goes in the core first; providers follow.
- A behaviour change goes in `CHANGELOG.md`, then ask the maintainer to tag. Do not touch an application's `go.mod` and do not add a `replace`.
- The README has exactly four sections (Install / Quick start / Examples / License). `example_test.go` and `examples/` carry the compiled proof.
- Provider tests use `httptest.NewTLSServer` and must assert the wire format and error mapping. Everything shipped is English (`scripts/check_no_han.py`).

## Document index

[doc.go](doc.go) · [README.md](README.md) · [CHANGELOG.md](CHANGELOG.md) · [docs/DESIGN.md](docs/DESIGN.md) · example_test.go · [examples/](examples) · [CONTRIBUTING.md](CONTRIBUTING.md)
