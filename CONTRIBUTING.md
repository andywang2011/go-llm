# Contributing to go-llm

Thanks for helping improve this library.

## Before you start

- Open an issue first for anything larger than a small fix.
- Security problems must **not** go through public issues; see [SECURITY.md](SECURITY.md).
- This repository is English-only for code, comments, docs and commit messages
  (Chinese sequence diagrams may live in `docs/*.puml` only).

## Development

```bash
go build ./...
go vet ./...
go test -race -count=1 ./...
python3 scripts/check_no_han.py
python3 scripts/check_readme_headings.py
```

## Pull request checklist

- [ ] Tests cover the change.
- [ ] Exported identifiers and struct fields have English godoc.
- [ ] Behaviour or API changes are recorded in `CHANGELOG.md` under *Unreleased*.
- [ ] No secrets in code, tests or logs.
