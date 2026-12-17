#!/usr/bin/env python3
"""Fail if any shipped file contains Han characters.

Everything published with this repository is English: source, docs, SQL, CI
config, and the AI agent context files (CLAUDE.md / AGENTS.md, .claude skills,
.cursor rules), because a consumer's agent reads them.
"""
import pathlib, re, sys

han = re.compile("[%s-%s]" % (chr(0x4E00), chr(0x9FFF)))
SKIP_PARTS = {".git"}
# Test data that is Han on purpose: multi-byte rune handling needs multi-byte runes.
ALLOW = {"safe_dial_test.go"}
SUFFIXES = {".go", ".md", ".mdc", ".yml", ".yaml", ".sql"}

bad = []
for p in pathlib.Path(".").rglob("*"):
    if p.is_dir() or any(part in SKIP_PARTS for part in p.parts):
        continue
    if p.name in ALLOW or p.suffix not in SUFFIXES:
        continue
    try:
        text = p.read_text(encoding="utf-8")
    except Exception:
        continue
    if han.search(text):
        bad.append(str(p))
if bad:
    print("Han characters in:", *bad, sep="\n  ", file=sys.stderr)
    sys.exit(1)
