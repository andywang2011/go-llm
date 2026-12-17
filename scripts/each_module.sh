#!/usr/bin/env bash
# Runs a command in every module of this repository (the root library, the
# provider modules and the examples), inside a temporary Go workspace so that
# the nested modules build against the code in this checkout rather than the
# published versions.
#
#   scripts/each_module.sh go vet ./...
#   scripts/each_module.sh go test -race -count=1 ./...
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
modules=(. openaicompat openai gemini qwen deepseek claude doubao examples)
pathof() { if [ "$1" = . ]; then echo "$root"; else echo "$root/$1"; fi; }
dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT
{
  echo "go $(go mod edit -json "$root/go.mod" | python3 -c 'import json,sys; print(json.load(sys.stdin)["Go"])')"
  echo "use ("
  for m in "${modules[@]}"; do echo "	$(pathof "$m")"; done
  echo ")"
  # Nested modules require sibling versions that may not be tagged yet.
  echo "replace ("
  for m in "${modules[@]}"; do
    [ "$m" = examples ] && continue
    path="github.com/andywang2011/go-llm"
    [ "$m" != . ] && path="$path/$m"
    v="$(sed -n "s#^[[:space:]]*$path \(v[^ ]*\).*#\1#p" "$root"/*/go.mod | head -1)"
    [ -n "$v" ] && echo "	$path $v => $(pathof "$m")"
  done
  echo ")"
} >"$dir/go.work"
status=0
for m in "${modules[@]}"; do
  echo "== $m: $*"
  (cd "$(pathof "$m")" && GOWORK="$dir/go.work" "$@") || status=1
done
exit $status
