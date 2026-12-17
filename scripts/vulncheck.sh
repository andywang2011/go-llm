#!/usr/bin/env bash
# Runs govulncheck in binary mode over every package of the current module.
# Source mode cannot yet type-check the Go 1.27 standard library; binary mode
# scans the dependencies actually linked into each (test) binary.
# Use scripts/each_module.sh scripts/vulncheck.sh to cover every module.
set -euo pipefail
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
for p in $(go list ./...); do
  go test -c -o "$out/$(echo "$p" | tr '/' '_').test" "$p"
done
shopt -s nullglob
bins=("$out"/*.test)
if [ "${#bins[@]}" -eq 0 ]; then
  echo "no test binaries to scan"
  exit 0
fi
for b in "${bins[@]}"; do
  govulncheck -mode=binary "$b"
done
