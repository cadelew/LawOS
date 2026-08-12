#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

exec target/release/lawos-bench run \
  --manifest artifacts/benchmarks/tournament/silver-16k-8b-q4-final-manifest.json \
  --split validation \
  --candidate-id qwen3-8b-q4-k-m \
  --output artifacts/benchmarks/tournament/qwen3-8b-q4-16k-diagnostic-001
