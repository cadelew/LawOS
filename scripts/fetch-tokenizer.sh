#!/usr/bin/env bash
# Fetch the pinned Qwen3-8B tokenizer artifacts.
#
# The revision below is an immutable commit, not a branch. That is the entire
# point: `main` moves, and a tokenizer change silently invalidates every prompt,
# cache, benchmark, and trained adapter downstream of it. Pinning makes such a
# change a deliberate migration instead of a surprise.
set -euo pipefail

REV="b968826d9c46dd6066d109eabc6255188de91218"
REPO="Qwen/Qwen3-8B"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/artifacts/tokenizer/qwen3-8b"

mkdir -p "$DIR/upstream"
for f in tokenizer.json tokenizer_config.json config.json generation_config.json; do
  echo "fetching $f"
  curl -sfL --max-time 120 -o "$DIR/$f" \
    "https://huggingface.co/$REPO/resolve/$REV/$f"
done

echo "$REPO" > "$DIR/upstream/repository.txt"
echo "$REV"  > "$DIR/upstream/immutable_revision.txt"

echo
echo "sha256:"
shasum -a 256 "$DIR"/*.json
