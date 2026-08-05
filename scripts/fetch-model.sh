#!/usr/bin/env bash
# Fetch the GGUF model used by the lawrt-mac tests.
#
# Qwen3-0.6B rather than 8B: it shares the Qwen3 tokenizer, so tokenizer parity
# is equally meaningful, and it downloads in a fraction of the time.
#
# Two validations, because they catch different failures and the first one alone
# is not enough:
#
#   * `curl -f` plus the magic-byte check catches a 404, whose body would
#     otherwise be written to the output file as a 15-byte "model".
#   * The size check catches a *truncated* download. A partial GGUF still starts
#     with valid magic bytes and still loads far enough to look plausible, then
#     fails deep inside with "tensor data is not within the file bounds".
set -euo pipefail

REPO="Qwen/Qwen3-0.6B-GGUF"
FILE="Qwen3-0.6B-Q8_0.gguf"
EXPECTED_BYTES=639446688
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/artifacts/models"
DEST="$DIR/qwen3-0.6b.gguf"

mkdir -p "$DIR"

if [ -f "$DEST" ] && [ "$(wc -c <"$DEST")" -eq "$EXPECTED_BYTES" ]; then
  echo "already present and complete: $DEST"
  exit 0
fi

echo "fetching $FILE from $REPO ($((EXPECTED_BYTES / 1024 / 1024)) MB)"
# `-C -` resumes a partial file rather than restarting, which matters on a slow
# link where the first attempt may have been interrupted.
curl -fL --max-time 1800 -C - -o "$DEST" \
  "https://huggingface.co/$REPO/resolve/main/$FILE"

if [ "$(head -c 4 "$DEST")" != "GGUF" ]; then
  echo "error: $DEST is not a GGUF file (got: $(head -c 64 "$DEST"))" >&2
  rm -f "$DEST"
  exit 1
fi

actual=$(wc -c <"$DEST")
if [ "$actual" -ne "$EXPECTED_BYTES" ]; then
  echo "error: $DEST is $actual bytes, expected $EXPECTED_BYTES (truncated)" >&2
  echo "re-run this script; the transfer will resume." >&2
  exit 1
fi

ls -lh "$DEST"
