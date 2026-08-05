#!/usr/bin/env bash
# Fetch the exact native-kernel profiling target.
#
# The immutable Hugging Face revision, byte count, and LFS SHA-256 below were
# read from the official Qwen model API. Keeping all three here prevents a
# mutable repository update or an interrupted transfer from silently changing
# the benchmark target.
set -euo pipefail

REPO="Qwen/Qwen3-8B-GGUF"
REVISION="7c41481f57cb95916b40956ab2f0b139b296d974"
FILE="Qwen3-8B-Q4_K_M.gguf"
EXPECTED_BYTES=5027783488
EXPECTED_SHA256="d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/artifacts/models/qwen3-8b-q4_k_m.gguf"

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

verify() {
  local path="$1"
  local actual_bytes
  local actual_sha256

  [ -f "$path" ] || return 1

  actual_bytes=$(wc -c <"$path" | tr -d ' ')
  if [ "$actual_bytes" -ne "$EXPECTED_BYTES" ]; then
    echo "incomplete: $path is $actual_bytes bytes; expected $EXPECTED_BYTES" >&2
    return 1
  fi

  if [ "$(head -c 4 "$path")" != "GGUF" ]; then
    echo "invalid: $path does not begin with GGUF magic bytes" >&2
    return 1
  fi

  actual_sha256=$(sha256_file "$path")
  if [ "$actual_sha256" != "$EXPECTED_SHA256" ]; then
    echo "invalid: SHA-256 is $actual_sha256; expected $EXPECTED_SHA256" >&2
    return 1
  fi

  return 0
}

mkdir -p "$(dirname "$DEST")"

if verify "$DEST"; then
  echo "already present and verified: $DEST"
  exit 0
fi

echo "fetching $REPO/$FILE at revision $REVISION"
echo "destination: $DEST ($((EXPECTED_BYTES / 1024 / 1024)) MiB)"
curl -fL --retry 20 --retry-delay 2 --retry-all-errors \
  --connect-timeout 30 --max-time 7200 -C - -o "$DEST" \
  "https://huggingface.co/$REPO/resolve/$REVISION/$FILE"

if ! verify "$DEST"; then
  echo "verification failed; keep the partial file and rerun to resume it" >&2
  exit 1
fi

ls -lh "$DEST"
