#!/usr/bin/env bash
# Fetch and verify the official Qwen3 4B/8B GGUF feasibility matrix.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/artifacts/models/tournament"
mkdir -p "$DEST"

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

fetch_one() {
  local key="$1"
  local repo revision file bytes sha256
  case "$key" in
    4b-q4_k_m)
      repo="Qwen/Qwen3-4B-GGUF"; revision="bc640142c66e1fdd12af0bd68f40445458f3869b"
      file="Qwen3-4B-Q4_K_M.gguf"; bytes=2497280256; sha256="7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5" ;;
    4b-q5_k_m)
      repo="Qwen/Qwen3-4B-GGUF"; revision="bc640142c66e1fdd12af0bd68f40445458f3869b"
      file="Qwen3-4B-Q5_K_M.gguf"; bytes=2889513184; sha256="aca596860e8cb40af6539e3f2ea40df305f42515deac56d49c08d39a02e6533f" ;;
    4b-q6_k)
      repo="Qwen/Qwen3-4B-GGUF"; revision="bc640142c66e1fdd12af0bd68f40445458f3869b"
      file="Qwen3-4B-Q6_K.gguf"; bytes=3306260704; sha256="8a08533841623c2a689763b9318d8e27b3e052ad5b38015d4be4c04fa96f68a3" ;;
    8b-q4_k_m)
      repo="Qwen/Qwen3-8B-GGUF"; revision="7c41481f57cb95916b40956ab2f0b139b296d974"
      file="Qwen3-8B-Q4_K_M.gguf"; bytes=5027783488; sha256="d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785" ;;
    8b-q5_k_m)
      repo="Qwen/Qwen3-8B-GGUF"; revision="7c41481f57cb95916b40956ab2f0b139b296d974"
      file="Qwen3-8B-Q5_K_M.gguf"; bytes=5851112224; sha256="068bae163faa96ad48032daf4e071a6a28fe67d8dcc95367609c2ff165e52738" ;;
    8b-q6_k)
      repo="Qwen/Qwen3-8B-GGUF"; revision="7c41481f57cb95916b40956ab2f0b139b296d974"
      file="Qwen3-8B-Q6_K.gguf"; bytes=6725899040; sha256="cb042ccd76795a8830d6be6bd4165245847cc68e41797b13bd61aed4c2cfbce6" ;;
    *)
      echo "unknown candidate: $key" >&2
      echo "valid: 4b-q4_k_m 4b-q5_k_m 4b-q6_k 8b-q4_k_m 8b-q5_k_m 8b-q6_k" >&2
      exit 2 ;;
  esac

  local path="$DEST/$file"
  if [ -f "$path" ] && [ "$(wc -c <"$path" | tr -d ' ')" -eq "$bytes" ] \
      && [ "$(sha256_file "$path")" = "$sha256" ]; then
    echo "verified: $path"
    return
  fi
  if [ "$key" = "8b-q4_k_m" ]; then
    local legacy="$ROOT/artifacts/models/qwen3-8b-q4_k_m.gguf"
    if [ -f "$legacy" ] && [ "$(wc -c <"$legacy" | tr -d ' ')" -eq "$bytes" ] \
        && [ "$(sha256_file "$legacy")" = "$sha256" ]; then
      ln "$legacy" "$path" 2>/dev/null || cp "$legacy" "$path"
      echo "reused verified existing artifact: $path"
      return
    fi
  fi
  echo "fetching $key ($((bytes / 1024 / 1024)) MiB)"
  curl -fL --retry 20 --retry-delay 2 --retry-all-errors \
    --connect-timeout 30 --max-time 10800 -C - -o "$path" \
    "https://huggingface.co/$repo/resolve/$revision/$file"
  [ "$(wc -c <"$path" | tr -d ' ')" -eq "$bytes" ] || { echo "byte-count mismatch: $path" >&2; exit 1; }
  [ "$(sha256_file "$path")" = "$sha256" ] || { echo "SHA-256 mismatch: $path" >&2; exit 1; }
  echo "verified: $path"
}

if [ "$#" -eq 0 ]; then
  set -- 4b-q4_k_m 4b-q5_k_m 4b-q6_k 8b-q4_k_m 8b-q5_k_m 8b-q6_k
fi
for candidate in "$@"; do
  fetch_one "$candidate"
done
