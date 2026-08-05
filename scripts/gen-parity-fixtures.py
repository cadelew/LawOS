#!/usr/bin/env python3
"""Generate golden parity fixtures from the Hugging Face reference tokenizer.

The Rust implementation in `lawtoken` is what ships. This script produces the
answer key it is checked against, using the Python `tokenizers` library as the
reference. The output is committed, so the Rust test needs no Python at test
time — CI runs the comparison, not the reference.

Usage:
    ./.venv/bin/python scripts/gen-parity-fixtures.py
"""

import json
import pathlib

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOKENIZER = ROOT / "artifacts/tokenizer/qwen3-8b/tokenizer.json"
CORPUS = ROOT / "crates/lawtoken/tests/fixtures/corpus.json"
EXPECTED = ROOT / "crates/lawtoken/tests/fixtures/expected.json"


def char_to_byte_offsets(text: str, offsets) -> list[list[int]]:
    """Convert the reference's character offsets into UTF-8 byte offsets.

    These bindings report offsets as indices into a Python `str`, which counts
    characters. The Rust API reports byte indices into a UTF-8 `&str`. Those are
    the same number only while the input stays ASCII, and contract typography —
    curly quotes, em dashes, non-breaking spaces — leaves ASCII immediately.

    LawOS consumes byte offsets, so the answer key is stored in byte offsets and
    the Rust side is compared as-is rather than being asked to convert.
    """
    prefix = [0]
    for ch in text:
        prefix.append(prefix[-1] + len(ch.encode("utf-8")))
    return [[prefix[start], prefix[end]] for start, end in offsets]


def main() -> None:
    tok = Tokenizer.from_file(str(TOKENIZER))
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))

    out = []
    for case in corpus:
        # Must mirror the Rust side exactly: `.encode(text, add_special_tokens = false)`.
        # If the reference adds tokens the Rust side does not, the parity test
        # fails for a reason that has nothing to do with parity.
        encoding = tok.encode(case["text"], add_special_tokens=False)

        out.append(
            {
                "name": case["name"],
                "text": case["text"],
                "ids": encoding.ids,
                "tokens": encoding.tokens,
                "offsets": char_to_byte_offsets(case["text"], encoding.offsets),
            }
        )

    EXPECTED.write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(out)} fixtures to {EXPECTED.relative_to(ROOT)}")
    print(f"reference: tokenizers {__import__('tokenizers').__version__}")


if __name__ == "__main__":
    main()
