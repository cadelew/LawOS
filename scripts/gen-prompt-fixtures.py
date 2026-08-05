#!/usr/bin/env python3
"""Generate golden prompt fixtures from the pinned Qwen3 chat template.

The template embedded in `tokenizer_config.json` is the executable
specification. Model cards describe it in prose and the prose is not reliable —
notably, the non-thinking branch emits an *empty* `<think>\\n\\n</think>` block
rather than omitting the markers, which no summary mentions.

Jinja renders it here so `lawprompt` has bytes to match. Using jinja2 directly
rather than `transformers.apply_chat_template` keeps the dependency small; the
template is the same object either way.

Usage:
    ./.venv/bin/python scripts/gen-prompt-fixtures.py
"""

import json
import pathlib

from jinja2 import Environment

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOKENIZER_CONFIG = ROOT / "artifacts/tokenizer/qwen3-8b/tokenizer_config.json"
CASES = ROOT / "crates/lawprompt/tests/fixtures/cases.json"
EXPECTED = ROOT / "crates/lawprompt/tests/fixtures/expected.json"


def make_env() -> Environment:
    # `keep_trailing_newline` and the whitespace flags must match what
    # transformers uses, or the rendered bytes drift by a newline.
    env = Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
    return env


def main() -> None:
    config = json.loads(TOKENIZER_CONFIG.read_text(encoding="utf-8"))
    template = make_env().from_string(config["chat_template"])
    cases = json.loads(CASES.read_text(encoding="utf-8"))

    out = []
    for case in cases:
        rendered = template.render(
            messages=case["messages"],
            add_generation_prompt=case.get("add_generation_prompt", True),
            # Passing this explicitly matters. The template branches on
            # `enable_thinking is defined and enable_thinking is false`, so
            # omitting the argument and passing False are different prompts.
            enable_thinking=case.get("enable_thinking", False),
        )
        out.append({"name": case["name"], "rendered": rendered})

    EXPECTED.write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(out)} fixtures to {EXPECTED.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
