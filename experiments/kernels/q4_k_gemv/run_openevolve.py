#!/usr/bin/env python3
"""Run OpenEvolve + Codex CLI against the verified Q4_K Metal evaluator."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from openevolve.config import Config, load_config
from openevolve.controller import OpenEvolve

from evolve import extract_seed_impl
from openevolve_codex import init_codex_cli_client, init_fixture_client


DEFAULT_CONFIG = Path("experiments/kernels/q4_k_gemv/openevolve.yaml")
DEFAULT_OUTPUT = Path("artifacts/benchmarks/q4-k-gemv/openevolve")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="GGUF model to benchmark")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--codex-model", help="Codex model override; omit to use CLI default")
    parser.add_argument("--target-score", type=float, default=3.0)
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--decode-tokens", type=int, default=16)
    parser.add_argument("--verification-tokens", type=int, default=8)
    parser.add_argument("--evaluation-timeout", type=int, default=1800)
    parser.add_argument("--skip-model-hash", action="store_true")
    parser.add_argument(
        "--fixture-generator",
        action="store_true",
        help="use one deterministic offline mutation instead of Codex",
    )
    parser.add_argument(
        "--allow-api-auth",
        action="store_true",
        help="allow Codex CLI API-key authentication instead of requiring ChatGPT auth",
    )
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args()


def resolve(repo: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo / path).resolve()


def codex_auth_status(binary: str = "codex") -> tuple[bool, str]:
    resolved = shutil.which(binary)
    if resolved is None:
        return False, f"Codex CLI not found: {binary}"
    environment = dict(os.environ)
    environment.pop("OPENAI_API_KEY", None)
    environment.pop("CODEX_API_KEY", None)
    completed = subprocess.run(
        [resolved, "login", "status"],
        text=True,
        capture_output=True,
        check=False,
        env=environment,
    )
    detail = (completed.stdout + "\n" + completed.stderr).strip()
    return completed.returncode == 0, detail


def configure_provider(config: Config, fixture: bool, codex_model: str | None) -> None:
    factory = init_fixture_client if fixture else init_codex_cli_client
    seen: set[int] = set()
    for model in config.llm.models + config.llm.evaluator_models:
        if id(model) in seen:
            continue
        seen.add(id(model))
        model.init_client = factory
        model.provider = "fixture" if fixture else "codex_cli"
        if codex_model:
            model.name = codex_model


def prepare_seed(repo: Path, output: Path) -> Path:
    source = extract_seed_impl(repo)
    seed_path = output / "seed" / "q4_k_generated_helper.metal"
    seed_path.parent.mkdir(parents=True, exist_ok=True)
    seed_path.write_text(
        "# EVOLVE-BLOCK-START\n" + source.rstrip() + "\n# EVOLVE-BLOCK-END\n",
        encoding="utf-8",
    )
    return seed_path


def configure_environment(args: argparse.Namespace, model: Path, output: Path) -> None:
    os.environ["LAWOS_Q4_MODEL"] = str(model)
    os.environ["LAWOS_Q4_RESULT_ROOT"] = str(output)
    os.environ["LAWOS_Q4_PROMPT_TOKENS"] = str(args.prompt_tokens)
    os.environ["LAWOS_Q4_DECODE_TOKENS"] = str(args.decode_tokens)
    os.environ["LAWOS_Q4_VERIFICATION_TOKENS"] = str(args.verification_tokens)
    os.environ["LAWOS_Q4_EVALUATION_TIMEOUT"] = str(args.evaluation_timeout)
    if args.skip_model_hash:
        os.environ["LAWOS_Q4_SKIP_MODEL_HASH"] = "1"
    else:
        os.environ.pop("LAWOS_Q4_SKIP_MODEL_HASH", None)


async def run(args: argparse.Namespace) -> int:
    repo = Path(__file__).resolve().parents[3]
    model = resolve(repo, args.model)
    config_path = resolve(repo, args.config)
    output = resolve(repo, args.output)
    if not model.is_file():
        raise FileNotFoundError(f"benchmark model not found: {model}")
    if not config_path.is_file():
        raise FileNotFoundError(f"OpenEvolve config not found: {config_path}")
    if args.iterations < 1:
        raise ValueError("iterations must be positive")

    config = load_config(config_path)
    configure_provider(config, args.fixture_generator, args.codex_model)
    config.max_iterations = args.iterations
    config.database.in_memory = False
    config.database.db_path = str(output / "database")
    config.database.artifacts_base_path = str(output / "database/artifacts")
    config.log_dir = str(output / "logs")
    configure_environment(args, model, output)
    seed = prepare_seed(repo, output)
    evaluator = repo / "experiments/kernels/q4_k_gemv/openevolve_evaluator.py"
    checkpoint = resolve(repo, args.checkpoint) if args.checkpoint else None

    print(f"controller: OpenEvolve 0.3.2")
    print(f"generator:  {'offline fixture' if args.fixture_generator else 'Codex CLI'}")
    print(f"model:      {model}")
    print(f"seed:       {seed}")
    print(f"evaluator:  {evaluator}")
    print(f"output:     {output}")
    print(f"iterations: {args.iterations}")
    if args.plan_only:
        return 0

    if not args.fixture_generator:
        logged_in, status = codex_auth_status(os.environ.get("LAWOS_CODEX_BIN", "codex"))
        if not logged_in:
            raise RuntimeError(f"Codex authentication check failed:\n{status}")
        if "ChatGPT" not in status and not args.allow_api_auth:
            raise RuntimeError(
                "Codex is not authenticated with ChatGPT. Run `codex login`, or pass "
                "--allow-api-auth if API-key billing is intentional.\n" + status
            )
        print("codex auth: " + status.splitlines()[0])

    output.mkdir(parents=True, exist_ok=True)
    controller = OpenEvolve(
        initial_program_path=str(seed),
        evaluation_file=str(evaluator),
        config=config,
        output_dir=str(output),
    )
    best = await controller.run(
        iterations=args.iterations,
        target_score=args.target_score,
        checkpoint_path=str(checkpoint) if checkpoint else None,
    )
    if best is None:
        print("OpenEvolve completed without a best program", file=sys.stderr)
        return 1
    best_path = output / "best.metal"
    best_path.write_text(best.code.rstrip() + "\n", encoding="utf-8")
    summary = {
        "program_id": best.id,
        "iteration_found": best.iteration_found,
        "metrics": best.metrics,
        "best_path": str(best_path),
    }
    summary_path = output / "best.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"best score: {float(best.metrics.get('combined_score', 0.0)):+.3f}")
    print(f"best source: {best_path}")
    print(f"best summary: {summary_path}")
    return 0


def main() -> int:
    try:
        return asyncio.run(run(parse_args()))
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
