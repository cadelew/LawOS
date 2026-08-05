#!/usr/bin/env python3
"""OpenEvolve cascade evaluator backed by the paired Q4_K Metal harness."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from openevolve.evaluation_result import EvaluationResult

from autotune import validate_generated_impl
from evolve import fingerprint_impl
from optimize import Candidate, score_report


REPO = Path(__file__).resolve().parents[3]
BUILD_ROOT = REPO / "artifacts/build/q4-k-gemv/evolution/openevolve"
DEFAULT_RESULT_ROOT = REPO / "artifacts/benchmarks/q4-k-gemv/openevolve"
EVALUATOR_VERSION = 2


def _source(program_path: str | Path) -> str:
    text = Path(program_path).read_text(encoding="utf-8")
    text = text.replace("# EVOLVE-BLOCK-START\n", "")
    text = text.replace("# EVOLVE-BLOCK-END\n", "")
    return text.rstrip() + "\n"


def _failure(stage: str, error: Exception | str, score: float) -> EvaluationResult:
    message = str(error)
    return EvaluationResult(
        metrics={
            "combined_score": score,
            f"{stage}_passed": 0.0,
            "exact_match": 0.0,
            "median_speedup_percent": -1000.0,
            "bootstrap_lcb_percent": -1000.0,
            "drift_percent": 1000.0,
            "source_lines": 0.0,
        },
        artifacts={"failure_stage": stage, "stderr": message[-20_000:]},
    )


def _validate(program_path: str | Path) -> tuple[str, str]:
    source = _source(program_path)
    validate_generated_impl(source)
    return source, fingerprint_impl(source)


def evaluate_stage1(program_path: str) -> EvaluationResult:
    """Cheap static boundary. Only valid helpers reach compilation."""
    try:
        source, fingerprint = _validate(program_path)
    except (OSError, ValueError) as error:
        return _failure("static", error, -1000.0)
    return EvaluationResult(
        metrics={
            "combined_score": 1.0,
            "static_passed": 1.0,
            "exact_match": 1.0,
            "source_lines": float(len(source.splitlines())),
            "median_speedup_percent": 0.0,
            "bootstrap_lcb_percent": 0.0,
            "drift_percent": 0.0,
        },
        artifacts={"fingerprint": fingerprint, "static_validation": "passed"},
    )


def evaluate_stage2(program_path: str) -> EvaluationResult:
    """Compile, verify exact tokens, and run the short paired smoke benchmark."""
    return _benchmark(program_path, stage="smoke", warmups=1, pairs=4)


def evaluate_stage3(program_path: str) -> EvaluationResult:
    """Confirm only candidates whose smoke reward is nonnegative."""
    return _benchmark(program_path, stage="confirm", warmups=2, pairs=10)


def evaluate(program_path: str) -> EvaluationResult:
    """Direct-evaluation fallback; normal configuration uses the cascade."""
    static = evaluate_stage1(program_path)
    if static.metrics["combined_score"] < 0.5:
        return static
    return evaluate_stage2(program_path)


def _setting(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _result_root() -> Path:
    return Path(os.environ.get("LAWOS_Q4_RESULT_ROOT", str(DEFAULT_RESULT_ROOT))).resolve()


def _cache_key(source: str, stage: str, warmups: int, pairs: int, model: Path) -> str:
    stat = model.stat()
    payload = {
        "evaluator_version": EVALUATOR_VERSION,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "stage": stage,
        "warmups": warmups,
        "pairs": pairs,
        "prompt_tokens": _setting("LAWOS_Q4_PROMPT_TOKENS", 64),
        "decode_tokens": _setting("LAWOS_Q4_DECODE_TOKENS", 16),
        "verification_tokens": _setting("LAWOS_Q4_VERIFICATION_TOKENS", 8),
        "model": str(model),
        "model_size": stat.st_size,
        "model_mtime_ns": stat.st_mtime_ns,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


@contextmanager
def _evaluation_lock() -> Iterator[None]:
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = BUILD_ROOT / "evaluation.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _load_cached(path: Path) -> EvaluationResult | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return EvaluationResult(metrics=payload["metrics"], artifacts=payload["artifacts"])


def _save_cached(path: Path, result: EvaluationResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metrics": result.metrics, "artifacts": result.artifacts}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _benchmark(
    program_path: str,
    *,
    stage: str,
    warmups: int,
    pairs: int,
) -> EvaluationResult:
    try:
        source, fingerprint = _validate(program_path)
        model = Path(os.environ["LAWOS_Q4_MODEL"]).expanduser().resolve()
        if not model.is_file():
            raise FileNotFoundError(f"benchmark model not found: {model}")
    except (KeyError, OSError, ValueError) as error:
        return _failure(stage, error, -1000.0)

    cache_key = _cache_key(source, stage, warmups, pairs, model)
    cache_path = _result_root() / "cache" / f"{fingerprint}-{cache_key}.json"
    with _evaluation_lock():
        cached = _load_cached(cache_path)
        if cached is not None:
            cached.artifacts["cache"] = "hit"
            return cached
        result = _run_benchmark(source, fingerprint, model, stage, warmups, pairs)
        # Build/runtime failures can be environmental (for example Metal access
        # in a restricted runner), so only cache a completed exact-token result.
        if result.metrics.get("exact_match") == 1.0:
            _save_cached(cache_path, result)
        return result


def _run_benchmark(
    source: str,
    fingerprint: str,
    model: Path,
    stage: str,
    warmups: int,
    pairs: int,
) -> EvaluationResult:
    candidate_dir = BUILD_ROOT / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    name = f"oe_{fingerprint}"
    impl_path = candidate_dir / f"{fingerprint}.metal"
    impl_path.write_text(source, encoding="utf-8")
    digest = hashlib.sha256(source.encode()).hexdigest()
    spec_path = candidate_dir / f"{fingerprint}.{stage}.json"
    spec = {
        "name": name,
        "q4_rows_per_simdgroup": 4,
        "q4_simdgroups_per_threadgroup": 1,
        "kernel_patch": "generated",
        "metal_impl_path": str(impl_path),
        "metal_impl_sha256": digest,
    }
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    run_name = f"openevolve-{stage}-{fingerprint[:10]}"
    report_path = (
        REPO
        / "artifacts/benchmarks/q4-k-gemv"
        / f"paired-{run_name}-{name}.json"
    )
    command = [
        sys.executable,
        str(REPO / "experiments/kernels/q4_k_gemv/autotune.py"),
        "--model",
        str(model),
        "--paired-generated-candidate-spec",
        str(spec_path),
        "--prompt-tokens",
        str(_setting("LAWOS_Q4_PROMPT_TOKENS", 64)),
        "--decode-tokens",
        str(_setting("LAWOS_Q4_DECODE_TOKENS", 16)),
        "--warmups",
        str(warmups),
        "--pairs",
        str(pairs),
        "--verification-tokens",
        str(_setting("LAWOS_Q4_VERIFICATION_TOKENS", 8)),
        "--run-name",
        run_name,
    ]
    if os.environ.get("LAWOS_Q4_SKIP_MODEL_HASH") == "1":
        command.append("--skip-model-hash")
    timeout = _setting("LAWOS_Q4_EVALUATION_TIMEOUT", 1800)
    try:
        completed = subprocess.run(
            command,
            cwd=REPO,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return _failure(stage, error, -100.0)
    log = (completed.stdout + "\n--- stderr ---\n" + completed.stderr)[-20_000:]
    if completed.returncode != 0:
        return _failure(stage, f"harness exited {completed.returncode}\n{log}", -100.0)
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        reward, metrics = score_report(report, Candidate(name, 4, 1, "generated"))
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return _failure(stage, error, -100.0)

    exact = bool(metrics["exact_match"])
    result_metrics: dict[str, float] = {
        "combined_score": float(reward),
        f"{stage}_passed": 1.0 if exact else 0.0,
        "exact_match": 1.0 if exact else 0.0,
        f"{stage}_reward": float(reward),
        "median_speedup_percent": float(metrics.get("overall_median_speedup_percent", -1000)),
        "bootstrap_lcb_percent": float(metrics.get("bootstrap_median_lcb_percent", -1000)),
        "drift_percent": float(metrics.get("max_abs_drift_percent", 1000)),
        "source_lines": float(len(source.splitlines())),
    }
    artifacts: dict[str, str | bytes] = {
        "fingerprint": fingerprint,
        "report_path": str(report_path),
        "benchmark_summary": json.dumps(metrics, indent=2, sort_keys=True),
        "harness_log": log,
        "cache": "miss",
    }
    return EvaluationResult(metrics=result_metrics, artifacts=artifacts)
