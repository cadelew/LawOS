"""Reproducible benchmark and optional Metal capture for the experiment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np

from residual_rmsnorm import (
    QWEN3_HIDDEN_SIZE,
    QWEN3_RMS_NORM_EPSILON,
    compiled_residual_add_rms_norm,
    fused_residual_add_rms_norm,
    reference_residual_add_rms_norm,
    unfused_residual_add_rms_norm,
)

SEED = 20260801
WARMUPS = 25
ROUNDS = 5
SMALL_ITERATIONS = 200
LARGE_ITERATIONS = 50
ROWS = (1, 4, 16, 128, 512, 1024)
Implementation = Callable[[mx.array, mx.array, mx.array, float], tuple[mx.array, mx.array]]


def synchronize_call(
    implementation: Implementation,
    x: mx.array,
    residual: mx.array,
    weight: mx.array,
) -> tuple[mx.array, mx.array]:
    outputs = implementation(x, residual, weight, QWEN3_RMS_NORM_EPSILON)
    mx.eval(*outputs)
    mx.synchronize()
    return outputs


def percentile(values: list[float], quantile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), quantile))


def error_metrics(actual: mx.array, expected: np.ndarray) -> dict[str, float]:
    got = np.asarray(actual).astype(np.float64)
    absolute = np.abs(got - expected)
    relative = absolute / np.maximum(np.abs(expected), 1e-12)
    return {
        "max_absolute": float(np.max(absolute)),
        "max_relative": float(np.max(relative)),
    }


def time_implementation(
    implementation: Implementation,
    x: mx.array,
    residual: mx.array,
    weight: mx.array,
    warmups: int,
    rounds: int,
    iterations: int,
) -> dict[str, object]:
    started = time.perf_counter_ns()
    synchronize_call(implementation, x, residual, weight)
    cold_ms = (time.perf_counter_ns() - started) / 1e6

    for _ in range(warmups):
        synchronize_call(implementation, x, residual, weight)

    samples_ms: list[float] = []
    for _ in range(rounds):
        started = time.perf_counter_ns()
        for _ in range(iterations):
            synchronize_call(implementation, x, residual, weight)
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        samples_ms.append(elapsed_ms / iterations)

    return {
        "cold_ms": cold_ms,
        "samples_ms": samples_ms,
        "median_ms": statistics.median(samples_ms),
        "p95_ms": percentile(samples_ms, 95),
    }


def benchmark_shape(
    rows: int,
    dtype: np.dtype,
    warmups: int,
    rounds: int,
    iterations: int,
) -> dict[str, object]:
    rng = np.random.default_rng(SEED + rows)
    shape = (rows, QWEN3_HIDDEN_SIZE)
    x_np = rng.normal(0.0, 0.75, size=shape).astype(dtype)
    residual_np = rng.normal(0.0, 0.25, size=shape).astype(dtype)
    weight_np = rng.uniform(0.5, 1.5, size=QWEN3_HIDDEN_SIZE).astype(dtype)
    x, residual, weight = (mx.array(value) for value in (x_np, residual_np, weight_np))
    mx.eval(x, residual, weight)

    reference_residual, reference_normalized = reference_residual_add_rms_norm(
        x_np, residual_np, weight_np
    )
    implementations: dict[str, Implementation] = {
        "unfused": unfused_residual_add_rms_norm,
        "compiled": compiled_residual_add_rms_norm,
        "custom_fused": fused_residual_add_rms_norm,
    }
    timings = {
        name: time_implementation(
            implementation, x, residual, weight, warmups, rounds, iterations
        )
        for name, implementation in implementations.items()
    }

    fused_residual, fused_normalized = synchronize_call(
        fused_residual_add_rms_norm, x, residual, weight
    )
    fused_ms = float(timings["custom_fused"]["median_ms"])
    logical_bytes = rows * QWEN3_HIDDEN_SIZE * np.dtype(dtype).itemsize * 6

    return {
        "shape": list(shape),
        "dtype": np.dtype(dtype).name,
        "warmups": warmups,
        "rounds": rounds,
        "iterations_per_round": iterations,
        "timings": timings,
        "speedup": {
            "vs_unfused": float(timings["unfused"]["median_ms"]) / fused_ms,
            "vs_compiled": float(timings["compiled"]["median_ms"]) / fused_ms,
        },
        "custom_fused_effective_bandwidth_gb_s": logical_bytes / (fused_ms * 1e6),
        "error": {
            "residual_out": error_metrics(fused_residual, reference_residual),
            "normalized": error_metrics(fused_normalized, reference_normalized),
        },
    }


def capture_trace(output_dir: Path, dtype: np.dtype) -> Path:
    if os.environ.get("MTL_CAPTURE_ENABLED") != "1":
        raise RuntimeError("set MTL_CAPTURE_ENABLED=1 before requesting a Metal capture")

    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "residual-rmsnorm-512x4096.gputrace"
    if trace_path.exists():
        raise FileExistsError(f"capture target already exists: {trace_path}")

    rng = np.random.default_rng(SEED)
    shape = (512, QWEN3_HIDDEN_SIZE)
    arrays = (
        rng.normal(0.0, 0.75, size=shape).astype(dtype),
        rng.normal(0.0, 0.25, size=shape).astype(dtype),
        rng.uniform(0.5, 1.5, size=QWEN3_HIDDEN_SIZE).astype(dtype),
    )
    x, residual, weight = (mx.array(value) for value in arrays)
    synchronize_call(fused_residual_add_rms_norm, x, residual, weight)

    mx.metal.start_capture(str(trace_path))
    try:
        for _ in range(10):
            synchronize_call(fused_residual_add_rms_norm, x, residual, weight)
    finally:
        mx.metal.stop_capture()
    return trace_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/benchmarks/residual-rmsnorm"),
    )
    parser.add_argument("--capture", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run two shapes with reduced repetitions for a smoke check",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not mx.metal.is_available():
        raise RuntimeError("the MLX Metal backend is not available")

    rows = (1, 128) if args.quick else ROWS
    warmups = 2 if args.quick else WARMUPS
    rounds = 2 if args.quick else ROUNDS
    results = []
    for row_count in rows:
        iterations = 5 if args.quick else (
            SMALL_ITERATIONS if row_count <= 16 else LARGE_ITERATIONS
        )
        results.append(
            benchmark_shape(row_count, np.dtype(np.float16), warmups, rounds, iterations)
        )

    report: dict[str, object] = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "operation": {
            "hidden_size": QWEN3_HIDDEN_SIZE,
            "epsilon": QWEN3_RMS_NORM_EPSILON,
            "dtype": "float16",
            "logical_byte_model": (
                "6 elements per output element: read x, residual, weight, and "
                "residual_out; write residual_out and normalized. This is an "
                "effective comparison model, not measured DRAM traffic."
            ),
        },
        "environment": {
            "python": sys.version,
            "mlx": importlib.metadata.version("mlx"),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "metal": dict(mx.device_info(mx.gpu)),
        },
        "quick": args.quick,
        "results": results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / ("quick.json" if args.quick else "benchmark.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {report_path}")

    if args.capture:
        trace_path = capture_trace(args.output_dir, np.dtype(np.float16))
        print(f"wrote {trace_path}")


if __name__ == "__main__":
    main()
