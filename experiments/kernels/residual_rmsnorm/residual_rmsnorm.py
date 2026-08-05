"""Residual-add plus RMSNorm references and a fused MLX Metal kernel.

This module is deliberately standalone research code.  It does not participate
in the Rust workspace or the llama.cpp worker.  Its useful contract is that it
returns both the updated residual stream and the normalized tensor; returning
only the latter would make the benchmark omit data that a transformer layer
still needs.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

QWEN3_HIDDEN_SIZE = 4096
QWEN3_RMS_NORM_EPSILON = 1e-6
THREADGROUP_SIZE = 256


_FUSED_SOURCE = r"""
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint width = weight_shape[0];
    uint base = row * width;

    float local_sum_squares = 0.0f;
    for (uint column = lane; column < width; column += threads_per_threadgroup.x) {
        uint index = base + column;
        float value = static_cast<float>(x[index])
                    + static_cast<float>(residual[index]);
        residual_out[index] = static_cast<T>(value);
        local_sum_squares += value * value;
    }

    float subgroup_sum = simd_sum(local_sum_squares);
    threadgroup float subgroup_sums[32];
    threadgroup float inverse_rms;

    if (thread_index_in_simdgroup == 0) {
        subgroup_sums[simdgroup_index_in_threadgroup] = subgroup_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup_index_in_threadgroup == 0) {
        float value = lane < simdgroups_per_threadgroup
            ? subgroup_sums[lane]
            : 0.0f;
        float total = simd_sum(value);
        if (lane == 0) {
            inverse_rms = metal::rsqrt(
                total / static_cast<float>(width) + epsilon[0]
            );
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint column = lane; column < width; column += threads_per_threadgroup.x) {
        uint index = base + column;
        float value = static_cast<float>(residual_out[index]);
        float scale = static_cast<float>(weight[column]);
        normalized[index] = static_cast<T>(value * inverse_rms * scale);
    }
"""


_FUSED_KERNEL = mx.fast.metal_kernel(
    name="lawos_fused_residual_rms_norm",
    input_names=["x", "residual", "weight", "epsilon"],
    output_names=["residual_out", "normalized"],
    source=_FUSED_SOURCE,
    ensure_row_contiguous=True,
)


def _validate_epsilon(epsilon: float) -> float:
    value = float(epsilon)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("epsilon must be finite and greater than zero")
    return value


def _validate_numpy_inputs(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    epsilon: float,
) -> float:
    if not all(isinstance(value, np.ndarray) for value in (x, residual, weight)):
        raise TypeError("the NumPy reference requires numpy.ndarray inputs")
    if x.shape != residual.shape:
        raise ValueError("x and residual must have identical shapes")
    if x.ndim == 0:
        raise ValueError("x and residual must have at least one dimension")
    if x.size == 0 or x.shape[-1] == 0:
        raise ValueError("x and residual must contain at least one complete row")
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must be one-dimensional and match the hidden width")
    if x.dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise TypeError("x must have float16 or float32 dtype")
    if residual.dtype != x.dtype or weight.dtype != x.dtype:
        raise TypeError("x, residual, and weight must have the same dtype")
    return _validate_epsilon(epsilon)


def _validate_mlx_inputs(
    x: mx.array,
    residual: mx.array,
    weight: mx.array,
    epsilon: float,
) -> float:
    if not all(isinstance(value, mx.array) for value in (x, residual, weight)):
        raise TypeError("the MLX implementations require mlx.core.array inputs")
    if tuple(x.shape) != tuple(residual.shape):
        raise ValueError("x and residual must have identical shapes")
    if x.ndim == 0:
        raise ValueError("x and residual must have at least one dimension")
    if x.size == 0 or x.shape[-1] == 0:
        raise ValueError("x and residual must contain at least one complete row")
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must be one-dimensional and match the hidden width")
    if x.dtype not in (mx.float16, mx.float32):
        raise TypeError("x must have float16 or float32 dtype")
    if residual.dtype != x.dtype or weight.dtype != x.dtype:
        raise TypeError("x, residual, and weight must have the same dtype")
    return _validate_epsilon(epsilon)


def reference_residual_add_rms_norm(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    epsilon: float = QWEN3_RMS_NORM_EPSILON,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the operation in NumPy with float64 intermediates."""

    epsilon = _validate_numpy_inputs(x, residual, weight, epsilon)
    residual_out = x.astype(np.float64) + residual.astype(np.float64)
    mean_square = np.mean(np.square(residual_out), axis=-1, keepdims=True)
    normalized = residual_out * np.reciprocal(np.sqrt(mean_square + epsilon))
    normalized *= weight.astype(np.float64)
    return residual_out, normalized


def unfused_residual_add_rms_norm(
    x: mx.array,
    residual: mx.array,
    weight: mx.array,
    epsilon: float = QWEN3_RMS_NORM_EPSILON,
) -> tuple[mx.array, mx.array]:
    """Compose MLX addition with MLX's optimized RMSNorm primitive."""

    epsilon = _validate_mlx_inputs(x, residual, weight, epsilon)
    residual_out = x + residual
    normalized = mx.fast.rms_norm(residual_out, weight, epsilon)
    return residual_out, normalized


@lru_cache(maxsize=8)
def _compiled_implementation(epsilon: float) -> Any:
    """Cache one compiled graph for each requested epsilon."""

    def implementation(
        x: mx.array,
        residual: mx.array,
        weight: mx.array,
    ) -> tuple[mx.array, mx.array]:
        residual_out = x + residual
        normalized = mx.fast.rms_norm(residual_out, weight, epsilon)
        return residual_out, normalized

    return mx.compile(implementation)


def compiled_residual_add_rms_norm(
    x: mx.array,
    residual: mx.array,
    weight: mx.array,
    epsilon: float = QWEN3_RMS_NORM_EPSILON,
) -> tuple[mx.array, mx.array]:
    """Run the composed MLX baseline inside an ``mx.compile`` graph."""

    epsilon = _validate_mlx_inputs(x, residual, weight, epsilon)
    return _compiled_implementation(epsilon)(x, residual, weight)


def fused_residual_add_rms_norm(
    x: mx.array,
    residual: mx.array,
    weight: mx.array,
    epsilon: float = QWEN3_RMS_NORM_EPSILON,
) -> tuple[mx.array, mx.array]:
    """Run a fused residual-add plus RMSNorm Metal kernel.

    The kernel uses one 256-thread threadgroup per logical row. Reduction and
    multiplication use float32 even when storage is float16. Inputs may have any
    number of leading dimensions; only the final hidden dimension is reduced.
    """

    epsilon = _validate_mlx_inputs(x, residual, weight, epsilon)
    width = x.shape[-1]
    rows = x.size // width
    epsilon_array = mx.array([epsilon], dtype=mx.float32)
    outputs = _FUSED_KERNEL(
        inputs=[x, residual, weight, epsilon_array],
        template=[("T", x.dtype)],
        grid=(rows * THREADGROUP_SIZE, 1, 1),
        threadgroup=(THREADGROUP_SIZE, 1, 1),
        output_shapes=[x.shape, x.shape],
        output_dtypes=[x.dtype, x.dtype],
    )
    return outputs[0], outputs[1]


__all__ = [
    "QWEN3_HIDDEN_SIZE",
    "QWEN3_RMS_NORM_EPSILON",
    "compiled_residual_add_rms_norm",
    "fused_residual_add_rms_norm",
    "reference_residual_add_rms_norm",
    "unfused_residual_add_rms_norm",
]
