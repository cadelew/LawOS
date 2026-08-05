"""Correctness and validation tests for the fused Metal experiment."""

from __future__ import annotations

import unittest

import mlx.core as mx
import numpy as np

from residual_rmsnorm import (
    compiled_residual_add_rms_norm,
    fused_residual_add_rms_norm,
    reference_residual_add_rms_norm,
    unfused_residual_add_rms_norm,
)

SEED = 20260801


def to_numpy(value: mx.array) -> np.ndarray:
    mx.eval(value)
    return np.asarray(value)


class ResidualRmsNormCorrectnessTests(unittest.TestCase):
    def assert_implementation_matches_reference(
        self,
        shape: tuple[int, ...],
        dtype: np.dtype,
        case: str = "random",
    ) -> None:
        rng = np.random.default_rng(SEED + int(np.prod(shape)))
        if case == "zeros":
            x = np.zeros(shape, dtype=dtype)
            residual = np.zeros(shape, dtype=dtype)
            weight = np.ones(shape[-1], dtype=dtype)
        elif case == "constant":
            x = np.full(shape, 0.75, dtype=dtype)
            residual = np.full(shape, -0.25, dtype=dtype)
            weight = np.full(shape[-1], 1.25, dtype=dtype)
        elif case == "alternating":
            values = np.where(np.arange(np.prod(shape)) % 2 == 0, 1.0, -1.0)
            x = values.reshape(shape).astype(dtype)
            residual = (-0.25 * values).reshape(shape).astype(dtype)
            weight = np.linspace(0.5, 1.5, shape[-1], dtype=np.float32).astype(dtype)
        elif case == "tiny":
            x = np.full(shape, 1e-4, dtype=dtype)
            residual = np.full(shape, -2e-5, dtype=dtype)
            weight = np.ones(shape[-1], dtype=dtype)
        elif case == "large":
            x = np.full(shape, 1000.0, dtype=dtype)
            residual = np.full(shape, -250.0, dtype=dtype)
            weight = np.linspace(0.75, 1.25, shape[-1], dtype=np.float32).astype(dtype)
        else:
            x = rng.normal(0.0, 0.75, size=shape).astype(dtype)
            residual = rng.normal(0.0, 0.25, size=shape).astype(dtype)
            weight = rng.uniform(0.5, 1.5, size=shape[-1]).astype(dtype)

        expected_residual, expected_normalized = reference_residual_add_rms_norm(
            x, residual, weight
        )
        mlx_inputs = tuple(mx.array(value) for value in (x, residual, weight))
        tolerance = 2e-3 if dtype == np.float16 else 1e-5

        for implementation in (
            unfused_residual_add_rms_norm,
            compiled_residual_add_rms_norm,
            fused_residual_add_rms_norm,
        ):
            with self.subTest(
                implementation=implementation.__name__,
                shape=shape,
                dtype=np.dtype(dtype).name,
                case=case,
            ):
                actual_residual, actual_normalized = implementation(*mlx_inputs)
                np.testing.assert_allclose(
                    to_numpy(actual_residual),
                    expected_residual,
                    rtol=tolerance,
                    atol=tolerance,
                )
                np.testing.assert_allclose(
                    to_numpy(actual_normalized),
                    expected_normalized,
                    rtol=tolerance,
                    atol=tolerance,
                )

    def test_qwen_and_leading_dimension_shapes(self) -> None:
        for dtype in (np.float16, np.float32):
            for shape in ((1, 4096), (4, 4096), (128, 4096), (2, 8, 4096)):
                self.assert_implementation_matches_reference(shape, dtype)

    def test_reduction_tail_widths(self) -> None:
        for dtype in (np.float16, np.float32):
            for width in (1, 31, 32, 127, 128, 4095, 4096, 4097):
                self.assert_implementation_matches_reference((2, width), dtype)

    def test_input_patterns(self) -> None:
        for dtype in (np.float16, np.float32):
            for case in ("zeros", "constant", "alternating", "tiny", "large"):
                self.assert_implementation_matches_reference((2, 4096), dtype, case)


class ResidualRmsNormValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.x = mx.zeros((2, 8), dtype=mx.float32)
        self.residual = mx.zeros((2, 8), dtype=mx.float32)
        self.weight = mx.ones((8,), dtype=mx.float32)

    def test_rejects_mismatched_input_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            fused_residual_add_rms_norm(
                self.x, mx.zeros((1, 8), dtype=mx.float32), self.weight
            )

    def test_rejects_invalid_weight_shape(self) -> None:
        with self.assertRaisesRegex(ValueError, "weight"):
            fused_residual_add_rms_norm(
                self.x, self.residual, mx.ones((2, 8), dtype=mx.float32)
            )
        with self.assertRaisesRegex(ValueError, "weight"):
            fused_residual_add_rms_norm(
                self.x, self.residual, mx.ones((7,), dtype=mx.float32)
            )

    def test_rejects_integer_inputs(self) -> None:
        with self.assertRaisesRegex(TypeError, "float16 or float32"):
            fused_residual_add_rms_norm(
                mx.zeros((2, 8), dtype=mx.int32),
                mx.zeros((2, 8), dtype=mx.int32),
                mx.ones((8,), dtype=mx.int32),
            )

    def test_rejects_mixed_dtypes(self) -> None:
        with self.assertRaisesRegex(TypeError, "same dtype"):
            fused_residual_add_rms_norm(
                self.x,
                self.residual.astype(mx.float16),
                self.weight,
            )

    def test_rejects_empty_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "complete row"):
            fused_residual_add_rms_norm(
                mx.zeros((0, 8), dtype=mx.float32),
                mx.zeros((0, 8), dtype=mx.float32),
                self.weight,
            )
        with self.assertRaisesRegex(ValueError, "complete row"):
            fused_residual_add_rms_norm(
                mx.zeros((2, 0), dtype=mx.float32),
                mx.zeros((2, 0), dtype=mx.float32),
                mx.ones((0,), dtype=mx.float32),
            )

    def test_rejects_nonpositive_or_nonfinite_epsilon(self) -> None:
        for epsilon in (0.0, -1e-6, float("nan"), float("inf")):
            with self.subTest(epsilon=epsilon):
                with self.assertRaisesRegex(ValueError, "epsilon"):
                    fused_residual_add_rms_norm(
                        self.x, self.residual, self.weight, epsilon
                    )


if __name__ == "__main__":
    unittest.main()
