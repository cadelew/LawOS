# Fused residual add + RMSNorm

This experiment implements the first Apple Metal kernel from the LawOS roadmap.
It computes both values a transformer layer needs:

```text
residual_out = x + residual
normalized = residual_out * rsqrt(mean(residual_out²) + epsilon) * weight
```

The custom kernel is a forward-only research prototype. It is not connected to
`lawrt-mac` or llama.cpp.

## Setup

From the repository root:

```sh
./.venv/bin/python -m pip install \
  -r experiments/kernels/residual_rmsnorm/requirements.txt
```

## Correctness

```sh
./.venv/bin/python -m unittest discover \
  -s experiments/kernels/residual_rmsnorm \
  -p 'test_*.py' -v
```

The independent reference uses NumPy float64 intermediates. The MLX baselines
are an unfused add plus `mx.fast.rms_norm` and the same graph passed through
`mx.compile`.

## Benchmark

Run a short smoke benchmark:

```sh
./.venv/bin/python experiments/kernels/residual_rmsnorm/bench.py --quick
```

Run the complete shape sweep:

```sh
./.venv/bin/python experiments/kernels/residual_rmsnorm/bench.py
```

Results are written beneath the ignored
`artifacts/benchmarks/residual-rmsnorm/` directory. Timings include dispatch and
synchronization, not merely GPU execution. The reported effective bandwidth is
a documented logical traffic estimate rather than a hardware counter.

## Metal capture

The capture path must not already exist. Remove or rename an old trace before a
new capture, then run:

```sh
MTL_CAPTURE_ENABLED=1 ./.venv/bin/python \
  experiments/kernels/residual_rmsnorm/bench.py --quick --capture
```

Open `residual-rmsnorm-512x4096.gputrace` from the results directory in Xcode.
Inspect dispatch count, kernel duration, occupancy, and whether synchronization
or memory traffic dominates. A slower custom kernel is still a successful
experiment if the trace explains why.
