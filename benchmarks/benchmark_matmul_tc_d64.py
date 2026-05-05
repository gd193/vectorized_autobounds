"""M1 decision gate: TC matmul-only vs cuBLAS SGEMM at d_hidden=64.

If the TC kernel doesn't already beat cuBLAS here, the whole tinyNN+TC
premise is wrong at this dimension — we should stop before M2.
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import time
import numpy as np
import warp as wp
import jax
import jax.numpy as jnp

from jnp_bounds.warp_kernels.fused_neural_field_tc._matmul_tc_d64 import (
    launch_matmul_tc_d64,
    D_IN,
    D_OUT,
)


def bench_fn(fn, warmup=3, iters=20):
    for _ in range(warmup):
        r = fn()
    if hasattr(r, "block_until_ready"):
        r.block_until_ready()
    else:
        wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
    if hasattr(r, "block_until_ready"):
        r.block_until_ready()
    else:
        wp.synchronize()
    return (time.perf_counter() - t0) / iters


def run(batch_size: int):
    rng = np.random.default_rng(0)
    W_np = rng.standard_normal((D_OUT, D_IN)).astype(np.float16) * 0.1
    x_np = rng.standard_normal((D_IN, batch_size)).astype(np.float32) * 0.1
    b_np = rng.standard_normal((D_OUT,)).astype(np.float32) * 0.01

    # ── TC kernel ─────────────────────────────────────────────────
    W_wp = wp.array(W_np, dtype=wp.float16)
    x_wp = wp.array(x_np, dtype=wp.float32)
    b_wp = wp.array(b_np, dtype=wp.float32)
    out_wp = wp.zeros((D_OUT, batch_size), dtype=wp.float32)

    def run_tc():
        launch_matmul_tc_d64(W_wp, x_wp, b_wp, out_wp, batch_size)
        return out_wp

    t_tc = bench_fn(run_tc)

    # ── cuBLAS SGEMM via JAX ──────────────────────────────────────
    W_j = jnp.asarray(W_np.astype(np.float32))
    x_j = jnp.asarray(x_np)
    b_j = jnp.asarray(b_np)

    jit_cublas = jax.jit(lambda W, x, b: W @ x + b[:, None])
    _ = jit_cublas(W_j, x_j, b_j)  # warmup compile

    def run_cublas():
        return jit_cublas(W_j, x_j, b_j)

    t_cublas = bench_fn(run_cublas)

    ratio = t_tc / t_cublas
    verdict = "WIN " if ratio < 0.67 else ("tie" if ratio < 1.0 else "LOSS")
    print(
        f"batch={batch_size:>7}  "
        f"cuBLAS={t_cublas*1e6:>8.1f} us  "
        f"TC={t_tc*1e6:>8.1f} us  "
        f"ratio(TC/cuBLAS)={ratio:>5.2f}  {verdict}"
    )
    return ratio


if __name__ == "__main__":
    wp.init()
    print(f"d_in=d_out={D_IN}, fp16 W + fp32 accum vs cuBLAS SGEMM")
    print("-" * 72)
    # Skip tiny batches where kernel launch overhead dominates.
    for bs in [1024, 4096, 10000, 65536, 262144, 1048576]:
        run(bs)
