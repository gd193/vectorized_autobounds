"""Benchmark A2-stage-1 raw-PTX multi-layer TC kernel vs. a D-stacked
SGEMM reference (cuBLAS fp32) that does the same Dense math today.

Measures steady-state wall-clock at a batch sweep. A2-stage-1 doesn't
include swish compose, so this is a Dense-only comparison — the full
pipeline win will be bigger once A2-stage-2 inlines compose.
"""
import time

import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.15"
import jax
import jax.numpy as jnp
jax.devices()

import numpy as np
import warp as wp
wp.init()

from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_multilayer_tc_raw import (
    build_tinynn_multilayer_tc_raw, D_HIDDEN, NUM_REAL, NUM_INTV,
    padded_launch_size, BLOCK_DIM,
)


def bench_tinynn(depth, batch, iters=100):
    rng = np.random.default_rng(0)
    W_np = rng.uniform(-0.25, 0.25, (depth, D_HIDDEN, D_HIDDEN)).astype(np.float32)
    bias_np = rng.uniform(-0.1, 0.1, (depth, D_HIDDEN)).astype(np.float32)
    real_np = (rng.standard_normal((NUM_REAL, batch, D_HIDDEN)) * 0.3).astype(np.float32)
    lo_np = rng.uniform(-0.3, 0.0, (NUM_INTV, batch, D_HIDDEN)).astype(np.float32)
    hi_np = lo_np + rng.uniform(0.0, 0.3, (NUM_INTV, batch, D_HIDDEN)).astype(np.float32)

    kernel = build_tinynn_multilayer_tc_raw(
        depth=depth, eps_widening=D_HIDDEN * 2**-11, return_jax_ffi_flag=False,
    )
    W = wp.array(W_np.astype(np.float16), dtype=wp.float16)
    absW = wp.array(np.abs(W_np).astype(np.float16), dtype=wp.float16)
    bias = wp.array(bias_np, dtype=wp.float32)
    x_real = wp.array(real_np, dtype=wp.float32)
    x_lo = wp.array(lo_np, dtype=wp.float32)
    x_hi = wp.array(hi_np, dtype=wp.float32)
    sA_r = wp.zeros_like(x_real); sA_l = wp.zeros_like(x_lo); sA_h = wp.zeros_like(x_hi)
    sB_r = wp.zeros_like(x_real); sB_l = wp.zeros_like(x_lo); sB_h = wp.zeros_like(x_hi)
    out_r = wp.zeros_like(x_real); out_l = wp.zeros_like(x_lo); out_h = wp.zeros_like(x_hi)

    launch_dim = padded_launch_size(batch)

    def run():
        wp.launch(kernel, dim=[launch_dim],
                  inputs=[W, absW, bias, x_real, x_lo, x_hi,
                          sA_r, sA_l, sA_h, sB_r, sB_l, sB_h,
                          out_r, out_l, out_h, batch],
                  block_dim=BLOCK_DIM)

    # Warmup
    for _ in range(5): run()
    wp.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters): run()
    wp.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # µs


def bench_sgemm_ref(depth, batch, iters=100):
    """D-stacked SGEMM reference: what the current pipeline does for Dense
    steps (per K_B', we need 3 matmuls per layer: real, mean, radius; times
    D layers; per sample)."""
    # Build the full stack: real (n_real, batch, d_hidden) and intv as flat
    # (num_coef, batch, d_hidden) tensors. Each Dense layer is 3 matmuls.
    # We use jax's dot_general with F32 precision as the reference for what
    # XLA would today generate for the Dense stack.
    from jax.lax import DotAlgorithmPreset
    rng = np.random.default_rng(0)
    W_list = [jnp.asarray(rng.uniform(-0.25, 0.25, (D_HIDDEN, D_HIDDEN)).astype(np.float32)) for _ in range(depth)]
    absW_list = [jnp.abs(w) for w in W_list]
    real = jnp.asarray(rng.standard_normal((NUM_REAL, batch, D_HIDDEN)).astype(np.float32) * 0.3)
    lo = jnp.asarray(rng.uniform(-0.3, 0.0, (NUM_INTV, batch, D_HIDDEN)).astype(np.float32))
    hi = lo + jnp.asarray(rng.uniform(0.0, 0.3, (NUM_INTV, batch, D_HIDDEN)).astype(np.float32))

    @jax.jit
    def f(real, lo, hi):
        for i in range(depth):
            W_i, absW_i = W_list[i], absW_list[i]
            real = jax.lax.dot_general(real, W_i, (((2,), (0,)), ((), ())),
                                       precision=DotAlgorithmPreset.F32_F32_F32)
            mean = 0.5 * (lo + hi)
            rad = 0.5 * (hi - lo)
            mean_out = jax.lax.dot_general(mean, W_i, (((2,), (0,)), ((), ())),
                                           precision=DotAlgorithmPreset.F32_F32_F32)
            rad_out = jax.lax.dot_general(rad, absW_i, (((2,), (0,)), ((), ())),
                                          precision=DotAlgorithmPreset.F32_F32_F32)
            lo = mean_out - rad_out
            hi = mean_out + rad_out
        return real, lo, hi

    for _ in range(5): r = f(real, lo, hi); jax.block_until_ready(r)
    t0 = time.perf_counter()
    for _ in range(iters): r = f(real, lo, hi)
    jax.block_until_ready(r)
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    print("batch × depth — TinyNN raw-PTX fp16 TC (µs) vs. D-stacked fp32 SGEMM ref (µs)")
    print()
    print(f"{'batch':>6s}  {'depth':>5s}  {'TinyNN':>10s}  {'SGEMM ref':>10s}  {'ratio':>8s}")
    for batch in [1024, 4096, 16384, 65536, 262144, 1048576]:
        for depth in [3, 9]:
            try:
                t_tinynn = bench_tinynn(depth, batch, iters=30)
                import gc; gc.collect()
                t_ref = bench_sgemm_ref(depth, batch, iters=30)
                import gc; gc.collect()
                ratio = t_ref / t_tinynn
                print(f"{batch:>7d}  {depth:>5d}  {t_tinynn:>8.1f}µs  {t_ref:>8.1f}µs  {ratio:>6.2f}x")
            except Exception as e:
                print(f"{batch:>7d}  {depth:>5d}  ERROR: {type(e).__name__}: {str(e)[:80]}")
                import gc; gc.collect()


if __name__ == "__main__":
    main()
