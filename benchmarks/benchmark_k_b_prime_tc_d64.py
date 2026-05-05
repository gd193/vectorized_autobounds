"""M5 benchmark: TC-affine + existing compose vs Option A's equivalent.

Option A equivalent at d_hidden=64, one layer:
    - JAX cuBLAS affine (W @ x + b  plus interval affine via JAX)
    - fused_elementwise_compose_degree2 Warp kernel

TC path:
    - k_b_prime_tc_d64 Warp kernel (fp16 mma + fp32 accum + bias + lo/hi)
    - fused_elementwise_compose_degree2 Warp kernel (same as Option A)

Gate: TC chain ≥ 1.5× faster than Option A at batch ≥ 1k.
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import time
import numpy as np
import jax
import jax.numpy as jnp
import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.warp_kernels.fused_neural_field_tc._k_b_prime_tc_d64 import (
    launch_k_b_prime_tc_d64,
    D_IN,
    D_OUT,
    NUM_REAL,
    NUM_INTV,
)
from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import (
    kernel_fused_elementwise_compose_degree2,
)

DIM = 3


def _bench_warp(fn, warmup=3, iters=30):
    for _ in range(warmup):
        fn()
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    wp.synchronize()
    return (time.perf_counter() - t0) / iters


def _bench_jax(fn, warmup=3, iters=30):
    for _ in range(warmup):
        r = fn()
    jax.block_until_ready(r)
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
    jax.block_until_ready(r)
    return (time.perf_counter() - t0) / iters


def _bench_mixed(fn, warmup=3, iters=30):
    """For a function that ends with a warp kernel launch."""
    for _ in range(warmup):
        r = fn()
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
    wp.synchronize()
    return (time.perf_counter() - t0) / iters


def run(batch: int):
    rng = np.random.default_rng(0)

    # Inputs
    x_real = rng.standard_normal((NUM_REAL, batch, D_IN)).astype(np.float32) * 0.1
    x_c    = rng.standard_normal((NUM_INTV, batch, D_IN)).astype(np.float32) * 0.1
    x_hw   = np.abs(rng.standard_normal((NUM_INTV, batch, D_IN)).astype(np.float32)) * 0.02
    x_lo   = x_c - x_hw
    x_hi   = x_c + x_hw

    W_f32    = rng.standard_normal((D_OUT, D_IN)).astype(np.float32) * 0.1
    W_f16    = W_f32.astype(np.float16)
    absW_f16 = np.abs(W_f16)
    absW_f32 = np.abs(W_f32)
    bias     = rng.standard_normal((D_OUT,)).astype(np.float32) * 0.01
    tr_lo    = np.array([-0.5, -0.5, -0.5], np.float32)
    tr_hi    = np.array([0.5, 0.5, 0.5], np.float32)

    # ── Option A: JAX cuBLAS affine (signed scalar × interval) + fused compose
    #
    # JAX-side affine for (real, lo, hi). Represents what a generic
    # MixedIntervalPolynomial + scalar-W multiplication does: the signed
    # broadcast-and-sum path.  Expensive at d_in × d_out due to the 4D
    # intermediate.
    @jax.jit
    def option_a_affine_signed(x_real_j, x_lo_j, x_hi_j, W_j, bias_j):
        real = jnp.einsum("kbi,ij->kbj", x_real_j, W_j)
        real = real.at[0].add(bias_j[None, :])
        wlo = x_lo_j[..., None] * W_j[None, None, :, :]
        whi = x_hi_j[..., None] * W_j[None, None, :, :]
        out_lo = jnp.minimum(wlo, whi).sum(axis=-2)
        out_hi = jnp.maximum(wlo, whi).sum(axis=-2)
        return real, out_lo, out_hi

    # Alternative Option A: (center, half-width) representation lets us use
    # only cuBLAS SGEMMs for the interval path.  Represents the *best case*
    # Option A could achieve if someone wrote a branchless affine primitive.
    @jax.jit
    def option_a_affine_chw(x_real_j, x_lo_j, x_hi_j, W_j, absW_j, bias_j):
        real = jnp.einsum("kbi,ij->kbj", x_real_j, W_j)
        real = real.at[0].add(bias_j[None, :])
        c = (x_lo_j + x_hi_j) * 0.5
        hw = (x_hi_j - x_lo_j) * 0.5
        new_c  = jnp.einsum("kbi,ij->kbj", c, W_j)
        new_hw = jnp.einsum("kbi,ij->kbj", hw, absW_j)
        out_lo = new_c - new_hw
        out_hi = new_c + new_hw
        return real, out_lo, out_hi

    # Build the compose kernel once.
    compose_kernel = kernel_fused_elementwise_compose_degree2(
        data_shape=(batch, D_OUT),
        jnp_dtype=jnp.float32,
        dim=DIM,
        function_index=FUNCTION_NAME_MAP["swish"],
        return_jax_ffi_flag=False,
    )

    # JAX arrays for Option A
    x_real_j = jnp.asarray(x_real)
    x_lo_j   = jnp.asarray(x_lo)
    x_hi_j   = jnp.asarray(x_hi)
    W_j      = jnp.asarray(W_f32.T)  # cuBLAS contract: W shape (d_in, d_out)
    absW_j   = jnp.asarray(absW_f32.T)
    bias_j   = jnp.asarray(bias)
    tr_lo_wp = wp.array(tr_lo, dtype=wp.float32)
    tr_hi_wp = wp.array(tr_hi, dtype=wp.float32)

    # Pre-allocate warp arrays for Option A's compose step.  We'll upload
    # the JAX-computed post-affine into them on each iteration.
    a_real_wp = wp.zeros((NUM_REAL, batch, D_OUT), dtype=wp.float32)
    a_lo_wp   = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)
    a_hi_wp   = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)

    def _make_option_a_full(affine_fn, affine_args):
        def option_a_full():
            out = affine_fn(*affine_args)
            jax.block_until_ready(out)
            real_j, lo_j, hi_j = out
            r_wp  = wp.from_dlpack(real_j)
            lo_wp = wp.from_dlpack(lo_j)
            hi_wp = wp.from_dlpack(hi_j)
            wp.launch(
                compose_kernel,
                dim=batch * D_OUT,
                inputs=[tr_lo_wp, tr_hi_wp, r_wp, lo_wp, hi_wp],
            )
            return (r_wp, lo_wp, hi_wp)
        return option_a_full

    t_opt_a_signed = _bench_mixed(_make_option_a_full(
        option_a_affine_signed,
        (x_real_j, x_lo_j, x_hi_j, W_j, bias_j),
    ))
    t_opt_a_chw = _bench_mixed(_make_option_a_full(
        option_a_affine_chw,
        (x_real_j, x_lo_j, x_hi_j, W_j, absW_j, bias_j),
    ))

    # ── TC path ──────────────────────────────────────────────────
    W_wp    = wp.array(W_f16, dtype=wp.float16)
    absW_wp = wp.array(absW_f16, dtype=wp.float16)
    bias_wp = wp.array(bias, dtype=wp.float32)
    x_real_wp = wp.array(x_real, dtype=wp.float32)
    x_lo_wp   = wp.array(x_lo, dtype=wp.float32)
    x_hi_wp   = wp.array(x_hi, dtype=wp.float32)
    tc_r_wp   = wp.zeros((NUM_REAL, batch, D_OUT), dtype=wp.float32)
    tc_lo_wp  = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)
    tc_hi_wp  = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)

    def tc_full():
        launch_k_b_prime_tc_d64(
            W_wp, absW_wp, bias_wp,
            x_real_wp, x_lo_wp, x_hi_wp,
            tc_r_wp, tc_lo_wp, tc_hi_wp,
            batch,
        )
        wp.launch(
            compose_kernel,
            dim=batch * D_OUT,
            inputs=[tr_lo_wp, tr_hi_wp, tc_r_wp, tc_lo_wp, tc_hi_wp],
        )
        return (tc_r_wp, tc_lo_wp, tc_hi_wp)

    t_tc = _bench_mixed(tc_full)

    ss = t_opt_a_signed / t_tc
    sc = t_opt_a_chw / t_tc
    verdict_s = "W" if ss >= 1.5 else ("t" if ss >= 1.0 else "L")
    verdict_c = "W" if sc >= 1.5 else ("t" if sc >= 1.0 else "L")
    print(
        f"batch={batch:>7}  "
        f"OptA(signed)={t_opt_a_signed*1e6:>8.1f}us ({ss:>4.2f}x {verdict_s})  "
        f"OptA(chw)={t_opt_a_chw*1e6:>8.1f}us ({sc:>4.2f}x {verdict_c})  "
        f"TC+compose={t_tc*1e6:>8.1f}us"
    )
    return sc  # gate is against the best-possible Option A


if __name__ == "__main__":
    wp.init()
    print(f"K_B'-style one-layer bench at d_hidden={D_OUT}")
    print("-" * 72)
    for bs in [1024, 4096, 10000, 65536, 262144, 1024 * 1024]:
        run(bs)
