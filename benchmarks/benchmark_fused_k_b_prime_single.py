"""Benchmark single-kernel vs two-kernel fused K_B'. Expected:
single-kernel saves one wp.launch per invocation (~30-100 μs) and
avoids the post-affine HBM round-trip (16 × B × 64 × 4 B per layer).
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import time
import numpy as np
import jax.numpy as jnp
import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.warp_kernels.fused_neural_field_tc._k_b_prime_tc_d64 import (
    launch_k_b_prime_tc_d64,
    D_IN, D_OUT, NUM_REAL, NUM_INTV,
)
from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import (
    kernel_fused_elementwise_compose_degree2,
)
from jnp_bounds.warp_kernels.fused_neural_field_tc._fused_k_b_prime_tc_single_d64 import (
    build_fused_k_b_prime_tc_single,
)

DIM = 3


def _bench(fn, warmup=3, iters=30):
    for _ in range(warmup):
        fn()
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    wp.synchronize()
    return (time.perf_counter() - t0) / iters


def run(batch: int):
    rng = np.random.default_rng(0)
    x_real = rng.standard_normal((NUM_REAL, batch, D_IN)).astype(np.float32) * 0.1
    x_c    = rng.standard_normal((NUM_INTV, batch, D_IN)).astype(np.float32) * 0.1
    x_hw   = np.abs(rng.standard_normal((NUM_INTV, batch, D_IN)).astype(np.float32)) * 0.02
    x_lo = x_c - x_hw; x_hi = x_c + x_hw
    W_f16    = (rng.standard_normal((D_OUT, D_IN)).astype(np.float16)) * np.float16(0.1)
    absW_f16 = np.abs(W_f16)
    bias  = rng.standard_normal((D_OUT,)).astype(np.float32) * 0.01
    tr_lo = np.array([-0.5, -0.5, -0.5], np.float32)
    tr_hi = np.array([0.5, 0.5, 0.5], np.float32)

    W_wp    = wp.array(W_f16, dtype=wp.float16)
    absW_wp = wp.array(absW_f16, dtype=wp.float16)
    b_wp    = wp.array(bias, dtype=wp.float32)
    xr_wp   = wp.array(x_real, dtype=wp.float32)
    xlo_wp  = wp.array(x_lo, dtype=wp.float32)
    xhi_wp  = wp.array(x_hi, dtype=wp.float32)
    tr_lo_wp = wp.array(tr_lo, dtype=wp.float32)
    tr_hi_wp = wp.array(tr_hi, dtype=wp.float32)
    out_r  = wp.zeros((NUM_REAL, batch, D_OUT), dtype=wp.float32)
    out_lo = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)
    out_hi = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)

    # Two-kernel chain
    compose_kernel = kernel_fused_elementwise_compose_degree2(
        data_shape=(batch, D_OUT), jnp_dtype=jnp.float32, dim=DIM,
        function_index=FUNCTION_NAME_MAP["swish"], return_jax_ffi_flag=False,
    )
    def two_kernel():
        launch_k_b_prime_tc_d64(
            W_wp, absW_wp, b_wp, xr_wp, xlo_wp, xhi_wp,
            out_r, out_lo, out_hi, batch,
        )
        wp.launch(compose_kernel, dim=batch * D_OUT,
                  inputs=[tr_lo_wp, tr_hi_wp, out_r, out_lo, out_hi])

    # Single-kernel fused
    launcher, _, _ = build_fused_k_b_prime_tc_single(
        batch_size=batch, function_index=FUNCTION_NAME_MAP["swish"],
    )
    def single_kernel():
        launcher(W_wp, absW_wp, b_wp, xr_wp, xlo_wp, xhi_wp,
                 tr_lo_wp, tr_hi_wp, out_r, out_lo, out_hi, batch)

    t2 = _bench(two_kernel)
    t1 = _bench(single_kernel)
    r = t2 / t1
    verdict = "WIN" if r >= 1.0 else "LOSS"
    print(f"batch={batch:>7}  "
          f"two_kernel={t2*1e6:>8.1f}us  "
          f"single_kernel={t1*1e6:>8.1f}us  "
          f"speedup={r:>4.2f}x {verdict}")
    return r


if __name__ == "__main__":
    wp.init()
    print("Single-kernel fused K_B' vs two-kernel chain at d_hidden=64")
    print("-" * 72)
    for bs in [1024, 4096, 10000, 65536, 262144, 1024 * 1024]:
        run(bs)
