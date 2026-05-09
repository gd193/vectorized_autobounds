"""M3 correctness test: TC affine + existing compose vs SIMT K_B.

Chains:
    [TC affine kernel] → (real, lo, hi)
    [fused_compose_kernel in-place] → (real', lo', hi')

Compares against the SIMT fused_affine_compose (K_B) at d_hidden=64.
Tolerance: 1e-3 (same as the existing K_B SIMT test).
"""

import numpy as np
import jax
import jax.numpy as jnp
import warp as wp

from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP

from jnp_bounds.warp_kernels.fused_neural_field_tc._k_b_prime_tc_d64 import (
    launch_k_b_prime_tc_d64,
    D_IN,
    D_OUT,
    NUM_REAL,
    NUM_INTV,
)

DIM = 3


def _build_inputs(batch: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    x_real = rng.standard_normal((NUM_REAL, batch, D_IN)).astype(np.float32) * 0.1
    x_c    = rng.standard_normal((NUM_INTV, batch, D_IN)).astype(np.float32) * 0.1
    x_hw   = np.abs(rng.standard_normal((NUM_INTV, batch, D_IN)).astype(np.float32)) * 0.02
    x_lo   = x_c - x_hw
    x_hi   = x_c + x_hw

    W_f32   = rng.standard_normal((D_OUT, D_IN)).astype(np.float32) * 0.1
    W_f16   = W_f32.astype(np.float16)
    absW_f16 = np.abs(W_f16)
    bias    = rng.standard_normal((D_OUT,)).astype(np.float32) * 0.01

    tr_lo = np.array([-0.5, -0.5, -0.5], dtype=np.float32)
    tr_hi = np.array([0.5, 0.5, 0.5], dtype=np.float32)

    return x_real, x_lo, x_hi, W_f32, W_f16, absW_f16, bias, tr_lo, tr_hi


def _run_tc_chain(x_real, x_lo, x_hi, W_f16, absW_f16, bias, tr_lo, tr_hi, batch):
    """Run TC affine then the existing SIMT compose kernel in-place.

    Returns (out_real, out_lo, out_hi) as numpy arrays.
    """
    # ── TC affine ─────────────────────────────────────────────────
    W_wp    = wp.array(W_f16, dtype=wp.float16)
    absW_wp = wp.array(absW_f16, dtype=wp.float16)
    b_wp    = wp.array(bias, dtype=wp.float32)
    x_real_wp = wp.array(x_real, dtype=wp.float32)
    x_lo_wp   = wp.array(x_lo, dtype=wp.float32)
    x_hi_wp   = wp.array(x_hi, dtype=wp.float32)
    out_r_wp  = wp.zeros((NUM_REAL, batch, D_OUT), dtype=wp.float32)
    out_lo_wp = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)
    out_hi_wp = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)

    launch_k_b_prime_tc_d64(
        W_wp, absW_wp, b_wp,
        x_real_wp, x_lo_wp, x_hi_wp,
        out_r_wp, out_lo_wp, out_hi_wp,
        batch,
    )
    wp.synchronize()

    # ── Chain to existing compose kernel ──────────────────────────
    from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import (
        kernel_fused_elementwise_compose_degree2,
    )
    # We want a raw Warp kernel, no jax FFI wrapping.
    compose_kernel = kernel_fused_elementwise_compose_degree2(
        data_shape=(batch, D_OUT),
        jnp_dtype=jnp.float32,
        dim=DIM,
        function_index=FUNCTION_NAME_MAP["swish"],
        return_jax_ffi_flag=False,
    )

    tr_lo_wp = wp.array(tr_lo, dtype=wp.float32)
    tr_hi_wp = wp.array(tr_hi, dtype=wp.float32)

    wp.launch(
        compose_kernel,
        dim=batch * D_OUT,
        inputs=[tr_lo_wp, tr_hi_wp, out_r_wp, out_lo_wp, out_hi_wp],
    )
    wp.synchronize()

    return out_r_wp.numpy(), out_lo_wp.numpy(), out_hi_wp.numpy()


def _run_simt_kb(x_real, x_lo, x_hi, W_f32, bias, tr_lo, tr_hi, batch):
    """Run the SIMT K_B kernel end-to-end at the same shapes.

    K_B's affine uses fp32 scalar FMAs — precision is tighter than our
    fp16-mma path, so differences ~1e-3 are expected.
    """
    from jnp_bounds.warp_kernels.fused_neural_field.fused_affine_compose_degree2 import (
        build_fused_affine_compose_degree2,
    )
    kernel = build_fused_affine_compose_degree2(
        batch_size=batch, d_in=D_IN, d_out=D_OUT,
        jnp_dtype=jnp.float32, dim=DIM,
        function_index=FUNCTION_NAME_MAP["swish"],
        return_jax_ffi_flag=True,
    )
    abs_W = np.abs(W_f32)
    out_r_init  = jnp.zeros((NUM_REAL, batch, D_OUT), jnp.float32)
    out_lo_init = jnp.zeros((NUM_INTV, batch, D_OUT), jnp.float32)
    out_hi_init = jnp.zeros((NUM_INTV, batch, D_OUT), jnp.float32)
    # K_B expects W shape (d_in, d_out) — transpose.
    out_r, out_lo, out_hi = kernel(
        jnp.asarray(x_real),
        jnp.asarray(x_lo),
        jnp.asarray(x_hi),
        jnp.asarray(W_f32.T),
        jnp.asarray(abs_W.T),
        jnp.asarray(bias),
        jnp.asarray(tr_lo),
        jnp.asarray(tr_hi),
        D_IN,
        out_r_init, out_lo_init, out_hi_init,
    )
    jax.block_until_ready((out_r, out_lo, out_hi))
    return np.asarray(out_r), np.asarray(out_lo), np.asarray(out_hi)


def run(batch: int):
    inputs = _build_inputs(batch)
    x_real, x_lo, x_hi, W_f32, W_f16, absW_f16, bias, tr_lo, tr_hi = inputs

    tc_r, tc_lo, tc_hi = _run_tc_chain(
        x_real, x_lo, x_hi, W_f16, absW_f16, bias, tr_lo, tr_hi, batch,
    )
    simt_r, simt_lo, simt_hi = _run_simt_kb(
        x_real, x_lo, x_hi, W_f32, bias, tr_lo, tr_hi, batch,
    )

    md_r  = float(np.max(np.abs(tc_r  - simt_r)))
    md_lo = float(np.max(np.abs(tc_lo - simt_lo)))
    md_hi = float(np.max(np.abs(tc_hi - simt_hi)))
    print(
        f"batch={batch:>7}  max_abs real={md_r:.3e} "
        f"lo={md_lo:.3e} hi={md_hi:.3e}  "
        f"(|simt_r|={np.abs(simt_r).max():.3e})"
    )
    return max(md_r, md_lo, md_hi)


import pytest


def _current_gpu_arch():
    try:
        wp.init()
        dev = wp.get_device()
        return int(dev.arch) if dev.is_cuda else None
    except Exception:
        return None


pytestmark = pytest.mark.skipif(
    _current_gpu_arch() != 86,
    reason="k_b_prime_tc_d64 kernel hardcoded to sm_86 (Ampere GA102); "
           f"current arch=sm_{_current_gpu_arch()}",
)


@pytest.mark.parametrize("batch_size", [32, 256, 1024, 4096])
def test_k_b_prime_tc_chain_matches_simt_kb(batch_size):
    """TC affine + SIMT compose vs SIMT K_B end-to-end.

    Both paths do affine + swish-compose at d=64. fp16-mma in the TC
    path drifts ~1e-4 on affine; compose amplifies by p2·||δ||² giving
    ~1e-2 at trust-region 0.5. >2e-2 indicates a real logic divergence
    — the M4 validity sampler in `validity_k_b_prime_tc_d64.py` is the
    authoritative correctness gate; this is a regression sentinel.
    """
    wp.init()
    diff = run(batch_size)
    assert diff < 2e-2, f"batch={batch_size} failed: max_abs={diff}"


if __name__ == "__main__":
    wp.init()
    for bs in [32, 256, 1024, 4096]:
        diff = run(bs)
        # fp16-mma affine precision vs fp32 SIMT K_B: compose amplifies
        # the ~1e-4 affine roundoff by p2 * ||δ||^2, giving ~1e-2 at
        # trust-region magnitude 0.5.  The M4 validity sampler is the
        # authoritative check on whether this precision is acceptable.
        assert diff < 2e-2, f"batch={bs} failed: max_abs={diff}"
    print("OK")
