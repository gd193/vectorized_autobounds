"""Test the single-kernel fused K_B' TC against the two-kernel chain.

Both should produce the same output (both use fp16 mma for affine +
fp32 compose). Any diff indicates a bug in the native→warp vec256
passing or the fragment→position mapping in the single-kernel version.
"""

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


def _build(batch: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    x_real = rng.standard_normal((NUM_REAL, batch, D_IN)).astype(np.float32) * 0.1
    x_c    = rng.standard_normal((NUM_INTV, batch, D_IN)).astype(np.float32) * 0.1
    x_hw   = np.abs(rng.standard_normal((NUM_INTV, batch, D_IN)).astype(np.float32)) * 0.02
    x_lo = x_c - x_hw
    x_hi = x_c + x_hw
    W_f32    = rng.standard_normal((D_OUT, D_IN)).astype(np.float32) * 0.1
    W_f16    = W_f32.astype(np.float16)
    absW_f16 = np.abs(W_f16)
    bias     = rng.standard_normal((D_OUT,)).astype(np.float32) * 0.01
    tr_lo = np.array([-0.5, -0.5, -0.5], np.float32)
    tr_hi = np.array([0.5, 0.5, 0.5], np.float32)
    return x_real, x_lo, x_hi, W_f32, W_f16, absW_f16, bias, tr_lo, tr_hi


def _run_two_kernel(x_real, x_lo, x_hi, W_f16, absW_f16, bias, tr_lo, tr_hi, batch):
    W_wp    = wp.array(W_f16, dtype=wp.float16)
    absW_wp = wp.array(absW_f16, dtype=wp.float16)
    b_wp    = wp.array(bias, dtype=wp.float32)
    xr_wp   = wp.array(x_real, dtype=wp.float32)
    xlo_wp  = wp.array(x_lo, dtype=wp.float32)
    xhi_wp  = wp.array(x_hi, dtype=wp.float32)
    out_r  = wp.zeros((NUM_REAL, batch, D_OUT), dtype=wp.float32)
    out_lo = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)
    out_hi = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)
    launch_k_b_prime_tc_d64(
        W_wp, absW_wp, b_wp, xr_wp, xlo_wp, xhi_wp,
        out_r, out_lo, out_hi, batch,
    )
    compose_kernel = kernel_fused_elementwise_compose_degree2(
        data_shape=(batch, D_OUT), jnp_dtype=jnp.float32, dim=DIM,
        function_index=FUNCTION_NAME_MAP["swish"], return_jax_ffi_flag=False,
    )
    tr_lo_wp = wp.array(tr_lo, dtype=wp.float32)
    tr_hi_wp = wp.array(tr_hi, dtype=wp.float32)
    wp.launch(compose_kernel, dim=batch * D_OUT,
              inputs=[tr_lo_wp, tr_hi_wp, out_r, out_lo, out_hi])
    wp.synchronize()
    return out_r.numpy(), out_lo.numpy(), out_hi.numpy()


def _run_single_kernel(x_real, x_lo, x_hi, W_f16, absW_f16, bias, tr_lo, tr_hi, batch):
    launcher, _, _ = build_fused_k_b_prime_tc_single(
        batch_size=batch,
        function_index=FUNCTION_NAME_MAP["swish"],
    )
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
    launcher(W_wp, absW_wp, b_wp, xr_wp, xlo_wp, xhi_wp,
             tr_lo_wp, tr_hi_wp, out_r, out_lo, out_hi, batch)
    wp.synchronize()
    return out_r.numpy(), out_lo.numpy(), out_hi.numpy()


def run(batch: int):
    x_real, x_lo, x_hi, W_f32, W_f16, absW_f16, bias, tr_lo, tr_hi = _build(batch)
    r2, lo2, hi2 = _run_two_kernel(x_real, x_lo, x_hi, W_f16, absW_f16, bias,
                                    tr_lo, tr_hi, batch)
    r1, lo1, hi1 = _run_single_kernel(x_real, x_lo, x_hi, W_f16, absW_f16, bias,
                                       tr_lo, tr_hi, batch)
    md_r  = float(np.max(np.abs(r2  - r1)))
    md_lo = float(np.max(np.abs(lo2 - lo1)))
    md_hi = float(np.max(np.abs(hi2 - hi1)))
    print(f"batch={batch:>5}  diff real={md_r:.3e} lo={md_lo:.3e} hi={md_hi:.3e}")
    return md_r, md_lo, md_hi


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
    reason="fused_k_b_prime_tc_single kernel hardcoded to sm_86 "
           f"(Ampere GA102); current arch=sm_{_current_gpu_arch()}",
)


@pytest.mark.parametrize("batch_size", [32, 256, 1024])
def test_fused_single_kernel_matches_two_kernel_chain(batch_size):
    """Single-kernel fused K_B' TC == two-kernel (affine→compose) chain.

    Both paths do identical math (fp16 mma affine + fp32 compose); only
    fragment→position mapping and vec256 passing differ. A diff above
    1e-4 indicates a passing/mapping bug, not arithmetic noise.
    """
    wp.init()
    mdr, mdlo, mdhi = run(batch_size)
    assert mdr < 1e-4, f"batch={batch_size} real diff {mdr}"
    assert mdlo < 1e-4, f"batch={batch_size} lo diff {mdlo}"
    assert mdhi < 1e-4, f"batch={batch_size} hi diff {mdhi}"


if __name__ == "__main__":
    wp.init()
    for bs in [32, 256, 1024]:
        mdr, mdlo, mdhi = run(bs)
        # Both paths use the same fp16 mma + fp32 compose; bit-exact
        # match would be ideal but fp reduction order may differ. 1e-5
        # is loose.
        assert mdr  < 1e-4, f"batch={bs} real diff {mdr}"
        assert mdlo < 1e-4, f"batch={bs} lo diff {mdlo}"
        assert mdhi < 1e-4, f"batch={bs} hi diff {mdhi}"
    print("OK")
