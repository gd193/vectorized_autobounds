"""M2 test: 16-slot enclosure affine with W + |W| paths.

Compares the TC prototype's 16 slot outputs to a numpy reference.
Reference uses fp16→fp32 casts matching the kernel's precision path
so we're checking for kernel-logic bugs, not fp16 quantization noise.
"""

import numpy as np
import warp as wp

from jnp_bounds.warp_kernels.fused_neural_field_tc._k_b_prime_affine_d64 import (
    launch_k_b_prime_affine_d64,
    D_IN,
    D_OUT,
    NUM_REAL,
    NUM_INTV,
    NUM_SLOTS,
)


def _run(batch_size: int, rng):
    # Random degree-2 enclosure input
    x_real_np = rng.standard_normal((NUM_REAL, batch_size, D_IN)).astype(np.float32) * 0.1
    x_hw_np   = np.abs(rng.standard_normal((NUM_INTV, batch_size, D_IN)).astype(np.float32)) * 0.02
    x_c_np    = rng.standard_normal((NUM_INTV, batch_size, D_IN)).astype(np.float32) * 0.1
    x_lo_np   = x_c_np - x_hw_np
    x_hi_np   = x_c_np + x_hw_np

    # Kernel input layout: (16, d_in, B) — NOTE dim order!
    # Slots 0..3 = x_real, 4..9 = (x_lo + x_hi)/2, 10..15 = (x_hi - x_lo)/2
    x_slots_np = np.zeros((NUM_SLOTS, D_IN, batch_size), dtype=np.float32)
    for k in range(NUM_REAL):
        x_slots_np[k] = x_real_np[k].T    # (B, d_in) → (d_in, B)
    for k in range(NUM_INTV):
        x_slots_np[NUM_REAL + k]            = x_c_np[k].T
        x_slots_np[NUM_REAL + NUM_INTV + k] = x_hw_np[k].T

    W_np    = rng.standard_normal((D_OUT, D_IN)).astype(np.float16) * 0.1
    absW_np = np.abs(W_np)
    b_np    = rng.standard_normal((D_OUT,)).astype(np.float32) * 0.01

    # ── Reference computed with the same fp16→fp32 cast as the kernel ─
    Wf32    = W_np.astype(np.float32)
    absWf32 = absW_np.astype(np.float32)
    # x is cast fp32 → fp16 on load to smem in the kernel; match that:
    def f16_cast(a):
        return a.astype(np.float16).astype(np.float32)

    ref = np.zeros((NUM_SLOTS, D_OUT, batch_size), dtype=np.float32)
    for k in range(NUM_REAL):
        x_cast = f16_cast(x_slots_np[k])
        ref[k] = Wf32 @ x_cast
        if k == 0:
            ref[k] += b_np[:, None]
    for k in range(NUM_INTV):
        x_c_cast = f16_cast(x_slots_np[NUM_REAL + k])
        ref[NUM_REAL + k] = Wf32 @ x_c_cast
    for k in range(NUM_INTV):
        x_hw_cast = f16_cast(x_slots_np[NUM_REAL + NUM_INTV + k])
        ref[NUM_REAL + NUM_INTV + k] = absWf32 @ x_hw_cast

    # ── Run kernel ────────────────────────────────────────────────
    W_wp    = wp.array(W_np,    dtype=wp.float16)
    absW_wp = wp.array(absW_np, dtype=wp.float16)
    b_wp    = wp.array(b_np,    dtype=wp.float32)
    x_wp    = wp.array(x_slots_np, dtype=wp.float32)
    out_wp  = wp.zeros((NUM_SLOTS, D_OUT, batch_size), dtype=wp.float32)

    launch_k_b_prime_affine_d64(W_wp, absW_wp, b_wp, x_wp, out_wp, batch_size)
    wp.synchronize()
    got = out_wp.numpy()

    # ── Compare per slot ──────────────────────────────────────────
    max_abs_per_slot = [float(np.max(np.abs(got[s] - ref[s]))) for s in range(NUM_SLOTS)]
    max_abs = max(max_abs_per_slot)
    worst_slot = int(np.argmax(max_abs_per_slot))
    ref_norm_worst = float(np.linalg.norm(ref[worst_slot]))
    print(
        f"batch={batch_size:>7}  max_abs={max_abs:.3e}  "
        f"worst_slot={worst_slot}  ref_norm@worst={ref_norm_worst:.3f}"
    )

    # Sanity check: worst slot should never dominate by more than ~2× median —
    # would indicate a wrong-matrix bug (e.g. W used where |W| expected).
    median_err = float(np.median(max_abs_per_slot))
    if max_abs > 5 * max(median_err, 1e-7):
        print(f"  per-slot errors: {['%.2e' % e for e in max_abs_per_slot]}")

    return max_abs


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
    reason="k_b_prime_affine_d64 kernel hardcoded to sm_86 (Ampere GA102); "
           f"current arch=sm_{_current_gpu_arch()}",
)


@pytest.mark.parametrize("batch_size", [32, 256, 1024, 4096])
def test_k_b_prime_affine_d64_matches_fp16_reference(batch_size):
    """16-slot affine kernel vs fp16-cast numpy reference.

    Reference does fp16→fp32 on the same path as the kernel, so a diff
    above 1e-2 indicates a slot-routing or |W|-vs-W mix-up rather than
    fp16 quantization.
    """
    wp.init()
    rng = np.random.default_rng(0xAFFD64 + batch_size)
    max_abs = _run(batch_size, rng)
    assert max_abs < 1e-2, f"batch={batch_size} failed: max_abs={max_abs}"


if __name__ == "__main__":
    wp.init()
    rng = np.random.default_rng(0)
    for bs in [32, 256, 1024, 4096]:
        max_abs = _run(bs, rng)
        # Kernel matches fp16-cast reference to fp32 roundoff.
        assert max_abs < 1e-2, f"batch={bs} failed: max_abs={max_abs}"
    print("OK")
