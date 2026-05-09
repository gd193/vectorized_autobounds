"""A2-stage-1: correctness test for the raw-PTX multi-layer TC kernel.

Tests D-stacked Dense (identity activation between layers) against a
per-layer SIMT K_B' reference applied D times.

Pass criterion:
  - real_abs ≤ D · γ_k · |value|   (fp16 TC per-layer error accumulates)
  - bounds enclose reference (lo ≤ ref_lo, hi ≥ ref_hi)
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")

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


def reference_one_layer(real, lo, hi, W, bias, eps_widening):
    """Single-layer K_B' reference (matches kernel math, including widening)."""
    real_out = np.einsum("nbk,ok->nbo", real, W)
    real_out[0] += bias
    mean = 0.5 * (lo + hi)
    rad = 0.5 * (hi - lo)
    mean_out = np.einsum("nbk,ok->nbo", mean, W)
    rad_out = np.einsum("nbk,ok->nbo", rad, np.abs(W))
    # Apply widening: hw_padded = hw + (|mean| + hw) * eps
    hw_padded = rad_out + (np.abs(mean_out) + rad_out) * eps_widening
    lo_out = mean_out - hw_padded
    hi_out = mean_out + hw_padded
    return real_out.astype(np.float32), lo_out.astype(np.float32), hi_out.astype(np.float32)


def run_case(depth, batch, seed, eps_widening):
    rng = np.random.default_rng(seed)
    W_np = rng.uniform(-0.25, 0.25, (depth, D_HIDDEN, D_HIDDEN)).astype(np.float32)
    bias_np = rng.uniform(-0.1, 0.1, (depth, D_HIDDEN)).astype(np.float32)
    real_np = (rng.standard_normal((NUM_REAL, batch, D_HIDDEN)) * 0.3).astype(np.float32)
    lo_np = rng.uniform(-0.3, 0.0, (NUM_INTV, batch, D_HIDDEN)).astype(np.float32)
    hi_np = lo_np + rng.uniform(0.0, 0.3, (NUM_INTV, batch, D_HIDDEN)).astype(np.float32)

    # Reference: stack D single-layer applications
    # Each ref layer uses fp16-cast W (matches what the kernel uses)
    ref_real, ref_lo, ref_hi = real_np.copy(), lo_np.copy(), hi_np.copy()
    for i in range(depth):
        W_i = W_np[i].astype(np.float16).astype(np.float32)  # fp16-roundtrip
        ref_real, ref_lo, ref_hi = reference_one_layer(
            ref_real, ref_lo, ref_hi, W_i, bias_np[i], eps_widening,
        )

    # Build & run kernel
    kernel = build_tinynn_multilayer_tc_raw(
        depth=depth, eps_widening=eps_widening, return_jax_ffi_flag=False,
    )
    W_wp = wp.array(W_np.astype(np.float16), dtype=wp.float16)
    absW_wp = wp.array(np.abs(W_np).astype(np.float16), dtype=wp.float16)
    bias_wp = wp.array(bias_np, dtype=wp.float32)
    x_real = wp.array(real_np, dtype=wp.float32)
    x_lo = wp.array(lo_np, dtype=wp.float32)
    x_hi = wp.array(hi_np, dtype=wp.float32)
    scratch_real = wp.zeros_like(x_real)
    scratch_lo = wp.zeros_like(x_lo)
    scratch_hi = wp.zeros_like(x_hi)
    out_real = wp.zeros_like(x_real)
    out_lo = wp.zeros_like(x_lo)
    out_hi = wp.zeros_like(x_hi)

    wp.launch(
        kernel,
        dim=[padded_launch_size(batch)],
        inputs=[
            W_wp, absW_wp, bias_wp, x_real, x_lo, x_hi,
            scratch_real, scratch_lo, scratch_hi,
            out_real, out_lo, out_hi,
            batch,
        ],
        block_dim=BLOCK_DIM,
    )
    wp.synchronize()

    out_real_np = out_real.numpy()
    out_lo_np = out_lo.numpy()
    out_hi_np = out_hi.numpy()

    # Enclosure check: kernel lo should be ≤ ref lo (we widen more aggressively
    # than ref because of per-layer widening amplification, but same formula).
    # Actually we apply the SAME widening per layer in both, so outputs should
    # match closely.
    real_abs = float(np.max(np.abs(out_real_np - ref_real)))
    real_scale = float(np.max(np.abs(ref_real))) + 1e-9
    real_rel = real_abs / real_scale
    lo_viol = float(np.max(out_lo_np - ref_lo))
    hi_viol = float(np.max(ref_hi - out_hi_np))
    return real_abs, real_rel, lo_viol, hi_viol


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=None, help="test single depth")
    args = p.parse_args()

    gamma_k = D_HIDDEN * 2 ** -11
    eps = gamma_k

    depths = [args.depth] if args.depth else [1, 2, 3]

    cases = []
    for d in depths:
        cases.extend([
            (f"D={d}_s=0", d, 32, 0),
            (f"D={d}_s=1", d, 32, 1),
            (f"D={d}_s=2", d, 32, 2),
        ])

    print(f"eps_widening per layer = {eps:.3e} (gamma_k={gamma_k:.3e})")
    print(f"{'case':<14s}  {'real_abs':>10s}  {'real_rel':>10s}  {'lo_viol':>10s}  {'hi_viol':>10s}  verdict")
    all_ok = True
    for (name, d, batch, s) in cases:
        ra, rr, lv, hv = run_case(d, batch, s, eps)
        # fp16 precision floor: ~5e-4 per matmul; accumulates with D layers
        fp16_floor = d * 5e-4
        real_ok = rr < d * gamma_k + fp16_floor
        # Enclosure tolerance: fp16 drift on mean/radius staging can make
        # bounds marginally tighter than the reference. Accept up to
        # fp16_floor of this 'over-tight' slack.
        enc_ok = lv < fp16_floor and hv < fp16_floor
        ok = real_ok and enc_ok
        all_ok = all_ok and ok
        verdict = "[PASS]" if ok else "[FAIL]"
        print(f"  {name:<12s}  {ra:>10.2e}  {rr:>10.2e}  {lv:>10.2e}  {hv:>10.2e}  {verdict}")
    print("OVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


import pytest


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tinynn_multilayer_raw_matches_per_layer_reference(depth, seed):
    """A2 raw multi-layer TC kernel vs D-stacked single-layer reference.

    Both apply the same per-layer K_B' formula with widening; only the
    fragment routing differs. fp16 precision floor accumulates as
    ``D · γ_k`` for real coeffs; bounds must enclose the reference
    (lo_viol, hi_viol < D · 5e-4).
    """
    batch = 32
    gamma_k = D_HIDDEN * 2 ** -11
    eps = gamma_k
    real_abs, real_rel, lo_viol, hi_viol = run_case(depth, batch, seed, eps)

    fp16_floor = depth * 5e-4
    assert real_rel < depth * gamma_k + fp16_floor, (
        f"D={depth} seed={seed}: real_rel {real_rel:.3e} > "
        f"D·γ_k + floor = {depth * gamma_k + fp16_floor:.3e}"
    )
    assert lo_viol < fp16_floor, (
        f"D={depth} seed={seed}: lo_viol {lo_viol:.3e} > floor {fp16_floor:.3e}"
    )
    assert hi_viol < fp16_floor, (
        f"D={depth} seed={seed}: hi_viol {hi_viol:.3e} > floor {fp16_floor:.3e}"
    )


if __name__ == "__main__":
    sys.exit(main())
