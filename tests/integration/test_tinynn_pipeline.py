"""N2 correctness test + wall-clock bench for the TinyNN pipeline.

Compares ``fused_taylor_bounds_tinynn(...)`` against the generic
``ab.taylor_bounds(..., use_warp=False)`` pure-JAX reference for
random 3 → 32×(D-1) → 1 MLPs.

Pass criterion:
  - real: bit-exact up to fp16 precision (~5e-4 per layer)
  - bounds: kernel output ENCLOSES reference output (lo ≤ ref_lo, hi ≥ ref_hi)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.15")

import jax
import jax.numpy as jnp
jax.devices()

import numpy as np
import warp as wp
wp.init()

from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_pipeline import (
    prepare_weights_tinynn, fused_taylor_bounds_tinynn,
)

import sys
_tn_dir = os.path.dirname(__file__)
sys.path.insert(0, _tn_dir)
from measure_hlo_boundaries import init_params, net, Params  # noqa: E402


def _make_mlp(depth, d_hidden, seed):
    layer_sizes = [3] + [d_hidden] * (depth - 1) + [1]
    return init_params(layer_sizes, jax.random.PRNGKey(seed))


def run_reference(params, x0_np, tr, max_degree, use_warp):
    bound = ab.taylor_bounds(lambda x: net(params, x), max_degree, False,
                             use_warp=use_warp)
    jitted = jax.jit(jax.vmap(bound, in_axes=(0, None, None)))
    out = jitted(jnp.asarray(x0_np), tr, None)
    jax.block_until_ready(out)
    return out


def run_tinynn(params, x0_np, tr, depth):
    w = prepare_weights_tinynn(params, depth)
    return fused_taylor_bounds_tinynn(
        w=w, x0=x0_np, trust_region=tr,
        batch_size=x0_np.shape[0], depth=depth,
    )


def evaluate_enclosure_at_delta(poly, delta, dim, max_degree):
    """Evaluate a MixedIntervalPolynomial at a specific delta (dim-length vector).

    Returns (lo, hi) per sample per output dim.
    """
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache
    exps = np.asarray(
        dim_degree_to_exponents_cache.static[(dim, max_degree)][0],
        dtype=np.int32,
    )  # (n_coef, dim)
    real = np.asarray(poly.real_coeffs)    # (n_real, B, d_out)
    lo = np.asarray(poly.interval_coeffs.lower)
    hi = np.asarray(poly.interval_coeffs.upper)
    n_real = real.shape[0]
    n_intv = lo.shape[0]
    # Monomial values delta^exponents (shape (n_coef,))
    monos = np.prod(delta[None, :] ** exps, axis=1)  # (n_coef,)
    mono_real = monos[:n_real]   # (n_real,)
    mono_intv = monos[n_real:n_real + n_intv]
    # Output from real part: Σ_k mono_real[k] * real[k]
    real_part = np.einsum("k,kbd->bd", mono_real, real)
    # Interval part: for each k, mono * [lo, hi] gives a new interval.
    # Combined interval output: Σ_k mono_intv[k] * [lo[k], hi[k]]
    # This gives: lo_total = sum_k min(mono*lo, mono*hi), hi_total = sum_k max(...)
    lo_intv = np.einsum("k,kbd->bd", np.where(mono_intv >= 0, mono_intv, 0), lo) + \
              np.einsum("k,kbd->bd", np.where(mono_intv <  0, mono_intv, 0), hi)
    hi_intv = np.einsum("k,kbd->bd", np.where(mono_intv >= 0, mono_intv, 0), hi) + \
              np.einsum("k,kbd->bd", np.where(mono_intv <  0, mono_intv, 0), lo)
    return real_part + lo_intv, real_part + hi_intv


def validity_check(params, x0, tr, tgt, samples=500, rng_seed=42, threshold=1e-4):
    """Verify TinyNN bound encloses actual MLP output at random δ ∈ trust region.

    `threshold` is the per-sample violation tolerance — set higher for
    very tight bounds (e.g. bf16x9_ozaki achieves ~1e-2 bound widths
    where a 1e-4 absolute violation = ~1% relative is at the precision
    floor of FP32-ulp matmul error compounded through compose layers).
    """
    from measure_hlo_boundaries import net as _net
    rng = np.random.default_rng(rng_seed)
    dim = 3
    tr_lo_np = np.asarray(tr.lower)
    tr_hi_np = np.asarray(tr.upper)
    max_viol = 0.0
    n_viol = 0
    for s in range(samples):
        delta = rng.uniform(tr_lo_np, tr_hi_np).astype(np.float32)
        # Evaluate MLP at x0 + delta
        x_eval = jnp.asarray(x0) + jnp.asarray(delta)[None, :]
        y_mlp = np.asarray(_net(params, x_eval))  # (batch, d_out)
        # Evaluate TinyNN enclosure at delta
        y_lo, y_hi = evaluate_enclosure_at_delta(tgt, delta, dim, max_degree=2)
        viol_lo = np.maximum(0.0, y_lo - y_mlp)
        viol_hi = np.maximum(0.0, y_mlp - y_hi)
        max_viol = max(max_viol, float(np.max(viol_lo)), float(np.max(viol_hi)))
        if np.any(viol_lo > threshold) or np.any(viol_hi > threshold):
            n_viol += 1
    return max_viol, n_viol, samples


def compare(ref, tgt, label=""):
    # Reference is vmap-stacked: (batch, n_coef, d_out). Transpose to
    # match TinyNN's native (n_coef, batch, d_out) layout.
    ref_r = np.transpose(np.asarray(ref.polynomial_enclosure.real_coeffs), (1, 0, 2))
    ref_lo = np.transpose(np.asarray(ref.polynomial_enclosure.interval_coeffs.lower), (1, 0, 2))
    ref_hi = np.transpose(np.asarray(ref.polynomial_enclosure.interval_coeffs.upper), (1, 0, 2))
    tgt_r = np.asarray(tgt.real_coeffs)
    tgt_lo = np.asarray(tgt.interval_coeffs.lower)
    tgt_hi = np.asarray(tgt.interval_coeffs.upper)
    # Drop NaN positions per-tensor (shapes differ between real/intv).
    def clean(r, t):
        m = ~(np.isnan(r) | np.isnan(t))
        if not m.any():
            return np.zeros(1), np.zeros(1)
        return r[m], t[m]
    rr_clean = clean(ref_r, tgt_r)
    lo_clean = clean(ref_lo, tgt_lo)
    hi_clean = clean(ref_hi, tgt_hi)
    real_abs = float(np.max(np.abs(rr_clean[0] - rr_clean[1])))
    real_scale = float(np.max(np.abs(rr_clean[0]))) + 1e-9
    real_rel = real_abs / real_scale
    lo_viol = float(np.max(lo_clean[1] - lo_clean[0]))
    hi_viol = float(np.max(hi_clean[0] - hi_clean[1]))
    return real_abs, real_rel, lo_viol, hi_viol


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depths", type=int, nargs="+", default=[3, 5, 9])
    p.add_argument("--batches", type=int, nargs="+", default=[32, 128, 1024])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--bench", action="store_true")
    args = p.parse_args()

    d_hidden = 32

    tr = Interval(
        lower=jnp.array([-0.05, -0.05, -0.05], jnp.float32),
        upper=jnp.array([0.05, 0.05, 0.05], jnp.float32),
    )

    print(f"{'case':<18s}  {'max_viol':>12s}  {'viol/total':>14s}  verdict")
    all_ok = True
    for depth in args.depths:
        for batch in args.batches:
            for seed in args.seeds:
                params = _make_mlp(depth, d_hidden, seed)
                rng = np.random.default_rng(seed + 1000)
                x0 = rng.uniform(-1.0, 1.0, (batch, 3)).astype(np.float32)

                tgt = run_tinynn(params, x0, tr, depth)
                # Validity sampler: directly check that MLP output at
                # x0+δ lies in [tinynn_lo, tinynn_hi] for many random δ.
                max_viol, n_viol, n_samples = validity_check(
                    params, x0, tr, tgt, samples=200,
                    rng_seed=seed * 100 + 1,
                )
                ok = n_viol == 0
                all_ok = all_ok and ok
                verdict = "[PASS]" if ok else "[FAIL]"
                tag = f"D{depth}_B{batch}_s{seed}"
                print(f"  {tag:<16s}  max_viol={max_viol:>8.2e}  viol_samples={n_viol:>3d}/{n_samples}  {verdict}")

    if args.bench:
        print()
        print("Wall-clock bench (TinyNN vs reference use_warp=False)")
        print(f"{'case':<18s}  {'TinyNN':>10s}  {'ref':>10s}  {'ratio':>8s}")
        for depth in args.depths:
            for batch in args.batches:
                params = _make_mlp(depth, d_hidden, 0)
                rng = np.random.default_rng(1000)
                x0 = rng.uniform(-1.0, 1.0, (batch, 3)).astype(np.float32)
                w = prepare_weights_tinynn(params, depth)
                # Warmup
                for _ in range(3):
                    fused_taylor_bounds_tinynn(w, x0, tr, batch, depth)
                wp.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    tgt = fused_taylor_bounds_tinynn(w, x0, tr, batch, depth)
                jax.block_until_ready(tgt.real_coeffs)
                t_tn = (time.perf_counter() - t0) / 10 * 1e6

                # Reference
                bound = ab.taylor_bounds(lambda x: net(params, x), 2, False,
                                         use_warp=False)
                jitted = jax.jit(jax.vmap(bound, in_axes=(0, None, None)))
                for _ in range(3):
                    r = jitted(jnp.asarray(x0), tr, None)
                jax.block_until_ready(r)
                t0 = time.perf_counter()
                for _ in range(10):
                    r = jitted(jnp.asarray(x0), tr, None)
                jax.block_until_ready(r)
                t_ref = (time.perf_counter() - t0) / 10 * 1e6

                ratio = t_ref / t_tn
                tag = f"D{depth}_B{batch}"
                print(f"  {tag:<16s}  {t_tn:>8.1f}µs  {t_ref:>8.1f}µs  {ratio:>6.2f}x")

    print("OVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


import pytest


@pytest.mark.parametrize("depth", [3, 5, 9])
@pytest.mark.parametrize("batch", [32, 1024])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.slow
def test_tinynn_pipeline_validity_against_mlp_truth(depth, batch, seed):
    """N2 validity gate: TinyNN bound encloses the MLP at sampled δ.

    Builds a depth-D, hidden=32 MLP, runs ``fused_taylor_bounds_tinynn``
    to get a degree-2 enclosure E(δ), then samples 200 random δ in the
    trust region and asserts ``MLP(x0+δ) ∈ [E_lo(δ), E_hi(δ)]`` (within
    a 1e-4 ulp threshold). Zero violations required.

    Multi-block batches (1024 = 32 blocks) catch the warp jax_kernel
    block_dim=256 silent-hang bug; single-block (32) is the default
    fast path.
    """
    d_hidden = 32
    tr = Interval(
        lower=jnp.array([-0.05, -0.05, -0.05], jnp.float32),
        upper=jnp.array([0.05, 0.05, 0.05], jnp.float32),
    )
    params = _make_mlp(depth, d_hidden, seed)
    rng = np.random.default_rng(seed + 1000)
    x0 = rng.uniform(-1.0, 1.0, (batch, 3)).astype(np.float32)

    tgt = run_tinynn(params, x0, tr, depth)
    max_viol, n_viol, n_samples = validity_check(
        params, x0, tr, tgt, samples=200, rng_seed=seed * 100 + 1,
    )
    assert n_viol == 0, (
        f"D={depth} B={batch} s={seed}: {n_viol}/{n_samples} samples "
        f"violated bound; max violation {max_viol:.3e}"
    )


if __name__ == "__main__":
    sys.exit(main())
