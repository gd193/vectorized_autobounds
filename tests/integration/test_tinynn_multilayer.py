"""A1: unit test for the single-layer fp16 TinyNN kernel.

Compares against the SIMT K_B affine reference (`matrix_multiplication`
applied per coefficient, same mean/radius formula) at d_hidden=32, dim=3,
deg=2, with known-valid random inputs.

Pass criterion: relative diff between our TC kernel's output and the
SIMT reference is bounded by ``eps_widening + small_floor`` — we
widen the radius by ``eps_widening``, so our lo/hi intervals should
be ENCLOSING the SIMT reference's lo/hi (not exactly matching them).
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")

# Import JAX and force CUDA init BEFORE warp imports (avoid PJRT conflict).
import jax
import jax.numpy as jnp
jax.devices()  # force init
import numpy as np

from jnp_bounds import interval_arithmetic
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_multilayer_fp16 import (
    build_tinynn_single_layer_fp16,
)


def reference_k_b_prime(real_coeffs, lo, hi, W, bias):
    """Per-coef SIMT K_B' reference: matmul each coef against W (mean/radius)."""
    params = dict(dimension_numbers=(((-1,), (1,)), ((), ())))
    # Real coefficients
    real_out = jnp.einsum("nbk,ok->nbo", real_coeffs, W)
    real_out = real_out.at[0].add(bias)
    # Interval coefficients
    mean = 0.5 * (lo + hi)
    rad = 0.5 * (hi - lo)
    mean_out = jnp.einsum("nbk,ok->nbo", mean, W)
    rad_out = jnp.einsum("nbk,ok->nbo", rad, jnp.abs(W))
    lo_out = mean_out - rad_out
    hi_out = mean_out + rad_out
    return real_out, lo_out, hi_out


def run_case(d_hidden, d_out, n_real, n_intv, batch, seed, eps_widening):
    rng = np.random.default_rng(seed)
    real = rng.standard_normal((n_real, batch, d_hidden)).astype(np.float32) * 0.3
    lo_arr = rng.uniform(-0.5, 0.0, (n_intv, batch, d_hidden)).astype(np.float32)
    hi_arr = lo_arr + rng.uniform(0.0, 0.3, (n_intv, batch, d_hidden)).astype(np.float32)
    W = rng.uniform(-0.3, 0.3, (d_out, d_hidden)).astype(np.float32)
    bias = rng.uniform(-0.1, 0.1, (d_out,)).astype(np.float32)

    # SIMT reference (JAX)
    ref_real, ref_lo, ref_hi = reference_k_b_prime(
        jnp.asarray(real), jnp.asarray(lo_arr), jnp.asarray(hi_arr),
        jnp.asarray(W), jnp.asarray(bias),
    )
    ref_real = np.asarray(ref_real)
    ref_lo = np.asarray(ref_lo)
    ref_hi = np.asarray(ref_hi)

    # TC kernel
    kernel = build_tinynn_single_layer_fp16(
        d_hidden=d_hidden, d_out=d_out,
        num_real=n_real, num_intv=n_intv,
        batch_size=batch,
        eps_widening=eps_widening,
        block_m=d_out,
        block_n=min(32, batch),
        block_k=16,
        return_jax_ffi_flag=True,
    )
    W_fp16 = jnp.asarray(W).astype(jnp.float16)
    absW_fp16 = jnp.abs(jnp.asarray(W)).astype(jnp.float16)

    out_real, out_lo, out_hi = kernel(
        W_fp16, absW_fp16, jnp.asarray(bias),
        jnp.asarray(real), jnp.asarray(lo_arr), jnp.asarray(hi_arr),
    )
    out_real = np.asarray(out_real)
    out_lo = np.asarray(out_lo)
    out_hi = np.asarray(out_hi)

    # Checks:
    #  1. real: within fp16 precision bound (~γ_k * scale).
    #  2. lo: must be <= ref_lo  (our bounds enclose)
    #     hi: must be >= ref_hi
    real_abs = float(np.max(np.abs(out_real - ref_real)))
    real_scale = float(np.max(np.abs(ref_real))) + 1e-9
    lo_viol = float(np.max(out_lo - ref_lo))   # positive = our lo > ref lo -> violated
    hi_viol = float(np.max(ref_hi - out_hi))   # positive = our hi < ref hi -> violated
    return real_abs, real_abs / real_scale, lo_viol, hi_viol


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=1, help="A1 supports layers=1 only")
    p.add_argument("--eps", type=float, default=None,
                   help="override eps_widening; default = d_hidden * 2^-11")
    args = p.parse_args()
    assert args.layers == 1, "A1 only supports single layer"

    d_hidden = 32
    d_out = 32
    n_real, n_intv = 4, 6
    gamma_k = d_hidden * 2 ** -11
    eps = args.eps if args.eps is not None else gamma_k

    # A1 covers the single-block-batch case; multi-block launches are
    # deferred to A2 where the fused multi-layer kernel reshapes the
    # launch grid anyway.
    cases = [
        ("default",    d_hidden, d_out, n_real, n_intv, 32, 0),
        ("seed=1",     d_hidden, d_out, n_real, n_intv, 32, 1),
        ("seed=2",     d_hidden, d_out, n_real, n_intv, 32, 2),
        ("d_out=16",   d_hidden, 16,    n_real, n_intv, 32, 5),
        ("n_real=10",  d_hidden, d_out, 10,    10,     32, 6),
        ("eps=0",      d_hidden, d_out, n_real, n_intv, 32, 7),  # overridden below
    ]
    print(f"eps_widening = {eps:.3e} (gamma_k = {gamma_k:.3e})")
    print(f"{'case':<14s}  {'real_abs':>10s}  {'real_rel':>10s}  {'lo_viol':>10s}  {'hi_viol':>10s}  verdict")
    all_ok = True
    for (name, d_h, d_o, n_r, n_i, b, s) in cases:
        # "eps=0" case: prove plumbing works with zero widening
        # (bounds should still be valid — kernel produces SGEMM-equivalent
        # intervals, because widening only adds to the radius)
        case_eps = 0.0 if name == "eps=0" else eps
        ra, rr, lv, hv = run_case(d_h, d_o, n_r, n_i, b, s, case_eps)
        # Enclosure check: lo_viol and hi_viol must be <= 0 (within tiny tolerance)
        enc_ok = lv < 1e-4 and hv < 1e-4
        # Real check: within 3*gamma_k relative
        real_ok = rr < 3 * gamma_k + 1e-3
        ok = enc_ok and real_ok
        all_ok = all_ok and ok
        verdict = "[PASS]" if ok else "[FAIL]"
        print(f"  {name:<12s}  {ra:>10.2e}  {rr:>10.2e}  {lv:>10.2e}  {hv:>10.2e}  {verdict}")
    print("OVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


import pytest


# (name, d_hidden, d_out, n_real, n_intv, batch, seed)
# "eps=0" exercises the zero-widening plumbing path (kernel must
# produce SGEMM-equivalent intervals when widening is disabled).
_BASE_CASES = [
    ("default",   32, 32, 4, 6, 32, 0),
    ("seed1",     32, 32, 4, 6, 32, 1),
    ("seed2",     32, 32, 4, 6, 32, 2),
    ("d_out_16",  32, 16, 4, 6, 32, 5),
    ("n_real_10", 32, 32, 10, 10, 32, 6),
    ("eps_zero",  32, 32, 4, 6, 32, 7),
]


@pytest.mark.parametrize(
    "name,d_hidden,d_out,n_real,n_intv,batch,seed",
    _BASE_CASES,
    ids=[c[0] for c in _BASE_CASES],
)
def test_tinynn_single_layer_fp16_encloses_simt_reference(
    name, d_hidden, d_out, n_real, n_intv, batch, seed
):
    """A1: TC fp16 single-layer kernel encloses the SIMT K_B' reference.

    TC kernel widens by ``eps_widening = d_hidden * 2**-11`` (γ_k); the
    SIMT reference does fp32 K_B' without widening. Expected: kernel
    ``lo`` ≤ reference ``lo`` (and symmetrically for hi) — i.e.
    ``lo_viol``, ``hi_viol`` ≤ 0 within fp16 noise floor (1e-4 here).
    """
    gamma_k = d_hidden * 2 ** -11
    eps = 0.0 if name == "eps_zero" else gamma_k
    real_abs, real_rel, lo_viol, hi_viol = run_case(
        d_hidden, d_out, n_real, n_intv, batch, seed, eps,
    )
    assert lo_viol < 1e-4, (
        f"{name}: TC lo > SIMT lo by {lo_viol:.3e} — bound shrinks below ref"
    )
    assert hi_viol < 1e-4, (
        f"{name}: TC hi < SIMT hi by {hi_viol:.3e} — bound shrinks below ref"
    )
    assert real_rel < 3 * gamma_k + 1e-3, (
        f"{name}: real coeffs drift {real_rel:.3e} > 3·γ_k = {3 * gamma_k:.3e}"
    )


if __name__ == "__main__":
    sys.exit(main())
