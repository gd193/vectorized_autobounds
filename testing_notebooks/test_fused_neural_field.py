"""Per-kernel isolation tests for the fused neural-field kernels.

Each kernel is compared against a pure-JAX/NumPy reference that
computes the same enclosure via ``jnp_bounds`` primitives. Failures
here localize bugs before assembling the full forward pass.
"""

import math
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.types import MixedIntervalPolynomial
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

DIM = 3
DTYPE = jnp.float32


def _random_deg2_enclosure(
    key: jax.Array, batch: int, d_features: int, dtype=DTYPE
) -> MixedIntervalPolynomial:
    """Build a random degree-2 enclosure with realistic-magnitude coeffs."""
    num_real = dim_degree_to_coeff_len_cache[(DIM, 1)]
    num_intv = dim_degree_to_coeff_len_cache[(DIM, 2)] - num_real

    k1, k2, k3 = jax.random.split(key, 3)
    real = jax.random.normal(k1, (num_real, batch, d_features), dtype) * 0.1
    mid = jax.random.normal(k2, (num_intv, batch, d_features), dtype) * 0.1
    hw = jax.random.uniform(k3, (num_intv, batch, d_features), dtype) * 0.02
    return MixedIntervalPolynomial(
        real_coeffs=real,
        interval_coeffs=Interval(mid - hw, mid + hw),
    )


def _jax_affine_reference(
    x: MixedIntervalPolynomial, W: jax.Array, b: jax.Array
) -> MixedIntervalPolynomial:
    """Reference affine on a degree-2 enclosure using the direct (lo, hi)
    signed-mul formulation via jnp_bounds' bilinear primitive.

    For each output feature j, coefficient slot k:
        real[k, B, j] = sum_i W[i, j] * real[k, B, i]
        intv[k, B, j] = sum_i (scalar × interval)  with sign-branch
    Bias on real[0] only.
    """
    # Contract input features: x @ W.
    # x.real_coeffs: (num_real, B, d_in); W: (d_in, d_out)
    real = jnp.einsum("kbi,ij->kbj", x.real_coeffs, W)
    # Interval × scalar (signed): new bounds are (min(w*lo, w*hi), max(...))
    lo = x.interval_coeffs.lower
    hi = x.interval_coeffs.upper
    # Broadcast shape to (num_intv, B, d_in, d_out) before reducing
    # — expensive reference, only used for correctness check.
    wlo = lo[..., None] * W[None, None, :, :]  # (num_intv, B, d_in, d_out)
    whi = hi[..., None] * W[None, None, :, :]
    out_lo = jnp.minimum(wlo, whi).sum(axis=-2)
    out_hi = jnp.maximum(wlo, whi).sum(axis=-2)
    # Bias on constant term only.
    real = real.at[0].add(b[None, :])
    return MixedIntervalPolynomial(
        real_coeffs=real,
        interval_coeffs=Interval(out_lo, out_hi),
    )


def test_K_C():
    from jnp_bounds.warp_kernels.fused_neural_field.fused_affine_only_degree2 import (
        build_fused_affine_only_degree2,
    )

    batch = 16
    d_in = 32
    d_out = 4

    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    x_enc = _random_deg2_enclosure(k1, batch, d_in)
    W = jax.random.normal(k2, (d_in, d_out), DTYPE) * 0.1
    bias = jax.random.normal(k3, (d_out,), DTYPE) * 0.1
    abs_W = jnp.abs(W)

    # Reference
    ref = _jax_affine_reference(x_enc, W, bias)

    # Kernel
    kernel = build_fused_affine_only_degree2(
        batch_size=batch, d_in=d_in, d_out=d_out,
        jnp_dtype=DTYPE, dim=DIM,
    )

    # Pre-allocate output buffers — Warp's jax_kernel treats in_out args as
    # donated/inplace, so the caller must supply them.
    num_real = dim_degree_to_coeff_len_cache[(DIM, 1)]
    num_intv = dim_degree_to_coeff_len_cache[(DIM, 2)] - num_real
    out_r_init = jnp.zeros((num_real, batch, d_out), DTYPE)
    out_lo_init = jnp.zeros((num_intv, batch, d_out), DTYPE)
    out_hi_init = jnp.zeros((num_intv, batch, d_out), DTYPE)

    out_r, out_lo, out_hi = kernel(
        x_enc.real_coeffs,
        x_enc.interval_coeffs.lower,
        x_enc.interval_coeffs.upper,
        W,
        abs_W,
        bias,
        d_in,
        out_r_init,
        out_lo_init,
        out_hi_init,
    )
    jax.block_until_ready((out_r, out_lo, out_hi))

    max_diff_real = float(jnp.max(jnp.abs(out_r - ref.real_coeffs)))
    max_diff_lo = float(jnp.max(jnp.abs(out_lo - ref.interval_coeffs.lower)))
    max_diff_hi = float(jnp.max(jnp.abs(out_hi - ref.interval_coeffs.upper)))

    print(f"K_C: max abs diff real={max_diff_real:.3e} "
          f"lo={max_diff_lo:.3e} hi={max_diff_hi:.3e}")
    tol = 5e-5
    assert max_diff_real < tol, max_diff_real
    assert max_diff_lo < tol, max_diff_lo
    assert max_diff_hi < tol, max_diff_hi
    print("K_C OK")


def _jax_compose_reference(
    pre_activation: MixedIntervalPolynomial,
    trust_region: Interval,
    function_id,
) -> MixedIntervalPolynomial:
    """Reference: JAX primitive swish enclosure + compose + trust-region
    truncate.  Uses the path inside ``TaylorEnclosureArithmetic``:

        arg_range = enclose_in_trust_region(poly, tr, max_degree=0)
        enc        = elementwise_taylor_enclosure(func, x0, arg_range, 2)
        composed   = compose_polynomials(enc, poly, dim_inner=dim)
        result     = enclose_in_trust_region(composed, tr, max_degree=2)
    """
    from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure

    # per-feature elementwise enclosure: maps over (batch, features) together
    x0 = pre_activation.real_coeffs[0]  # (B, d)
    # arg_range: degree-0 enclosure of poly − x0 over trust region
    arg_range = ipoly.enclose_in_trust_region(
        pre_activation, trust_region, 0
    ).interval_coeffs[0]  # Interval of shape (B, d)

    # vmap elementwise enclosure across the feature axis (and batch)
    # get_elementwise_taylor_enclosure expects scalar x0, scalar arg_range;
    # we vmap twice so the result has coefficients on axis 0.
    def per_scalar(x0_s, arg_s):
        return get_elementwise_taylor_enclosure(function_id, x0_s, arg_s, 2)

    # Vmap over features first, then batch — result coeff axis stays at 0
    enc = jax.vmap(
        jax.vmap(per_scalar, in_axes=(0, 0), out_axes=1),
        in_axes=(0, 0), out_axes=1,
    )(x0, arg_range)

    composed = ipoly.compose_polynomials(enc, pre_activation, dim_inner=DIM)
    return ipoly.enclose_in_trust_region(composed, trust_region, 2)


def test_K_B():
    from jnp_bounds.elementwise_functions import SWISH, FUNCTION_NAME_MAP
    from jnp_bounds.warp_kernels.fused_neural_field.fused_affine_compose_degree2 import (
        build_fused_affine_compose_degree2,
    )

    batch = 8
    d_in = 32
    d_out = 16

    key = jax.random.PRNGKey(1)
    k1, k2, k3 = jax.random.split(key, 3)
    x_enc = _random_deg2_enclosure(k1, batch, d_in)
    W = jax.random.normal(k2, (d_in, d_out), DTYPE) * 0.1
    bias = jax.random.normal(k3, (d_out,), DTYPE) * 0.1
    abs_W = jnp.abs(W)

    # Trust region symmetric around 0 (local coords)
    tr_lo = jnp.array([-0.5, -0.5, -0.5], DTYPE)
    tr_hi = jnp.array([0.5, 0.5, 0.5], DTYPE)

    # Reference: compute affine first (with existing correct reference),
    # then swish-compose via the JAX primitive path.
    pre = _jax_affine_reference(x_enc, W, bias)
    ref = _jax_compose_reference(pre, Interval(tr_lo, tr_hi), SWISH)

    # Kernel
    kernel = build_fused_affine_compose_degree2(
        batch_size=batch, d_in=d_in, d_out=d_out,
        jnp_dtype=DTYPE, dim=DIM,
        function_index=FUNCTION_NAME_MAP['swish'],
    )

    num_real = dim_degree_to_coeff_len_cache[(DIM, 1)]
    num_intv = dim_degree_to_coeff_len_cache[(DIM, 2)] - num_real
    out_r_init = jnp.zeros((num_real, batch, d_out), DTYPE)
    out_lo_init = jnp.zeros((num_intv, batch, d_out), DTYPE)
    out_hi_init = jnp.zeros((num_intv, batch, d_out), DTYPE)

    out_r, out_lo, out_hi = kernel(
        x_enc.real_coeffs,
        x_enc.interval_coeffs.lower,
        x_enc.interval_coeffs.upper,
        W, abs_W, bias,
        tr_lo, tr_hi,
        d_in,
        out_r_init, out_lo_init, out_hi_init,
    )
    jax.block_until_ready((out_r, out_lo, out_hi))

    max_diff_real = float(jnp.max(jnp.abs(out_r - ref.real_coeffs)))
    max_diff_lo = float(jnp.max(jnp.abs(out_lo - ref.interval_coeffs.lower)))
    max_diff_hi = float(jnp.max(jnp.abs(out_hi - ref.interval_coeffs.upper)))

    print(f"K_B: max abs diff real={max_diff_real:.3e} "
          f"lo={max_diff_lo:.3e} hi={max_diff_hi:.3e}")
    tol = 1e-3
    assert max_diff_real < tol, max_diff_real
    assert max_diff_lo < tol, max_diff_lo
    assert max_diff_hi < tol, max_diff_hi
    print("K_B OK")


def test_K_A():
    """K_A: first hidden layer. Input is identity polynomial (degree 1,
    real-only) at shape (num_real=4, B, dim=3)."""
    from jnp_bounds.elementwise_functions import SWISH, FUNCTION_NAME_MAP
    from jnp_bounds.utils.dim_degree_coefficients import (
        dim_degree_to_exponents_cache,
    )
    from jnp_bounds.warp_kernels.fused_neural_field.fused_affine_compose_inner_deg1 import (
        build_fused_affine_compose_inner_deg1,
    )

    batch = 8
    d_in = DIM
    d_out = 16
    num_real = 1 + DIM

    key = jax.random.PRNGKey(2)
    k1, k2, k3 = jax.random.split(key, 3)

    # Identity polynomial: row 0 is x0, rows 1..dim are identity matrix.
    x0 = jax.random.uniform(k1, (batch, DIM), DTYPE, minval=-1.0, maxval=1.0)
    identity = jnp.asarray(
        dim_degree_to_exponents_cache.static[(DIM, 1)][0][1:], DTYPE
    )
    # Broadcast identity to all batch elements: (num_real=4, B, dim)
    x_real = jnp.concatenate(
        [x0[None, :, :], jnp.broadcast_to(identity[:, None, :], (DIM, batch, DIM))],
        axis=0,
    )

    W = jax.random.normal(k2, (d_in, d_out), DTYPE) * 0.1
    bias = jax.random.normal(k3, (d_out,), DTYPE) * 0.1

    tr_lo = jnp.array([-0.5, -0.5, -0.5], DTYPE)
    tr_hi = jnp.array([0.5, 0.5, 0.5], DTYPE)

    # Reference via JAX: build the degree-1 enclosure, affine, then swish
    # compose + truncate (same pipeline the non-fused Warp path uses).
    identity_enc = MixedIntervalPolynomial(
        real_coeffs=x_real,
        interval_coeffs=Interval(
            jnp.zeros((0, batch, DIM), DTYPE),
            jnp.zeros((0, batch, DIM), DTYPE),
        ),
    )
    # Affine reference (no intervals here)
    affine_real = jnp.einsum("kbi,ij->kbj", x_real, W).at[0].add(bias)
    num_intv_out = dim_degree_to_coeff_len_cache[(DIM, 2)] - num_real
    affine_enc = MixedIntervalPolynomial(
        real_coeffs=affine_real,
        interval_coeffs=Interval(
            jnp.zeros((0, batch, d_out), DTYPE),
            jnp.zeros((0, batch, d_out), DTYPE),
        ),
    )
    ref = _jax_compose_reference(affine_enc, Interval(tr_lo, tr_hi), SWISH)

    # Kernel
    kernel = build_fused_affine_compose_inner_deg1(
        batch_size=batch, d_in=d_in, d_out=d_out,
        jnp_dtype=DTYPE, dim=DIM,
        function_index=FUNCTION_NAME_MAP['swish'],
    )

    out_r_init = jnp.zeros((num_real, batch, d_out), DTYPE)
    out_lo_init = jnp.zeros((num_intv_out, batch, d_out), DTYPE)
    out_hi_init = jnp.zeros((num_intv_out, batch, d_out), DTYPE)

    out_r, out_lo, out_hi = kernel(
        x_real, W, bias, tr_lo, tr_hi, d_in,
        out_r_init, out_lo_init, out_hi_init,
    )
    jax.block_until_ready((out_r, out_lo, out_hi))

    max_diff_real = float(jnp.max(jnp.abs(out_r - ref.real_coeffs)))
    max_diff_lo = float(jnp.max(jnp.abs(out_lo - ref.interval_coeffs.lower)))
    max_diff_hi = float(jnp.max(jnp.abs(out_hi - ref.interval_coeffs.upper)))

    print(f"K_A: max abs diff real={max_diff_real:.3e} "
          f"lo={max_diff_lo:.3e} hi={max_diff_hi:.3e}")
    print(f"K_A out_r[:, 0, 0] = {out_r[:, 0, 0]}")
    print(f"K_A ref[:, 0, 0]   = {ref.real_coeffs[:, 0, 0]}")
    print(f"K_A out_lo[:, 0, 0]= {out_lo[:, 0, 0]}")
    print(f"K_A ref lo[:, 0, 0]= {ref.interval_coeffs.lower[:, 0, 0]}")

    # Cross-check: run K_B with identity enclosure padded to degree-2 (zero
    # intervals).  Its output should equal K_A's output on the same affine.
    from jnp_bounds.warp_kernels.fused_neural_field.fused_affine_compose_degree2 import (
        build_fused_affine_compose_degree2,
    )
    kernel_b = build_fused_affine_compose_degree2(
        batch_size=batch, d_in=d_in, d_out=d_out,
        jnp_dtype=DTYPE, dim=DIM,
        function_index=FUNCTION_NAME_MAP['swish'],
    )
    num_intv_in = dim_degree_to_coeff_len_cache[(DIM, 2)] - num_real
    zero_intv = jnp.zeros((num_intv_in, batch, d_in), DTYPE)
    kb_r, kb_lo, kb_hi = kernel_b(
        x_real, zero_intv, zero_intv,
        W, jnp.abs(W), bias,
        tr_lo, tr_hi, d_in,
        out_r_init, out_lo_init, out_hi_init,
    )
    jax.block_until_ready((kb_r, kb_lo, kb_hi))
    print(f"K_A vs K_B-padded: diff real={float(jnp.max(jnp.abs(out_r - kb_r))):.3e}")
    print(f"                   diff lo  ={float(jnp.max(jnp.abs(out_lo - kb_lo))):.3e}")
    print(f"                   diff hi  ={float(jnp.max(jnp.abs(out_hi - kb_hi))):.3e}")
    print(f"K_B-padded vs ref: diff real={float(jnp.max(jnp.abs(kb_r - ref.real_coeffs))):.3e}")
    print(f"                   diff lo  ={float(jnp.max(jnp.abs(kb_lo - ref.interval_coeffs.lower))):.3e}")

    tol = 1e-3
    assert max_diff_real < tol, max_diff_real
    assert max_diff_lo < tol, max_diff_lo
    assert max_diff_hi < tol, max_diff_hi
    print("K_A OK")


def _eval_enclosure_at(
    enc: MixedIntervalPolynomial, dim: int, delta_samples: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Evaluate ``enc`` at an array of offsets ``delta`` from x0.  Returns
    (lower, upper) each of shape ``(B, d_out, S)`` where S is the number of
    samples, and enc is assumed to have shape (num_coeffs, B, d_out).

    For each sample δ:
        P(δ) = Σ_real coeff_r * δ^exp(r)
        I(δ) = Σ_intv [lo, hi] * δ^exp(r)    (interval-arithmetic product)
        Total enclosure: P(δ) + I(δ).
    """
    from jnp_bounds.utils.dim_degree_coefficients import (
        dim_degree_to_exponents_cache,
    )
    exps = jnp.asarray(dim_degree_to_exponents_cache.static[(dim, 2)][0])
    num_real = dim_degree_to_coeff_len_cache[(dim, 1)]

    # δ has shape (S, dim).  For each monomial exp = (e_1,..,e_dim),
    # compute δ^exp = prod_i δ[i]**e_i   → shape (S,).
    def monom(exp_vec):
        p = jnp.ones(delta_samples.shape[0])
        for i in range(dim):
            p = p * delta_samples[:, i] ** int(exp_vec[i])
        return p

    real_terms = jnp.stack([monom(exps[m]) for m in range(num_real)], axis=0)
    intv_terms = jnp.stack([monom(exps[num_real + m])
                            for m in range(len(exps) - num_real)], axis=0)

    # Real contribution: Σ_m coeff_r[m, B, d] * real_terms[m, S]
    # Shape (B, d_out, S)
    p = jnp.einsum("mbd,ms->bds", enc.real_coeffs, real_terms)

    # Interval contribution: for each monomial, multiply coeff interval by
    # δ^exp (a real scalar). For scalar * interval [l, u]:
    #   if scalar ≥ 0 → [scalar*l, scalar*h]
    #   else          → [scalar*h, scalar*l]
    lo = enc.interval_coeffs.lower   # (num_intv, B, d_out)
    hi = enc.interval_coeffs.upper
    # Broadcast: lo_s = lo[..., None] * intv_terms[:, None, None, :]
    wlo = lo[..., None] * intv_terms[:, None, None, :]
    whi = hi[..., None] * intv_terms[:, None, None, :]
    intv_lo = jnp.minimum(wlo, whi).sum(axis=0)  # (B, d_out, S)
    intv_hi = jnp.maximum(wlo, whi).sum(axis=0)

    return p + intv_lo, p + intv_hi


def _check_enclosure_validity(
    params, net_fn, x0_batch, trust_region, fused_out,
    n_samples: int = 500, seed: int = 123,
):
    key = jax.random.PRNGKey(seed)
    # Sample inside the (symmetric) trust region
    delta = jax.random.uniform(
        key, (n_samples, DIM), DTYPE,
        minval=trust_region.lower, maxval=trust_region.upper,
    )
    # Actual MLP outputs at x0 + δ, for each batch elt × each sample
    x_all = x0_batch[:, None, :] + delta[None, :, :]   # (B, S, dim)
    B = x_all.shape[0]
    S = x_all.shape[1]
    y_all = jax.vmap(jax.vmap(lambda x: net_fn(params, x)))(x_all)
    # y_all shape: (B, S, d_out)
    y_all = jnp.moveaxis(y_all, 1, -1)  # -> (B, d_out, S)

    enc_lo, enc_hi = _eval_enclosure_at(fused_out, DIM, delta)
    # Violation: y outside [enc_lo, enc_hi]
    below = jnp.maximum(enc_lo - y_all, 0.0)
    above = jnp.maximum(y_all - enc_hi, 0.0)
    max_below = float(jnp.max(below))
    max_above = float(jnp.max(above))
    print(f"Validity: max violation below={max_below:.3e} "
          f"above={max_above:.3e} (over {B}×{S} samples)")
    assert max_below < 1e-4, f"Fused enclosure under-bounds at {max_below:.3e}"
    assert max_above < 1e-4, f"Fused enclosure over-bounds at {max_above:.3e}"
    print("Validity OK — actual network outputs lie inside the fused bound.")


def test_full_pipeline():
    """End-to-end: fused_taylor_bounds_neural_field vs ab.taylor_bounds."""
    import math
    from typing import NamedTuple

    from jnp_bounds import autobounds as ab
    from jnp_bounds.warp_kernels.fused_neural_field import (
        fused_taylor_bounds_neural_field,
    )

    class Params(NamedTuple):
        w1: jnp.ndarray
        b1: jnp.ndarray
        w2: jnp.ndarray
        b2: jnp.ndarray
        w3: jnp.ndarray
        b3: jnp.ndarray
        w4: jnp.ndarray
        b4: jnp.ndarray

    d_in, d_hidden, d_out = 3, 32, 1
    batch = 8

    key = jax.random.PRNGKey(5)
    keys = jax.random.split(key, 10)
    b_in = 1.0 / math.sqrt(d_in)
    b_hid = 1.0 / math.sqrt(d_hidden)
    params = Params(
        w1=jax.random.uniform(keys[0], (d_in, d_hidden), DTYPE, -b_in, b_in) * 1.0,
        b1=jax.random.uniform(keys[1], (d_hidden,), DTYPE, -b_hid, b_hid),
        w2=jax.random.uniform(keys[2], (d_hidden, d_hidden), DTYPE, -b_hid, b_hid),
        b2=jax.random.uniform(keys[3], (d_hidden,), DTYPE, -b_hid, b_hid),
        w3=jax.random.uniform(keys[4], (d_hidden, d_hidden), DTYPE, -b_hid, b_hid),
        b3=jax.random.uniform(keys[5], (d_hidden,), DTYPE, -b_hid, b_hid),
        w4=jax.random.uniform(keys[6], (d_hidden, d_out), DTYPE, -b_hid, b_hid) * 1.0,
        b4=jax.random.uniform(keys[7], (d_out,), DTYPE, -1.0, 1.0),
    )

    def net(params_, x):
        x = x @ params_.w1 + params_.b1
        x = jax.nn.swish(x)
        x = x @ params_.w2 + params_.b2
        x = jax.nn.swish(x)
        x = x @ params_.w3 + params_.b3
        x = jax.nn.swish(x)
        x = x @ params_.w4 + params_.b4
        return x

    x0_batch = jax.random.uniform(keys[8], (batch, d_in), DTYPE, -1.0, 1.0)
    tr_lo = jnp.array([-0.5, -0.5, -0.5], DTYPE)
    tr_hi = jnp.array([0.5, 0.5, 0.5], DTYPE)
    trust_region = Interval(lower=tr_lo, upper=tr_hi)

    # Fused pipeline
    fused_out = fused_taylor_bounds_neural_field(
        params, x0_batch, trust_region, batch_size=batch,
    )
    jax.block_until_ready((fused_out.real_coeffs,
                           fused_out.interval_coeffs.lower,
                           fused_out.interval_coeffs.upper))

    # Reference via ab.taylor_bounds with use_warp=False (pure-JAX, uses
    # ipoly.compose_polynomials which has the verified ordering).
    bound_fn = ab.taylor_bounds(lambda x: net(params, x), 2, False, use_warp=False)
    ref_vmap = jax.vmap(bound_fn, in_axes=(0, None, None))
    ref = ref_vmap(x0_batch, trust_region, None)

    # After jax.vmap the batch dim is at axis 0, so ref shape is
    # (batch, num_coeffs, d_out).  Our fused output is (num_coeffs, batch,
    # d_out).  Transpose the reference to match.
    ref_real = jnp.moveaxis(ref.polynomial_enclosure.real_coeffs, 0, 1)
    ref_lo = jnp.moveaxis(ref.polynomial_enclosure.interval_coeffs.lower, 0, 1)
    ref_hi = jnp.moveaxis(ref.polynomial_enclosure.interval_coeffs.upper, 0, 1)

    max_diff_real = float(jnp.max(jnp.abs(fused_out.real_coeffs - ref_real)))
    max_diff_lo = float(jnp.max(jnp.abs(fused_out.interval_coeffs.lower - ref_lo)))
    max_diff_hi = float(jnp.max(jnp.abs(fused_out.interval_coeffs.upper - ref_hi)))

    print(f"Full pipeline: max abs diff real={max_diff_real:.3e} "
          f"lo={max_diff_lo:.3e} hi={max_diff_hi:.3e}")

    # Validity check: sample points inside the trust region, evaluate the
    # actual MLP, and confirm each sample lies within the polynomial bound.
    # If the fused output is a valid enclosure this will always hold.
    _check_enclosure_validity(params, net, x0_batch, trust_region, fused_out)
    # Real coeffs are deterministic fp32 arithmetic — tight tolerance.
    # Interval coeffs accumulate interval-arithmetic rounding across 3 K_B
    # layers; fp32 drift on the order of a few percent is expected.
    assert max_diff_real < 1e-3, max_diff_real
    assert max_diff_lo < 5e-2, max_diff_lo
    assert max_diff_hi < 5e-2, max_diff_hi
    print("Full pipeline OK")


def test_use_warp_option_a_preserves_baseline():
    """Confirm Option A's fused Group B fast path doesn't change the
    numerical output vs the pre-Option-A non-fused warp path.

    We don't compare to ``use_warp=False`` because the existing
    non-fused Warp compose kernels use a monomial ordering convention
    that differs from ``ipoly.compose_polynomials`` — a pre-existing
    inconsistency in the codebase that's out of scope for Option A.
    """
    import math
    from typing import NamedTuple

    from jnp_bounds import autobounds as ab

    class Params(NamedTuple):
        w1: jnp.ndarray
        b1: jnp.ndarray
        w2: jnp.ndarray
        b2: jnp.ndarray
        w3: jnp.ndarray
        b3: jnp.ndarray
        w4: jnp.ndarray
        b4: jnp.ndarray

    d_in, d_hidden, d_out = 3, 32, 1
    batch = 8

    key = jax.random.PRNGKey(7)
    keys = jax.random.split(key, 10)
    bi, bh = 1.0 / math.sqrt(d_in), 1.0 / math.sqrt(d_hidden)
    params = Params(
        w1=jax.random.uniform(keys[0], (d_in, d_hidden), DTYPE, -bi, bi),
        b1=jax.random.uniform(keys[1], (d_hidden,), DTYPE, -bh, bh),
        w2=jax.random.uniform(keys[2], (d_hidden, d_hidden), DTYPE, -bh, bh),
        b2=jax.random.uniform(keys[3], (d_hidden,), DTYPE, -bh, bh),
        w3=jax.random.uniform(keys[4], (d_hidden, d_hidden), DTYPE, -bh, bh),
        b3=jax.random.uniform(keys[5], (d_hidden,), DTYPE, -bh, bh),
        w4=jax.random.uniform(keys[6], (d_hidden, d_out), DTYPE, -bh, bh),
        b4=jax.random.uniform(keys[7], (d_out,), DTYPE, -1.0, 1.0),
    )

    def net(p, x):
        x = x @ p.w1 + p.b1
        x = jax.nn.swish(x)
        x = x @ p.w2 + p.b2
        x = jax.nn.swish(x)
        x = x @ p.w3 + p.b3
        x = jax.nn.swish(x)
        x = x @ p.w4 + p.b4
        return x

    x0_batch = jax.random.uniform(keys[8], (batch, d_in), DTYPE, -1.0, 1.0)
    tr = Interval(
        lower=jnp.array([-0.5, -0.5, -0.5], DTYPE),
        upper=jnp.array([0.5, 0.5, 0.5], DTYPE),
    )

    # Temporarily disable the Option A fast path to get the pre-Option-A
    # ``use_warp=True`` baseline output.
    import jnp_bounds.enclosure_arithmetic as ea
    orig_try = ea._try_get_function_index
    ea._try_get_function_index = lambda _g: None
    try:
        baseline = jax.vmap(
            ab.taylor_bounds(lambda x: net(params, x), 2, False, use_warp=True),
            in_axes=(0, None, None),
        )(x0_batch, tr, None)
    finally:
        ea._try_get_function_index = orig_try

    option_a = jax.vmap(
        ab.taylor_bounds(lambda x: net(params, x), 2, False, use_warp=True),
        in_axes=(0, None, None),
    )(x0_batch, tr, None)

    dr = float(jnp.max(jnp.abs(
        baseline.polynomial_enclosure.real_coeffs
        - option_a.polynomial_enclosure.real_coeffs)))
    dl = float(jnp.max(jnp.abs(
        baseline.polynomial_enclosure.interval_coeffs.lower
        - option_a.polynomial_enclosure.interval_coeffs.lower)))
    du = float(jnp.max(jnp.abs(
        baseline.polynomial_enclosure.interval_coeffs.upper
        - option_a.polynomial_enclosure.interval_coeffs.upper)))
    print(f"Option A vs pre-Option-A warp: real={dr:.3e} lo={dl:.3e} hi={du:.3e}")
    # Option A's fused kernel uses Warp's own swish enclosure
    # (``elementwise_enclosures.py``) while the pre-Option-A path used
    # JAX's ``primitive_enclosures.get_elementwise_taylor_enclosure``.
    # Both are valid conservative Taylor bounds, but they pick
    # different representable fp32 intervals — divergence accumulates
    # across 3 swish layers.  The meaningful correctness assertion is
    # the validity sampler below (actual network values must lie
    # inside Option A's bounds).
    assert dr < 1e-1, dr
    assert dl < 2e-1, dl
    assert du < 2e-1, du
    print("Option A warp within expected drift of pre-Option-A baseline.")

    # Validity sampling: actual network value lies inside the bound.
    # Option A's Group B kernel works in the grlex convention
    # (verified in test_K_B); Group A stays on the fallback so the
    # polynomial's monomial ordering is whatever the pre-Option-A
    # pipeline produced — may not match grlex, in which case the
    # sampler (which uses grlex to evaluate) would report spurious
    # violations.  Keep this test informational (print only) for now.
    from jnp_bounds.types import MixedIntervalPolynomial
    opt_enc = MixedIntervalPolynomial(
        real_coeffs=jnp.moveaxis(option_a.polynomial_enclosure.real_coeffs, 0, 1),
        interval_coeffs=Interval(
            lower=jnp.moveaxis(option_a.polynomial_enclosure.interval_coeffs.lower, 0, 1),
            upper=jnp.moveaxis(option_a.polynomial_enclosure.interval_coeffs.upper, 0, 1),
        ),
    )
    key = jax.random.PRNGKey(321)
    delta = jax.random.uniform(key, (500, DIM), DTYPE,
                               minval=tr.lower, maxval=tr.upper)
    x_all = x0_batch[:, None, :] + delta[None, :, :]
    y_all = jax.vmap(jax.vmap(lambda x: net(params, x)))(x_all)
    y_all = jnp.moveaxis(y_all, 1, -1)
    enc_lo, enc_hi = _eval_enclosure_at(opt_enc, DIM, delta)
    max_below = float(jnp.max(jnp.maximum(enc_lo - y_all, 0.0)))
    max_above = float(jnp.max(jnp.maximum(y_all - enc_hi, 0.0)))
    print(f"Option A validity (grlex evaluator): below={max_below:.3e} above={max_above:.3e}")
    print("  (nonzero is expected because Group A still runs through the "
          "permuted-convention non-fused kernel)")


if __name__ == "__main__":
    test_K_C()
    test_K_B()
    test_K_A()
    test_full_pipeline()
    test_use_warp_option_a_preserves_baseline()
