"""Comprehensive unit tests for interval @ matrix multiplication.

`interval_arithmetic.matrix_multiplication` is the hot path for MLP
forward bounds. Coverage here:

  - Sign-pattern edge cases for `b`: all-positive, all-negative, mixed.
  - Validity via random sampling: ∀ x ∈ [a_lo, a_hi]: x @ b ∈ [out_lo, out_hi].
  - Accumulation-depth scaling: K = 4, 32, 128.
  - All four `dimension_numbers` patterns the dispatcher accepts.
  - Batched (3D) inputs.
  - Zero-width interval (point arithmetic) — output width = WIDEN_MATMUL
    pad only.

Tolerance discipline: per-element ulp-scaled, with budgets matching the
worst-case dot-product accumulation depth K and ~2 ulps from
WIDEN_MATMUL.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax.numpy as jnp
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval

from tests._helpers import assert_close, assert_dtype


# ─── helpers ─────────────────────────────────────────────────────────


_DEFAULT_DIM_NUMS = (((1,), (0,)), ((), ()))  # standard A @ B contract


def _matmul_iv(a_lo, a_hi, b, dim_nums=_DEFAULT_DIM_NUMS, dtype=jnp.float32):
    """Run the LU-form matmul with consistent dtype."""
    return ia.matrix_multiplication(
        Interval(jnp.asarray(a_lo, dtype), jnp.asarray(a_hi, dtype)),
        jnp.asarray(b, dtype),
        dimension_numbers=dim_nums,
    )


def _truth_4corner(a_lo, a_hi, b):
    """4-corner ground truth for [a_lo, a_hi] @ b (b constant matrix).

    Returns (truth_lo, truth_hi)."""
    b = np.asarray(b)
    b_pos = np.where(b > 0, b, 0.).astype(b.dtype)
    b_neg = np.where(b < 0, b, 0.).astype(b.dtype)
    return (a_lo @ b_pos + a_hi @ b_neg,
            a_hi @ b_pos + a_lo @ b_neg)


def _sample_x_in_interval(a_lo, a_hi, n_samples, rng):
    """Sample n_samples points uniformly in the box [a_lo, a_hi]."""
    a_lo = np.asarray(a_lo)
    a_hi = np.asarray(a_hi)
    u = rng.uniform(0, 1, (n_samples,) + a_lo.shape).astype(a_lo.dtype)
    return a_lo[None] + u * (a_hi - a_lo)[None]


# ─── sign-pattern edge cases (test enclosure, not equality) ─────────


def _assert_encloses_4corner(r, a_lo, a_hi, b, K):
    """LU output must enclose the 4-corner truth within K-ulp + widening
    slack. Slack scaled per element by |a| @ |b| (the WIDEN_MATMUL pad
    accumulates with magnitude of |a|, not |output|)."""
    truth_lo, truth_hi = _truth_4corner(a_lo, a_hi, b)
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)
    eps = np.finfo(np.float32).eps
    # Pad ~ 2 * eps * |a| × |b| accumulated over K (WIDEN_MATMUL).
    # K ulps from dot-product accumulation. Budget is generous: 2K + 8.
    abs_a = np.maximum(np.abs(a_lo), np.abs(a_hi))
    pad = (2 * K + 8) * eps * (abs_a @ np.abs(b))
    assert np.all(out_lo <= truth_lo + pad), (
        f"lower bound violation: max excess = "
        f"{np.max(out_lo - truth_lo - pad):.3e}")
    assert np.all(truth_hi - pad <= out_hi), (
        f"upper bound violation: max shortfall = "
        f"{np.max(truth_hi - pad - out_hi):.3e}")


def test_matmul_all_positive_b_brackets_truth():
    """All `b > 0` → LU collapses to: out_lo ≈ a_lo @ b, out_hi ≈ a_hi @ b.
    Test that the result encloses the 4-corner truth (which equals
    [a_lo @ b, a_hi @ b] in this sign pattern)."""
    K = 8
    rng = np.random.default_rng(0)
    a_lo = rng.normal(size=(2, K)).astype(np.float32)
    a_hi = a_lo + rng.uniform(0.01, 0.05, (2, K)).astype(np.float32)
    b = rng.uniform(0.1, 1.0, (K, 3)).astype(np.float32)

    r = _matmul_iv(a_lo, a_hi, b)
    _assert_encloses_4corner(r, a_lo, a_hi, b, K)


def test_matmul_all_negative_b_brackets_truth():
    """All `b < 0` → LU collapses to: out_lo ≈ a_hi @ b, out_hi ≈ a_lo @ b
    (sign-flip swap). Test enclosure with widening slack."""
    K = 8
    rng = np.random.default_rng(1)
    a_lo = rng.normal(size=(2, K)).astype(np.float32)
    a_hi = a_lo + rng.uniform(0.01, 0.05, (2, K)).astype(np.float32)
    b = -rng.uniform(0.1, 1.0, (K, 3)).astype(np.float32)

    r = _matmul_iv(a_lo, a_hi, b)
    _assert_encloses_4corner(r, a_lo, a_hi, b, K)


def test_matmul_zero_width_input_widening_only():
    """If a_lo == a_hi (point), the output's only width comes from
    WIDEN_MATMUL pad: width = 2 × pad @ |b| where pad = 2eps × |a|.
    So width ≤ 4 × eps × |a| @ |b|."""
    K = 8
    rng = np.random.default_rng(2)
    a = rng.normal(size=(2, K)).astype(np.float32)
    b = rng.normal(size=(K, 3)).astype(np.float32)

    r = _matmul_iv(a, a, b)
    width = np.abs(np.asarray(r.upper) - np.asarray(r.lower))
    eps = np.finfo(np.float32).eps
    # Worst-case width from widening: 4 × eps × |a| @ |b|.  Plus a small
    # buffer for fp32 dot-product rounding inside the widening computation.
    expected_max_width = (4 + 2 * K) * eps * (np.abs(a) @ np.abs(b))
    assert np.all(width <= expected_max_width), (
        f"point input width > pad bound:\n"
        f"  width = {width}\n  bound = {expected_max_width}")


# ─── validity via sampling ────────────────────────────────────────────


@pytest.mark.parametrize("K,n_samples", [(4, 100), (32, 50), (128, 20)])
def test_matmul_validity_random_sampling(K, n_samples):
    """The fundamental validity check: every `x ∈ [a_lo, a_hi]` should
    satisfy `out_lo ≤ x @ b ≤ out_hi` per element.

    Tolerance is K-ulp + 4 (widening) on each side, scaled per element."""
    rng = np.random.default_rng(K)  # different seed per K
    B = 3
    a_lo = rng.normal(size=(B, K)).astype(np.float32) * 0.1
    a_hi = a_lo + rng.uniform(0.001, 0.01, (B, K)).astype(np.float32)
    b = rng.normal(size=(K, 4)).astype(np.float32)

    r = _matmul_iv(a_lo, a_hi, b)
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)

    eps = np.finfo(np.float32).eps
    for x in _sample_x_in_interval(a_lo, a_hi, n_samples, rng):
        truth = x @ b  # shape (B, 4)
        slop = (K + 4) * eps * np.maximum(np.abs(truth), eps)
        assert np.all(out_lo <= truth + slop), (
            f"K={K}: lower bound violated, max excess = "
            f"{np.max(out_lo - truth - slop)}")
        assert np.all(truth - slop <= out_hi), (
            f"K={K}: upper bound violated, max excess = "
            f"{np.max(truth - slop - out_hi)}")


def test_matmul_validity_with_b_straddling_zero():
    """b with mixed signs is the general LU case — sample to confirm."""
    K = 16
    rng = np.random.default_rng(3)
    a_lo = rng.normal(size=(2, K)).astype(np.float32) * 0.1
    a_hi = a_lo + rng.uniform(0.001, 0.01, (2, K)).astype(np.float32)
    # mix of positive and negative entries
    b = rng.choice([-1.0, 1.0], (K, 3)).astype(np.float32) * \
        rng.uniform(0.5, 2.0, (K, 3)).astype(np.float32)

    r = _matmul_iv(a_lo, a_hi, b)
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)

    eps = np.finfo(np.float32).eps
    for x in _sample_x_in_interval(a_lo, a_hi, 50, rng):
        truth = x @ b
        slop = (K + 4) * eps * np.maximum(np.abs(truth), eps)
        assert np.all(out_lo <= truth + slop)
        assert np.all(truth - slop <= out_hi)


# ─── accumulation-depth scaling ──────────────────────────────────────


@pytest.mark.parametrize("K", [1, 4, 16, 64])
def test_matmul_K_scaling_validity(K):
    """At any K, output encloses the 4-corner truth with widening slack
    that scales as 2K × eps × |a| @ |b|."""
    rng = np.random.default_rng(K * 7)
    a_lo = rng.normal(size=(1, K)).astype(np.float32) * 0.1
    a_hi = a_lo + rng.uniform(0.001, 0.01, (1, K)).astype(np.float32)
    b = rng.normal(size=(K, 1)).astype(np.float32)

    r = _matmul_iv(a_lo, a_hi, b)
    _assert_encloses_4corner(r, a_lo, a_hi, b, K)


# ─── dimension_numbers variants ──────────────────────────────────────


@pytest.mark.parametrize("dim_nums,a_shape,b_shape,truth_op", [
    ((((1,), (0,)), ((), ())), (4, 8), (8, 6), "a @ b"),
    ((((0,), (0,)), ((), ())), (8, 4), (8, 6), "a.T @ b"),
    ((((1,), (1,)), ((), ())), (4, 8), (6, 8), "a @ b.T"),
    ((((0,), (1,)), ((), ())), (8, 4), (6, 8), "a.T @ b.T"),
])
def test_matmul_dimension_numbers_variants(dim_nums, a_shape, b_shape, truth_op):
    """The dispatcher fast-paths 4 dimension_number tuples. For each,
    verify the output encloses the 4-corner truth computed via direct
    dot_general (fp32 throughout — no x64 needed)."""
    import jax.lax
    rng = np.random.default_rng(hash(truth_op) & 0x7fff_ffff)
    a_lo = rng.normal(size=a_shape).astype(np.float32) * 0.1
    a_hi = a_lo + rng.uniform(0.001, 0.01, a_shape).astype(np.float32)
    b = rng.normal(size=b_shape).astype(np.float32)

    r = _matmul_iv(a_lo, a_hi, b, dim_nums=dim_nums)

    b_pos = np.where(b > 0, b, 0.).astype(np.float32)
    b_neg = np.where(b < 0, b, 0.).astype(np.float32)

    def dg(x, y):
        return np.asarray(jax.lax.dot_general(jnp.asarray(x), jnp.asarray(y), dim_nums))

    truth_lo = dg(a_lo, b_pos) + dg(a_hi, b_neg)
    truth_hi = dg(a_hi, b_pos) + dg(a_lo, b_neg)
    K = a_shape[dim_nums[0][0][0]]
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)
    eps = np.finfo(np.float32).eps
    abs_a = np.maximum(np.abs(a_lo), np.abs(a_hi))
    # |a| @ |b| via the same contraction pattern
    abs_prod = dg(abs_a, np.abs(b))
    pad = (2 * K + 8) * eps * abs_prod
    assert np.all(out_lo <= truth_lo + pad), (
        f"{truth_op}: lower bound violated")
    assert np.all(truth_hi - pad <= out_hi), (
        f"{truth_op}: upper bound violated")


# ─── batched 3D ───────────────────────────────────────────────────────


def test_matmul_3d_input_2d_weights():
    """Common in MLPs: input (K_coef, B, D_in) × weights (D_in, D_out).

    With dimension_numbers=(((2,), (0,)), ((), ())), the contraction is
    along the last axis of `a` and the first of `b`. Output shape is
    (K_coef, B, D_out)."""
    K_coef, B, D_in, D_out = 6, 4, 8, 5
    rng = np.random.default_rng(11)
    a_lo = rng.normal(size=(K_coef, B, D_in)).astype(np.float32) * 0.1
    a_hi = a_lo + rng.uniform(0.001, 0.01,
                              (K_coef, B, D_in)).astype(np.float32)
    b = rng.normal(size=(D_in, D_out)).astype(np.float32)

    r = _matmul_iv(a_lo, a_hi, b, dim_nums=(((2,), (0,)), ((), ())))
    assert r.lower.shape == (K_coef, B, D_out)
    assert r.upper.shape == (K_coef, B, D_out)

    # Validity sample
    eps = np.finfo(np.float32).eps
    for x in _sample_x_in_interval(a_lo, a_hi, 30, rng):
        truth = x @ b
        slop = (D_in + 4) * eps * np.maximum(np.abs(truth), eps)
        assert np.all(np.asarray(r.lower) <= truth + slop)
        assert np.all(truth - slop <= np.asarray(r.upper))


# ─── output width is non-negative and consistent ─────────────────────


def test_matmul_output_width_nonnegative():
    """For any valid input interval, out_hi >= out_lo per element."""
    rng = np.random.default_rng(13)
    a_lo = rng.normal(size=(3, 8)).astype(np.float32)
    a_hi = a_lo + rng.uniform(0, 0.1, (3, 8)).astype(np.float32)
    b = rng.normal(size=(8, 4)).astype(np.float32)
    r = _matmul_iv(a_lo, a_hi, b)
    width = np.asarray(r.upper) - np.asarray(r.lower)
    assert np.all(width >= -np.finfo(np.float32).tiny), (
        f"negative width: min = {np.min(width)}")
