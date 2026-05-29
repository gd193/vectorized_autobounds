"""Comprehensive unit tests for interval @ matrix multiplication.

`interval_arithmetic.matrix_multiplication` is the hot path for MLP
forward bounds. Coverage here:

  - Sign-pattern edge cases for `b`: all-positive, all-negative, mixed.
  - Validity via random sampling: every x in [a_lo, a_hi]:
    x @ b in [out_lo, out_hi].
  - Accumulation-depth scaling: K = 1, 4, 16, 64, 128.
  - All four `dimension_numbers` patterns the dispatcher accepts.
  - Batched (3D) inputs with non-default contraction axes.
  - Zero-width interval (point arithmetic) — output width = WIDEN_MATMUL
    pad only.
  - Plain (non-Interval) `a` passes through to `dot_general` unchanged.
  - Output dtype matches input dtype (no implicit fp32 promotion when
    inputs are fp64).
  - Output width is non-negative.

Every test runs at both `jnp.float32` and `jnp.float64`, with ulp
tolerances scaling by the dtype's machine epsilon and the dot-product
accumulation depth K (worst-case (2K + 8) ulps per element from
LU-form widening + dot-product rounding).

Tolerance discipline:
  - Per-element ulp scaling against `|a| @ |b|` (the WIDEN_MATMUL pad
    accumulates with the magnitude of `|a|`, not `|output|`).
  - Validity-sampling tolerance is K-ulps against `max(|truth|, eps)`.

Module-level `required_axes` gate enforces dtype coverage at
collection time.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax
import jax.numpy as jnp
# Enable x64 so fp64 dtype-axis tests can run alongside fp32. Must be set
# before any jax computation; conftest GPU pin still applies.
jax.config.update("jax_enable_x64", True)
import jax.lax
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval

from tests._helpers import assert_dtype


# Every test in this module collectively covers fp32 and fp64.
# Enforced at collection time by tests/conftest.py.
pytestmark = pytest.mark.required_axes(
    dtype={"float32", "float64"},
)


_DTYPES = [jnp.float32, jnp.float64]


# ─── helpers ─────────────────────────────────────────────────────────


_DEFAULT_DIM_NUMS = (((1,), (0,)), ((), ()))  # standard A @ B contract


def _np_dtype_for(jnp_dtype):
    """Map a jnp dtype to its numpy counterpart for casts."""
    if jnp_dtype == jnp.float64:
        return np.float64
    return np.float32


def _matmul_iv(a_lo, a_hi, b, dim_nums=_DEFAULT_DIM_NUMS, dtype=jnp.float32):
    """Run the LU-form matmul with consistent dtype on all inputs."""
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


def _assert_encloses_4corner(r, a_lo, a_hi, b, K, np_dtype):
    """LU output must enclose the 4-corner truth within K-ulp + widening
    slack. Slack scaled per element by |a| @ |b| (the WIDEN_MATMUL pad
    accumulates with magnitude of |a|, not |output|).

    Budget is (2K + 8) ulps in the dtype's eps."""
    truth_lo, truth_hi = _truth_4corner(a_lo, a_hi, b)
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)
    eps = np.finfo(np_dtype).eps
    abs_a = np.maximum(np.abs(a_lo), np.abs(a_hi))
    pad = (2 * K + 8) * eps * (abs_a @ np.abs(b))
    assert np.all(out_lo <= truth_lo + pad), (
        f"lower bound violation: max excess = "
        f"{np.max(out_lo - truth_lo - pad):.3e}")
    assert np.all(truth_hi - pad <= out_hi), (
        f"upper bound violation: max shortfall = "
        f"{np.max(truth_hi - pad - out_hi):.3e}")


# ─── sign-pattern edge cases (test enclosure, not equality) ─────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_all_positive_b_brackets_truth(dtype):
    """All `b > 0` → LU collapses to: out_lo ≈ a_lo @ b, out_hi ≈ a_hi @ b.
    Test that the result encloses the 4-corner truth (which equals
    [a_lo @ b, a_hi @ b] in this sign pattern)."""
    np_dtype = _np_dtype_for(dtype)
    K = 8
    rng = np.random.default_rng(0)
    a_lo = rng.normal(size=(2, K)).astype(np_dtype)
    a_hi = a_lo + rng.uniform(0.01, 0.05, (2, K)).astype(np_dtype)
    b = rng.uniform(0.1, 1.0, (K, 3)).astype(np_dtype)

    r = _matmul_iv(a_lo, a_hi, b, dtype=dtype)
    _assert_encloses_4corner(r, a_lo, a_hi, b, K, np_dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_all_negative_b_brackets_truth(dtype):
    """All `b < 0` → LU collapses to: out_lo ≈ a_hi @ b, out_hi ≈ a_lo @ b
    (sign-flip swap). Test enclosure with widening slack."""
    np_dtype = _np_dtype_for(dtype)
    K = 8
    rng = np.random.default_rng(1)
    a_lo = rng.normal(size=(2, K)).astype(np_dtype)
    a_hi = a_lo + rng.uniform(0.01, 0.05, (2, K)).astype(np_dtype)
    b = -rng.uniform(0.1, 1.0, (K, 3)).astype(np_dtype)

    r = _matmul_iv(a_lo, a_hi, b, dtype=dtype)
    _assert_encloses_4corner(r, a_lo, a_hi, b, K, np_dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_b_straddles_zero_brackets_truth(dtype):
    """Mixed-sign b is the general LU case: out_lo, out_hi each blend
    a_lo, a_hi entries depending on b's sign at each column. Confirm
    enclosure of the 4-corner truth."""
    np_dtype = _np_dtype_for(dtype)
    K = 16
    rng = np.random.default_rng(99)
    a_lo = rng.normal(size=(2, K)).astype(np_dtype) * np_dtype(0.1)
    a_hi = a_lo + rng.uniform(0.001, 0.01, (2, K)).astype(np_dtype)
    b = (rng.choice([-1.0, 1.0], (K, 3))
         * rng.uniform(0.5, 2.0, (K, 3))).astype(np_dtype)

    r = _matmul_iv(a_lo, a_hi, b, dtype=dtype)
    _assert_encloses_4corner(r, a_lo, a_hi, b, K, np_dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_zero_width_input_widening_only(dtype):
    """If a_lo == a_hi (point), the output's only width comes from
    WIDEN_MATMUL pad: width = 2 × pad @ |b| where pad = 2eps × |a|.
    So width ≤ 4eps × |a| @ |b| + O(K * eps) dot-product noise."""
    np_dtype = _np_dtype_for(dtype)
    K = 8
    rng = np.random.default_rng(2)
    a = rng.normal(size=(2, K)).astype(np_dtype)
    b = rng.normal(size=(K, 3)).astype(np_dtype)

    r = _matmul_iv(a, a, b, dtype=dtype)
    width = np.abs(np.asarray(r.upper) - np.asarray(r.lower))
    eps = np.finfo(np_dtype).eps
    # Worst-case width: 4eps × |a| @ |b| from widening, plus K-ulp
    # dot-product accumulation noise on each side.
    expected_max_width = (4 + 2 * K) * eps * (np.abs(a) @ np.abs(b))
    assert np.all(width <= expected_max_width), (
        f"point input width > pad bound:\n"
        f"  width = {width}\n  bound = {expected_max_width}")


# ─── validity via sampling ────────────────────────────────────────────


@pytest.mark.parametrize("K,n_samples", [(4, 100), (32, 50), (128, 20)])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_validity_random_sampling(dtype, K, n_samples):
    """The fundamental validity check: every `x in [a_lo, a_hi]` should
    satisfy `out_lo ≤ x @ b ≤ out_hi` per element.

    Tolerance is (K + 4) ulps on each side, scaled per element by
    max(|truth|, eps) so near-zero truths still get a sensible floor."""
    np_dtype = _np_dtype_for(dtype)
    rng = np.random.default_rng(K)
    B = 3
    a_lo = rng.normal(size=(B, K)).astype(np_dtype) * np_dtype(0.1)
    a_hi = a_lo + rng.uniform(0.001, 0.01, (B, K)).astype(np_dtype)
    b = rng.normal(size=(K, 4)).astype(np_dtype)

    r = _matmul_iv(a_lo, a_hi, b, dtype=dtype)
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)

    eps = np.finfo(np_dtype).eps
    for x in _sample_x_in_interval(a_lo, a_hi, n_samples, rng):
        truth = x @ b  # shape (B, 4)
        slop = (K + 4) * eps * np.maximum(np.abs(truth), eps)
        assert np.all(out_lo <= truth + slop), (
            f"K={K}, dtype={dtype}: lower bound violated, max excess = "
            f"{np.max(out_lo - truth - slop)}")
        assert np.all(truth - slop <= out_hi), (
            f"K={K}, dtype={dtype}: upper bound violated, max excess = "
            f"{np.max(truth - slop - out_hi)}")


# ─── accumulation-depth scaling ──────────────────────────────────────


@pytest.mark.parametrize("K", [1, 4, 16, 64])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_K_scaling_validity(dtype, K):
    """At any K, output encloses the 4-corner truth with widening slack
    that scales as (2K + 8) × eps × |a| @ |b|. The K=1 cell exercises
    the no-accumulation boundary (single fused multiply per output)."""
    np_dtype = _np_dtype_for(dtype)
    rng = np.random.default_rng(K * 7)
    a_lo = rng.normal(size=(1, K)).astype(np_dtype) * np_dtype(0.1)
    a_hi = a_lo + rng.uniform(0.001, 0.01, (1, K)).astype(np_dtype)
    b = rng.normal(size=(K, 1)).astype(np_dtype)

    r = _matmul_iv(a_lo, a_hi, b, dtype=dtype)
    _assert_encloses_4corner(r, a_lo, a_hi, b, K, np_dtype)


# ─── dimension_numbers variants ──────────────────────────────────────


@pytest.mark.parametrize("dim_nums,a_shape,b_shape,truth_op", [
    ((((1,), (0,)), ((), ())), (4, 8), (8, 6), "a @ b"),
    ((((0,), (0,)), ((), ())), (8, 4), (8, 6), "a.T @ b"),
    ((((1,), (1,)), ((), ())), (4, 8), (6, 8), "a @ b.T"),
    ((((0,), (1,)), ((), ())), (8, 4), (6, 8), "a.T @ b.T"),
])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_dimension_numbers_variants(dtype, dim_nums, a_shape,
                                           b_shape, truth_op):
    """The dispatcher fast-paths 4 dimension_number tuples. For each,
    verify the output encloses the 4-corner truth computed via direct
    `jax.lax.dot_general` (using the same contraction pattern)."""
    np_dtype = _np_dtype_for(dtype)
    rng = np.random.default_rng(hash(truth_op) & 0x7fff_ffff)
    a_lo = rng.normal(size=a_shape).astype(np_dtype) * np_dtype(0.1)
    a_hi = a_lo + rng.uniform(0.001, 0.01, a_shape).astype(np_dtype)
    b = rng.normal(size=b_shape).astype(np_dtype)

    r = _matmul_iv(a_lo, a_hi, b, dim_nums=dim_nums, dtype=dtype)

    b_pos = np.where(b > 0, b, 0.).astype(np_dtype)
    b_neg = np.where(b < 0, b, 0.).astype(np_dtype)

    def dg(x, y):
        return np.asarray(jax.lax.dot_general(
            jnp.asarray(x, dtype), jnp.asarray(y, dtype), dim_nums))

    truth_lo = dg(a_lo, b_pos) + dg(a_hi, b_neg)
    truth_hi = dg(a_hi, b_pos) + dg(a_lo, b_neg)
    K = a_shape[dim_nums[0][0][0]]
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)
    eps = np.finfo(np_dtype).eps
    abs_a = np.maximum(np.abs(a_lo), np.abs(a_hi))
    abs_prod = dg(abs_a, np.abs(b))
    pad = (2 * K + 8) * eps * abs_prod
    assert np.all(out_lo <= truth_lo + pad), (
        f"{truth_op} dtype={dtype}: lower bound violated")
    assert np.all(truth_hi - pad <= out_hi), (
        f"{truth_op} dtype={dtype}: upper bound violated")


# ─── batched 3D ───────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_3d_input_2d_weights(dtype):
    """Common in MLPs: input (K_coef, B, D_in) × weights (D_in, D_out).

    With dimension_numbers=(((2,), (0,)), ((), ())), the contraction is
    along the last axis of `a` and the first of `b`. Output shape is
    (K_coef, B, D_out). Validity is checked by sampling from the input
    interval — every sample's exact product must lie in the enclosure."""
    np_dtype = _np_dtype_for(dtype)
    K_coef, B, D_in, D_out = 6, 4, 8, 5
    rng = np.random.default_rng(11)
    a_lo = rng.normal(size=(K_coef, B, D_in)).astype(np_dtype) * np_dtype(0.1)
    a_hi = a_lo + rng.uniform(0.001, 0.01,
                              (K_coef, B, D_in)).astype(np_dtype)
    b = rng.normal(size=(D_in, D_out)).astype(np_dtype)

    r = _matmul_iv(a_lo, a_hi, b, dim_nums=(((2,), (0,)), ((), ())),
                   dtype=dtype)
    assert r.lower.shape == (K_coef, B, D_out)
    assert r.upper.shape == (K_coef, B, D_out)

    eps = np.finfo(np_dtype).eps
    for x in _sample_x_in_interval(a_lo, a_hi, 30, rng):
        truth = x @ b
        slop = (D_in + 4) * eps * np.maximum(np.abs(truth), eps)
        assert np.all(np.asarray(r.lower) <= truth + slop)
        assert np.all(truth - slop <= np.asarray(r.upper))


# ─── output width non-negativity ─────────────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_output_width_nonnegative(dtype):
    """For any valid input interval (a_lo ≤ a_hi), out_hi ≥ out_lo per
    element. The LU split + WIDEN_MATMUL pad must never invert the
    output bracket."""
    np_dtype = _np_dtype_for(dtype)
    rng = np.random.default_rng(13)
    a_lo = rng.normal(size=(3, 8)).astype(np_dtype)
    a_hi = a_lo + rng.uniform(0, 0.1, (3, 8)).astype(np_dtype)
    b = rng.normal(size=(8, 4)).astype(np_dtype)
    r = _matmul_iv(a_lo, a_hi, b, dtype=dtype)
    width = np.asarray(r.upper) - np.asarray(r.lower)
    assert np.all(width >= -np.finfo(np_dtype).tiny), (
        f"negative width: min = {np.min(width)}")


# ─── plain array passthrough (non-Interval a) ─────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_plain_array_a_passes_through(dtype):
    """When `a` is a plain array (not an Interval), the function must
    delegate to `jax.lax.dot_general` and return a bare array — no
    widening, no LU split. Exact match expected (single fused
    contraction, n_ulp = K)."""
    np_dtype = _np_dtype_for(dtype)
    K = 8
    rng = np.random.default_rng(42)
    a = rng.normal(size=(3, K)).astype(np_dtype)
    b = rng.normal(size=(K, 2)).astype(np_dtype)

    out = ia.matrix_multiplication(
        jnp.asarray(a, dtype), jnp.asarray(b, dtype),
        dimension_numbers=_DEFAULT_DIM_NUMS,
    )

    # Should be a plain array, not an Interval.
    assert not isinstance(out, Interval), (
        f"expected bare array passthrough, got Interval: {type(out)}")

    # Compare to a direct dot_general on the same dtype — exact match
    # modulo final-bit rounding (no widening applied on the array path).
    expected = np.asarray(jax.lax.dot_general(
        jnp.asarray(a, dtype), jnp.asarray(b, dtype),
        _DEFAULT_DIM_NUMS))
    actual = np.asarray(out)
    eps = np.finfo(np_dtype).eps
    tol = K * eps * np.maximum(np.abs(expected), eps)
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    assert np.all(diff <= tol), (
        f"passthrough mismatch dtype={dtype}: max diff = {np.max(diff):.3e}, "
        f"max tol = {np.max(tol):.3e}")


# ─── dtype preservation ───────────────────────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_output_dtype_preserved(dtype):
    """Output Interval's lower/upper must carry the input dtype — no
    silent promotion to fp64 or downcast to fp32."""
    np_dtype = _np_dtype_for(dtype)
    K = 4
    rng = np.random.default_rng(7)
    a_lo = rng.normal(size=(2, K)).astype(np_dtype)
    a_hi = a_lo + rng.uniform(0.01, 0.05, (2, K)).astype(np_dtype)
    b = rng.normal(size=(K, 3)).astype(np_dtype)

    r = _matmul_iv(a_lo, a_hi, b, dtype=dtype)
    assert_dtype(r.lower, dtype, msg=f"lower dtype mismatch: ")
    assert_dtype(r.upper, dtype, msg=f"upper dtype mismatch: ")
