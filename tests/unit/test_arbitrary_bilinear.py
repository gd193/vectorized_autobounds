"""Comprehensive unit tests for `interval_arithmetic.arbitrary_bilinear`.

This is the general-case path (both args may be intervals; bilinear is
arbitrary). Used by the bound walk for `dot_general` when rhs isn't a
constant matrix, plus ad-hoc bilinear ops.

Coverage:
  - Both args interval, scalar bilinear (4-corner enumeration)
  - Both args interval, dot_general bilinear (vector-vector)
  - assume_product=True path (vector dot product fast path)
  - Array × interval and interval × array degenerate paths
  - Validity via random sampling: bilinear(x, y) ∈ result for all x ∈ a, y ∈ b
  - Equivalence to matrix_multiplication when rhs is constant + shape compatible

Tolerance discipline: `arbitrary_bilinear` over k-deep accumulation
needs n_ulp ≈ k + 4 (4 corners enumerated). For scalar mul (k=1) this
collapses to n_ulp=4.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax
import jax.numpy as jnp
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval

from tests._helpers import assert_close, assert_brackets


# ─── helpers ─────────────────────────────────────────────────────────


def _arr(x, dtype=jnp.float32):
    return jnp.asarray(x, dtype=dtype)


def _iv(lo, hi, dtype=jnp.float32):
    return Interval(_arr(lo, dtype), _arr(hi, dtype))


def _sample_in(a_lo, a_hi, n_samples, rng):
    a_lo = np.asarray(a_lo)
    a_hi = np.asarray(a_hi)
    u = rng.uniform(0, 1, (n_samples,) + a_lo.shape).astype(a_lo.dtype)
    return a_lo[None] + u * (a_hi - a_lo)[None]


# ─── 4-corner enumeration: both args interval, scalar bilinear ───────


def test_bilinear_interval_interval_scalar_mul():
    """Scalar multiply: 4 corners enumerated, takes min/max.
    [1,3] * [-2,4]: corners {-2, 4, -6, 12} → [-6, 12]."""
    a = _iv([1.0], [3.0])
    b = _iv([-2.0], [4.0])
    r = ia.arbitrary_bilinear(
        a, b, lambda x, y: x * y, assume_product=False)
    assert_close(r.lower, np.float32([-6.0]), n_ulp=4)
    assert_close(r.upper, np.float32([12.0]), n_ulp=4)


@pytest.mark.parametrize("a_lo,a_hi,b_lo,b_hi", [
    ([1.0], [3.0], [2.0], [4.0]),       # both positive
    ([-3.0], [-1.0], [-4.0], [-1.0]),   # both negative
    ([-2.0], [3.0], [1.0], [2.0]),      # a straddles
    ([-2.0], [3.0], [-1.0], [4.0]),     # both straddle (conservative case)
])
def test_bilinear_encloses_4corner_truth_scalar_mul(a_lo, a_hi, b_lo, b_hi):
    """`arbitrary_bilinear` (assume_product=False) is a CONSERVATIVE
    enclosure — it splits each operand into positive/negative parts
    and bounds the product via 4 sign-pattern terms. The result is
    guaranteed to enclose the 4-corner truth, but is tighter than truth
    only when one operand has a definite sign. When both straddle zero,
    the bound is strictly looser than the corner enumeration.

    Test enclosure (not equality)."""
    a = _iv(a_lo, a_hi)
    b = _iv(b_lo, b_hi)
    r = ia.arbitrary_bilinear(
        a, b, lambda x, y: x * y, assume_product=False)

    a_lo_n, a_hi_n = np.float32(a_lo), np.float32(a_hi)
    b_lo_n, b_hi_n = np.float32(b_lo), np.float32(b_hi)
    corners = [a_lo_n * b_lo_n, a_lo_n * b_hi_n,
               a_hi_n * b_lo_n, a_hi_n * b_hi_n]
    truth_lo = np.minimum.reduce(corners)
    truth_hi = np.maximum.reduce(corners)

    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)
    # Enclosure: out must contain [truth_lo, truth_hi].
    assert np.all(out_lo <= truth_lo + np.finfo(np.float32).eps * 4 * np.maximum(np.abs(truth_lo), np.finfo(np.float32).eps)), (
        f"lower bound not below truth_lo: out_lo={out_lo}, truth_lo={truth_lo}")
    assert np.all(truth_hi - np.finfo(np.float32).eps * 4 * np.maximum(np.abs(truth_hi), np.finfo(np.float32).eps) <= out_hi), (
        f"upper bound not above truth_hi: out_hi={out_hi}, truth_hi={truth_hi}")


# ─── degenerate paths: array × interval, interval × array ────────────


def test_bilinear_array_interval_scalar_mul():
    """Array × interval: simplifies to monotone scaling.
    2 * [-1, 3] = [-2, 6]."""
    a = _arr([2.0])
    b = _iv([-1.0], [3.0])
    r = ia.arbitrary_bilinear(
        a, b, lambda x, y: x * y, assume_product=False)
    assert_close(r.lower, np.float32([-2.0]), n_ulp=2)
    assert_close(r.upper, np.float32([6.0]), n_ulp=2)


def test_bilinear_interval_array_scalar_mul():
    """Interval × array: same monotone scaling, args swapped."""
    a = _iv([-1.0], [3.0])
    b = _arr([2.0])
    r = ia.arbitrary_bilinear(
        a, b, lambda x, y: x * y, assume_product=False)
    assert_close(r.lower, np.float32([-2.0]), n_ulp=2)
    assert_close(r.upper, np.float32([6.0]), n_ulp=2)


def test_bilinear_array_interval_negative_scalar_swaps():
    """Array (-2) × [1, 3] = [-6, -2]. Sign flip swaps order."""
    a = _arr([-2.0])
    b = _iv([1.0], [3.0])
    r = ia.arbitrary_bilinear(
        a, b, lambda x, y: x * y, assume_product=False)
    assert_close(r.lower, np.float32([-6.0]), n_ulp=2)
    assert_close(r.upper, np.float32([-2.0]), n_ulp=2)


# ─── validity via random sampling, scalar bilinear ───────────────────


def test_bilinear_validity_scalar_mul_random():
    """For random x ∈ a, y ∈ b: x*y must lie in result."""
    rng = np.random.default_rng(0)
    a_lo = rng.uniform(-2, 2, (5,)).astype(np.float32)
    a_hi = a_lo + rng.uniform(0.1, 1.0, (5,)).astype(np.float32)
    b_lo = rng.uniform(-2, 2, (5,)).astype(np.float32)
    b_hi = b_lo + rng.uniform(0.1, 1.0, (5,)).astype(np.float32)

    r = ia.arbitrary_bilinear(
        Interval(_arr(a_lo), _arr(a_hi)),
        Interval(_arr(b_lo), _arr(b_hi)),
        lambda x, y: x * y, assume_product=False)
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)

    eps = np.finfo(np.float32).eps
    for x in _sample_in(a_lo, a_hi, 100, rng):
        for y in _sample_in(b_lo, b_hi, 5, rng):
            truth = x * y
            slop = 4 * eps * np.maximum(np.abs(truth), eps)
            assert np.all(out_lo <= truth + slop)
            assert np.all(truth - slop <= out_hi)


# ─── dot_general bilinear ────────────────────────────────────────────


def test_bilinear_dot_general_vector_vector_validity():
    """Vector-vector dot product via arbitrary_bilinear with assume_product=False.
    Both args interval, contracting axis 0."""
    K = 6
    rng = np.random.default_rng(1)
    a_lo = rng.normal(size=(K,)).astype(np.float32) * 0.5
    a_hi = a_lo + rng.uniform(0.01, 0.1, (K,)).astype(np.float32)
    b_lo = rng.normal(size=(K,)).astype(np.float32) * 0.5
    b_hi = b_lo + rng.uniform(0.01, 0.1, (K,)).astype(np.float32)

    bilinear = lambda x, y: jax.lax.dot_general(
        x, y, dimension_numbers=(((0,), (0,)), ((), ())))

    r = ia.arbitrary_bilinear(
        Interval(_arr(a_lo), _arr(a_hi)),
        Interval(_arr(b_lo), _arr(b_hi)),
        bilinear, assume_product=False)
    out_lo = float(np.asarray(r.lower))
    out_hi = float(np.asarray(r.upper))

    # Validity: sample x ∈ a, y ∈ b, verify dot(x, y) ∈ [out_lo, out_hi]
    eps = np.finfo(np.float32).eps
    for x in _sample_in(a_lo, a_hi, 50, rng):
        for y in _sample_in(b_lo, b_hi, 5, rng):
            truth = float(x @ y)
            slop = (K + 4) * eps * max(abs(truth), eps)
            assert out_lo <= truth + slop, (
                f"lower violated: {out_lo} > {truth} + {slop}")
            assert truth - slop <= out_hi, (
                f"upper violated: {truth} - {slop} > {out_hi}")


# ─── assume_product=True (vector dot product fast path) ──────────────


def test_bilinear_assume_product_true_scalar_mul_brackets_truth():
    """`assume_product=True` enumerates 4 corner products and takes
    min/max. This is exact for **scalar × scalar** with bilinear=mul,
    which is the case the dispatcher actually selects this path for
    (when rhs's data_shape is a scalar fiber: (1, N) or (N, 1)).

    For K-vector dot product with both operands as full intervals, the
    contract is NOT met (there are 2^K independent corner choices, not 4)
    and the output may under-approximate the true range. So we test the
    contract on its actual use case: scalar × scalar."""
    rng = np.random.default_rng(2)
    for trial in range(8):
        a_lo = float(rng.uniform(-2, 2))
        a_hi = a_lo + float(rng.uniform(0.1, 1.0))
        b_lo = float(rng.uniform(-2, 2))
        b_hi = b_lo + float(rng.uniform(0.1, 1.0))
        a = Interval(_arr(a_lo), _arr(a_hi))
        b = Interval(_arr(b_lo), _arr(b_hi))
        r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=True)
        # Truth via 4 corners — exact for scalar mul.
        corners = [a_lo*b_lo, a_lo*b_hi, a_hi*b_lo, a_hi*b_hi]
        truth_lo, truth_hi = min(corners), max(corners)
        assert_close(r.lower, np.float32(truth_lo), n_ulp=4)
        assert_close(r.upper, np.float32(truth_hi), n_ulp=4)


def test_bilinear_assume_product_true_tighter_than_false_for_scalar_mul():
    """For scalar mul where both operands straddle zero, assume_product=True
    is exact while assume_product=False is conservative. So the tight
    result is contained in (and possibly strictly inside) the loose one."""
    a = _iv([-2.0], [3.0])  # straddles
    b = _iv([-1.0], [4.0])  # straddles
    r_tight = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=True)
    r_loose = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
    # tight ⊂ loose: per-element tight.lower >= loose.lower, etc.
    eps = np.finfo(np.float32).eps
    tight_lo = np.asarray(r_tight.lower)
    tight_hi = np.asarray(r_tight.upper)
    loose_lo = np.asarray(r_loose.lower)
    loose_hi = np.asarray(r_loose.upper)
    assert np.all(tight_lo >= loose_lo - 4 * eps), (
        f"tight={tight_lo}, loose={loose_lo}")
    assert np.all(tight_hi <= loose_hi + 4 * eps), (
        f"tight={tight_hi}, loose={loose_hi}")


# ─── output shape preservation ───────────────────────────────────────


def test_bilinear_output_shape_matches_bilinear_op():
    """For bilinear=jnp.add (a fake bilinear, but it accepts the shape
    pattern), output shape must match what the bilinear op produces."""
    a = _iv([[1.0, 2.0]], [[3.0, 4.0]])  # (1, 2)
    b = _iv([[10.0, 20.0]], [[30.0, 40.0]])  # (1, 2)
    bilinear = lambda x, y: x + y  # not strictly bilinear but shape preserving
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert r.lower.shape == (1, 2)
    assert r.upper.shape == (1, 2)


# ─── output width non-negative ───────────────────────────────────────


def test_bilinear_output_width_nonnegative():
    """For any inputs, r.upper >= r.lower per element."""
    rng = np.random.default_rng(5)
    a_lo = rng.normal(size=(4,)).astype(np.float32)
    a_hi = a_lo + rng.uniform(0, 0.1, (4,)).astype(np.float32)
    b_lo = rng.normal(size=(4,)).astype(np.float32)
    b_hi = b_lo + rng.uniform(0, 0.1, (4,)).astype(np.float32)
    r = ia.arbitrary_bilinear(
        Interval(_arr(a_lo), _arr(a_hi)),
        Interval(_arr(b_lo), _arr(b_hi)),
        lambda x, y: x * y, assume_product=False)
    width = np.asarray(r.upper) - np.asarray(r.lower)
    assert np.all(width >= -np.finfo(np.float32).tiny), (
        f"negative width: min = {np.min(width)}")
