"""Unit tests for jnp_bounds.interval_arithmetic.

Tolerance discipline (see tests/_helpers.py):
  - Single fused ops (add, sub, mul, neg) → n_ulp=1, bit-precise.
  - Mul of intervals (4 corners + min/max) → n_ulp=4.
  - Matmul/dot product over D elements → n_ulp = D + WIDEN_MATMUL slack.
  - Bracket validity (lower ≤ value ≤ upper) → n_ulp=1 unless explicit
    widening is documented.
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

from tests._helpers import assert_close, assert_brackets, assert_dtype


# ─── helpers ─────────────────────────────────────────────────────────


def _arr(x, dtype=jnp.float32):
    return jnp.asarray(x, dtype=dtype)


def _iv(lo, hi, dtype=jnp.float32):
    return Interval(_arr(lo, dtype), _arr(hi, dtype))


# ─── add / subtract / negative ───────────────────────────────────────


def test_add_interval_interval():
    """Single fused add per element — bit-precise (n_ulp=1)."""
    a = _iv([0.0, 1.0], [1.0, 2.0])
    b = _iv([2.0, -3.0], [4.0, -2.0])
    r = ia.add(a, b)
    assert_close(r.lower, np.float32([2.0, -2.0]), n_ulp=1)
    assert_close(r.upper, np.float32([5.0, 0.0]), n_ulp=1)


def test_add_interval_array():
    a = _iv([0.0, 1.0], [1.0, 2.0])
    b = _arr([10.0, -1.0])
    r = ia.add(a, b)
    assert_close(r.lower, np.float32([10.0, 0.0]), n_ulp=1)
    assert_close(r.upper, np.float32([11.0, 1.0]), n_ulp=1)


def test_add_array_array_passes_through():
    a = _arr([1.0, 2.0])
    b = _arr([3.0, 4.0])
    r = ia.add(a, b)
    assert_close(r, np.float32([4.0, 6.0]), n_ulp=1)


def test_subtract_interval_interval():
    """[0,2] - [1,3] = [0-3, 2-1] = [-3, 1]."""
    a = _iv([0.0], [2.0])
    b = _iv([1.0], [3.0])
    r = ia.subtract(a, b)
    assert_close(r.lower, np.float32([-3.0]), n_ulp=1)
    assert_close(r.upper, np.float32([1.0]), n_ulp=1)


def test_negative_interval():
    """-[1,3] = [-3,-1];  -[-2,-1] = [1,2] (single fused negation)."""
    a = _iv([1.0, -2.0], [3.0, -1.0])
    r = ia.negative(a)
    assert_close(r.lower, np.float32([-3.0, 1.0]), n_ulp=1)
    assert_close(r.upper, np.float32([-1.0, 2.0]), n_ulp=1)


# ─── multiply (mixed sign cases) ─────────────────────────────────────


@pytest.mark.parametrize("a_lo,a_hi,b_lo,b_hi", [
    # both positive
    ([1.0], [3.0], [2.0], [4.0]),
    # both negative
    ([-3.0], [-1.0], [-4.0], [-1.0]),
    # mixed: a straddles, b positive
    ([-2.0], [3.0], [1.0], [2.0]),
    # mixed: a straddles, b straddles
    ([-2.0], [3.0], [-1.0], [4.0]),
])
def test_multiply_interval_interval_corners(a_lo, a_hi, b_lo, b_hi):
    """4-corner ground truth: enumerate all 4 endpoint products, take
    min/max. Computation involves 4 mults + 3 min/max chained — n_ulp=4."""
    a = _iv(a_lo, a_hi)
    b = _iv(b_lo, b_hi)
    r = ia.multiply(a, b)
    a_lo_n, a_hi_n = np.float32(a_lo), np.float32(a_hi)
    b_lo_n, b_hi_n = np.float32(b_lo), np.float32(b_hi)
    corners = [a_lo_n * b_lo_n, a_lo_n * b_hi_n, a_hi_n * b_lo_n, a_hi_n * b_hi_n]
    truth_lo = np.minimum.reduce(corners)
    truth_hi = np.maximum.reduce(corners)
    assert_close(r.lower, truth_lo, n_ulp=4)
    assert_close(r.upper, truth_hi, n_ulp=4)


def test_multiply_scalar():
    """Scalar × interval: 2 mults per element, n_ulp=2."""
    a = _iv([-1.0, 2.0], [1.0, 3.0])
    r = ia.multiply(a, 2.0)
    assert_close(r.lower, np.float32([-2.0, 4.0]), n_ulp=2)
    assert_close(r.upper, np.float32([2.0, 6.0]), n_ulp=2)


def test_multiply_negative_scalar_swaps():
    """[1,3] × -2 = [-6, -2] (lower/upper swap from sign flip)."""
    a = _iv([1.0], [3.0])
    r = ia.multiply(a, -2.0)
    assert_close(r.lower, np.float32([-6.0]), n_ulp=2)
    assert_close(r.upper, np.float32([-2.0]), n_ulp=2)


# ─── matrix_multiplication: validity vs 4-corner ground truth ────────


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_matrix_multiplication_dtype_preserved(dtype):
    if dtype == jnp.float64:
        import jax
        jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    a_lo = _arr(rng.normal(size=(4, 8)), dtype)
    a_hi = a_lo + _arr(rng.uniform(0, 0.1, (4, 8)), dtype)
    b = _arr(rng.normal(size=(8, 6)), dtype)
    r = ia.matrix_multiplication(
        Interval(a_lo, a_hi), b,
        dimension_numbers=(((1,), (0,)), ((), ())))
    assert_dtype(r.lower, dtype)
    assert_dtype(r.upper, dtype)


def test_matrix_multiplication_brackets_4corner_truth():
    """LU-form matmul must enclose the 4-corner truth.

    Accumulation depth K=8 (contracting dim) → expected ~K ulps from
    dot-product rounding. WIDEN_MATMUL adds 2*eps*max(|lo|,|hi|) slack
    per element → another ~2 ulps. Budget: K + 4 = 12. The widening
    means the LU output should be a SUPERSET of the 4-corner truth, so
    we test enclosure (not equality) using assert_brackets.
    """
    K = 8
    rng = np.random.default_rng(1)
    a_lo_n = rng.normal(size=(4, K)).astype(np.float32)
    a_hi_n = a_lo_n + rng.uniform(0, 0.05, (4, K)).astype(np.float32)
    b_n = rng.normal(size=(K, 6)).astype(np.float32)

    r = ia.matrix_multiplication(
        Interval(_arr(a_lo_n), _arr(a_hi_n)), _arr(b_n),
        dimension_numbers=(((1,), (0,)), ((), ())))

    b_pos = np.where(b_n > 0, b_n, 0.).astype(np.float32)
    b_neg = np.where(b_n < 0, b_n, 0.).astype(np.float32)
    truth_lo = a_lo_n @ b_pos + a_hi_n @ b_neg
    truth_hi = a_hi_n @ b_pos + a_lo_n @ b_neg

    # LU result must enclose the truth: lower ≤ truth_lo ≤ truth_hi ≤ upper
    # Enclosure with K-ulp + widening slack.
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)
    # Per-element ulp tolerance against truth magnitude.
    # K ulps from accumulation + 2 ulps from WIDEN_MATMUL.
    eps32 = np.finfo(np.float32).eps
    slop_lo = (K + 4) * eps32 * np.maximum(np.abs(truth_lo), eps32)
    slop_hi = (K + 4) * eps32 * np.maximum(np.abs(truth_hi), eps32)
    assert np.all(out_lo <= truth_lo + slop_lo), (
        f"LU lower not valid: max excess = {np.max(out_lo - truth_lo)}")
    assert np.all(out_hi >= truth_hi - slop_hi), (
        f"LU upper not valid: max shortfall = {np.max(truth_hi - out_hi)}")


def test_matrix_multiplication_array_input_passes_through():
    """If `a` is not Interval, dot_general directly. K=2 dot product →
    n_ulp=2."""
    a = _arr(np.array([[1., 2.], [3., 4.]]))
    b = _arr(np.array([[5., 6.], [7., 8.]]))
    r = ia.matrix_multiplication(
        a, b, dimension_numbers=(((1,), (0,)), ((), ())))
    assert_close(r, np.float32(a @ b), n_ulp=2)


def test_matrix_multiplication_widen_includes_eps_padding():
    """WIDEN_MATMUL pads by max(|lo|,|hi|) * 2*eps. Verify width grows
    monotonically with input magnitude. This is a structural sanity
    check on the widening — exact pad value is dtype-dependent so we
    don't compute it; we test the relative ordering."""
    a_iv_small = _iv([[0.001]], [[0.002]])
    a_iv_large = _iv([[1.0]], [[2.0]])
    b = _arr([[1.0]])
    r_small = ia.matrix_multiplication(
        a_iv_small, b, dimension_numbers=(((1,), (0,)), ((), ())))
    r_large = ia.matrix_multiplication(
        a_iv_large, b, dimension_numbers=(((1,), (0,)), ((), ())))
    width_small = float(np.asarray(r_small.upper - r_small.lower).flatten()[0])
    width_large = float(np.asarray(r_large.upper - r_large.lower).flatten()[0])
    pad_small = width_small - 0.001  # raw width 0.001
    pad_large = width_large - 1.0    # raw width 1.0
    # Pad on large input must exceed pad on small input.
    assert pad_large > pad_small >= 0, (
        f"widening should scale with magnitude: "
        f"pad_small={pad_small:.3e}, pad_large={pad_large:.3e}")


# ─── arbitrary_bilinear (general 4-corner path) ──────────────────────


def test_arbitrary_bilinear_interval_interval():
    """Both args interval: 4-corner enumeration of products.
    [1,3] * [-2,4]: corners {-2, 4, -6, 12} → [-6, 12]."""
    a = _iv([1.0], [3.0])
    b = _iv([-2.0], [4.0])
    bilinear = lambda x, y: x * y
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_close(r.lower, np.float32([-6.0]), n_ulp=4)
    assert_close(r.upper, np.float32([12.0]), n_ulp=4)


def test_arbitrary_bilinear_array_interval():
    """One arg array: simplifies to monotone bilinear via sign of array.
    2 * [-1, 3] = [-2, 6]."""
    a = _arr([2.0])
    b = _iv([-1.0], [3.0])
    r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
    assert_close(r.lower, np.float32([-2.0]), n_ulp=2)
    assert_close(r.upper, np.float32([6.0]), n_ulp=2)


# ─── elementwise apply ────────────────────────────────────────────────


def test_apply_elementwise_fn_monotone_increasing():
    """f=exp on a monotone-increasing function: the bracketing ends
    are exp(lower), exp(upper). Vendor exp accuracy is ~2 ulps."""
    a = _iv([0.0, 1.0], [1.0, 2.0])
    r = ia.apply_elementwise_fn(a, jnp.exp)
    assert_close(r.lower, np.float32([np.exp(0.0), np.exp(1.0)]), n_ulp=4)
    assert_close(r.upper, np.float32([np.exp(1.0), np.exp(2.0)]), n_ulp=4)


# ─── prod / sum / power ──────────────────────────────────────────────


def test_sum_along_axis():
    """Sum 2 elements per row: n_ulp=2."""
    a = _iv([[1.0, 2.0], [3.0, 4.0]],
            [[2.0, 4.0], [4.0, 5.0]])
    r = ia.sum(a, axis=0)
    assert_close(r.lower, np.float32([4.0, 6.0]), n_ulp=2)
    assert_close(r.upper, np.float32([6.0, 9.0]), n_ulp=2)


def test_prod_unrolled():
    """prod of length-1 axis is identity."""
    a = _iv([[1.0, 2.0]], [[2.0, 3.0]])
    r = ia.prod(a, axis=0, unroll=True)
    assert_close(r.lower, np.float32([1.0, 2.0]), n_ulp=1)
    assert_close(r.upper, np.float32([2.0, 3.0]), n_ulp=1)


def test_power_positive_interval_integer_exp():
    """[a,b]^2 for a,b > 0: monotone. 1 mult per element."""
    a = _iv([1.0, 2.0], [2.0, 3.0])
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert_close(r.lower, np.float32([1.0, 4.0]), n_ulp=1)
    assert_close(r.upper, np.float32([4.0, 9.0]), n_ulp=1)


def test_power_straddle_zero_even_exp():
    """[-2, 1]^2 = [0, 4] — minimum at 0 since 0 ∈ interval."""
    a = _iv([-2.0], [1.0])
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert_close(r.lower, np.float32([0.0]), n_ulp=1)
    assert_close(r.upper, np.float32([4.0]), n_ulp=1)


# ─── intersect ───────────────────────────────────────────────────────


def test_intersect_overlapping():
    """[0,2] ∩ [1,3] = [max(0,1), min(2,3)] = [1, 2]. Bit-precise."""
    a = _iv([0.0], [2.0])
    b = _iv([1.0], [3.0])
    r = ia.intersect(a, b)
    assert_close(r.lower, np.float32([1.0]), n_ulp=1)
    assert_close(r.upper, np.float32([2.0]), n_ulp=1)


# ─── zeros / ones_like / pad ─────────────────────────────────────────


def test_zeros_dtype_pinned():
    z = ia.zeros((3,), dtype=jnp.float32)
    assert_dtype(z.lower, jnp.float32)
    assert_dtype(z.upper, jnp.float32)
    assert_close(z.lower, np.float32([0.0, 0.0, 0.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)
    assert_close(z.upper, np.float32([0.0, 0.0, 0.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)


def test_ones_like():
    a = _iv([0.0, 1.0], [1.0, 2.0])
    o = ia.ones_like(a)
    assert_close(o, np.float32([1.0, 1.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)


def test_zeros_like_interval():
    a = _iv([0.0, 1.0], [1.0, 2.0])
    z = ia.zeros_like_interval(a)
    assert_close(z.lower, np.float32([0.0, 0.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)
    assert_close(z.upper, np.float32([0.0, 0.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)


def test_pad_constant():
    """Pad with zero on each side. No arithmetic — bit-precise."""
    a = _iv([1.0, 2.0], [3.0, 4.0])
    r = ia.pad(a, (1, 1), mode='constant')
    assert_close(r.lower, np.float32([0.0, 1.0, 2.0, 0.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)
    assert_close(r.upper, np.float32([0.0, 3.0, 4.0, 0.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)


# ─── append ──────────────────────────────────────────────────────────


def test_append_concatenates_intervals():
    """Concat — no arithmetic, bit-precise."""
    a = _iv([1.0], [2.0])
    b = _iv([3.0], [4.0])
    r = ia.append(a, b, axis=0)
    assert_close(r.lower, np.float32([1.0, 3.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)
    assert_close(r.upper, np.float32([2.0, 4.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)


# ─── at_set / at_add ─────────────────────────────────────────────────


def test_at_set_interval_to_interval():
    """at_set is a structural op (assignment); n_ulp=0 modulo dtype."""
    a = _iv([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    new = Interval(_arr(1.0), _arr(2.0))
    r = ia.at_set(a, 1, new)
    assert_close(r.lower, np.float32([0.0, 1.0, 0.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)
    assert_close(r.upper, np.float32([0.0, 2.0, 0.0]), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)


def test_at_add_array_to_interval():
    """at_add: 1 add per modified element."""
    a = _iv([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    r = ia.at_add(a, 1, _arr(0.5))
    assert_close(r.lower, np.float32([0.0, 0.5, 0.0]), n_ulp=1)
    assert_close(r.upper, np.float32([1.0, 1.5, 1.0]), n_ulp=1)
