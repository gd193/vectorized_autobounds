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


# ─── Parameterized coverage mirroring upstream google/autobound ──────
#
# Upstream's interval_arithmetic_test.py exercises each op across the
# {scalar, array} × {value, interval} cross-product. We mirror those
# parameterizations for the ops our API exposes, plus add the cases
# upstream covers that we were missing (fractional exponent, all 9 sign
# combinations for scalar-interval mul, vectorized sign-cross).


# ─── add: scalar/scalar, scalar/interval, array shapes ───────────────


def _eq_or_iv(x):
    """Coerce a tuple `(lo, hi)` to an Interval; pass through arrays."""
    if isinstance(x, tuple):
        return _iv(np.atleast_1d(x[0]), np.atleast_1d(x[1]))
    return _arr(np.atleast_1d(x))


def _expected(x):
    """Coerce expected: tuple → (lo_array, hi_array); array → array."""
    if isinstance(x, tuple):
        return np.atleast_1d(np.float32(x[0])), np.atleast_1d(np.float32(x[1]))
    return np.atleast_1d(np.float32(x))


def _check_result(r, expected):
    """Compare result against expected; handle Interval-vs-array."""
    if isinstance(expected, tuple):
        lo_e, hi_e = expected
        assert_close(r.lower, lo_e, n_ulp=1)
        assert_close(r.upper, hi_e, n_ulp=1)
    else:
        assert_close(r, expected, n_ulp=1)


@pytest.mark.parametrize("a,b,expected", [
    # scalar interval + scalar interval
    ((1, 2), (10, 20), (11, 22)),
    # scalar + scalar interval
    (1, (10, 20), (11, 21)),
    # scalar interval + scalar
    ((1, 2), 10, (11, 12)),
    # scalar + scalar
    (1, 10, 11),
    # scalar + array
    (10, np.array([1, 2]), np.array([11, 12])),
    # array + scalar
    (np.array([1, 2]), 10, np.array([11, 12])),
    # array interval + array
    (
        (np.array([1, 2]), np.array([3, 4])),
        np.array([10, 20]),
        (np.array([11, 22]), np.array([13, 24])),
    ),
    # array + array interval
    (
        np.array([10, 20]),
        (np.array([1, 2]), np.array([3, 4])),
        (np.array([11, 22]), np.array([13, 24])),
    ),
    # array interval + array interval
    (
        (np.array([1, 2]), np.array([3, 4])),
        (np.array([10, 20]), np.array([30, 40])),
        (np.array([11, 22]), np.array([33, 44])),
    ),
])
def test_add_full_cross_product(a, b, expected):
    """Full {scalar,array} × {value,interval} cross product, mirroring
    upstream test_add."""
    a_in = _eq_or_iv(a)
    b_in = _eq_or_iv(b)
    e = _expected(expected)
    r = ia.add(a_in, b_in)
    _check_result(r, e)


# ─── subtract: full cross product ────────────────────────────────────


@pytest.mark.parametrize("a,b,expected", [
    ((10, 20), (1, 2), (8, 19)),
    (10, (1, 2), (8, 9)),
    ((10, 20), 1, (9, 19)),
    (10, 1, 9),
    (10, np.array([1, 2]), np.array([9, 8])),
    (np.array([10, 20]), 1, np.array([9, 19])),
    (
        (np.array([10, 20]), np.array([30, 40])),
        np.array([1, 2]),
        (np.array([9, 18]), np.array([29, 38])),
    ),
    (
        np.array([10, 20]),
        (np.array([1, 2]), np.array([3, 4])),
        (np.array([7, 16]), np.array([9, 18])),
    ),
    (
        (np.array([10, 20]), np.array([30, 40])),
        (np.array([1, 2]), np.array([3, 4])),
        (np.array([7, 16]), np.array([29, 38])),
    ),
])
def test_subtract_full_cross_product(a, b, expected):
    """Mirrors upstream test_subtract — 9 cases."""
    a_in = _eq_or_iv(a)
    b_in = _eq_or_iv(b)
    e = _expected(expected)
    r = ia.subtract(a_in, b_in)
    _check_result(r, e)


# ─── negative: scalar, array, array interval ─────────────────────────


@pytest.mark.parametrize("a,expected", [
    ((1, 2), (-2, -1)),
    (np.array([-1, 2]), np.array([1, -2])),
    (
        (np.array([-1, 2]), np.array([10, 20])),
        (np.array([-10, -20]), np.array([1, -2])),
    ),
])
def test_negative_full_cross_product(a, expected):
    """Mirrors upstream test_negative."""
    a_in = _eq_or_iv(a)
    e = _expected(expected)
    r = ia.negative(a_in)
    _check_result(r, e)


# ─── multiply: 9 sign combinations + cross product ───────────────────


@pytest.mark.parametrize("a,b,expected", [
    # scalar × scalar interval / scalar interval × scalar / scalar × scalar
    (2, 5, 10),
    ((2, 3), 5, (10, 15)),
    (2, (5, 7), (10, 14)),
    # array × array (elementwise mult)
    (np.array([2, 3]), np.array([5, 7]), np.array([10, 21])),
    # array × scalar interval — broadcast: each scalar interval entry
    # multiplied by each array element. Upstream returns shape (2,) tuple.
    (
        np.array([2, 3]),
        (5, 7),
        (np.array([10, 15]), np.array([14, 21])),
    ),
    (
        (5, 7),
        np.array([2, 3]),
        (np.array([10, 15]), np.array([14, 21])),
    ),
    # All 9 sign combinations for scalar interval × scalar interval
    ((2, 3), (5, 7), (10, 21)),         # +× +
    ((-3, -2), (5, 7), (-21, -10)),     # − × +
    ((-2, 3), (5, 7), (-14, 21)),       # straddle × +
    ((2, 3), (-7, -5), (-21, -10)),     # +× −
    ((-3, -2), (-7, -5), (10, 21)),     # − × −
    ((-2, 3), (-7, -5), (-21, 14)),     # straddle × −
    ((2, 3), (-5, 7), (-15, 21)),       # +× straddle
    ((-3, -2), (-5, 7), (-21, 15)),     # − × straddle
    ((-2, 3), (-5, 7), (-15, 21)),      # straddle × straddle (multiply uses tight 4-corner)
])
def test_multiply_full_cross_product(a, b, expected):
    """Mirrors upstream test_multiply — 14 cases covering
    {scalar, array} × {value, interval} plus all 9 sign combinations
    for scalar-interval × scalar-interval."""
    a_in = _eq_or_iv(a)
    b_in = _eq_or_iv(b)
    e = _expected(expected)
    r = ia.multiply(a_in, b_in)
    _check_result(r, e)


def test_multiply_vectorized_9_sign_combinations():
    """Single test exercising all 9 sign combinations as elements of a
    length-9 array. Upstream `test_multiply` final case."""
    a = _iv(
        np.array([2, -3, -2, 2, -3, -2, 2, -3, -2], np.float32),
        np.array([3, -2, 3, 3, -2, 3, 3, -2, 3], np.float32),
    )
    b = _iv(
        np.array([5, 5, 5, -7, -7, -7, -5, -5, -5], np.float32),
        np.array([7, 7, 7, -5, -5, -5, 7, 7, 7], np.float32),
    )
    r = ia.multiply(a, b)
    expected_lo = np.float32(
        [10, -21, -14, -21, 10, -21, -15, -21, -15])
    expected_hi = np.float32(
        [21, -10, 21, -10, 21, 14, 21, 15, 21])
    assert_close(r.lower, expected_lo, n_ulp=4)
    assert_close(r.upper, expected_hi, n_ulp=4)


# ─── power: positive/negative bases × even/odd exponents ─────────────


@pytest.mark.parametrize("a,exponent,expected", [
    # straddle × even = [0, max(a^n)]
    ((-2.0, 3.0), 2, (0.0, 9.0)),
    # positive × even = monotone
    ((2.0, 3.0), 2, (4.0, 9.0)),
    # negative × even = [min(|a|^n), max(|a|^n)] (signs flipped)
    ((-3.0, -2.0), 2, (4.0, 9.0)),
    # straddle × odd = monotone (preserves sign)
    ((-2.0, 3.0), 3, (-8.0, 27.0)),
    # positive × odd = monotone
    ((2.0, 3.0), 3, (8.0, 27.0)),
    # negative × odd = monotone (negative throughout)
    ((-3.0, -2.0), 3, (-27.0, -8.0)),
])
def test_power_integer_exponents(a, exponent, expected):
    """Mirrors upstream test_power positive/negative × even/odd cases."""
    a_in = _eq_or_iv(a)
    e_lo, e_hi = _expected(expected)
    r = ia.power(a_in, jnp.asarray(exponent, dtype=jnp.int32))
    assert_close(r.lower, e_lo, n_ulp=2)
    assert_close(r.upper, e_hi, n_ulp=2)


def test_power_vectorized_array_form():
    """Single test exercising 3 sign patterns simultaneously:
       [-2, 3]^2 = [0, 9]   (straddle)
       [ 2, 3]^2 = [4, 9]   (positive)
       [-3, -2]^2 = [4, 9]  (negative — sign flip swaps)
    Upstream test_power last case."""
    a = _iv(np.float32([-2.0, 2.0, -3.0]),
            np.float32([3.0, 3.0, -2.0]))
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert_close(r.lower, np.float32([0.0, 4.0, 4.0]), n_ulp=2)
    assert_close(r.upper, np.float32([9.0, 9.0, 9.0]), n_ulp=2)


# ─── arbitrary_bilinear: dot and matmul bilinears ────────────────────


def test_arbitrary_bilinear_dot_intervals():
    """Bilinear=dot product on two interval vectors. Upstream:
    [(2,3), (5,7)] · [(11,13), (17,19)] = (61, 218).

    Truth via 4-corner enumeration of the dot products: each component-
    wise mul has 4 sign-combinations of the bounds, then sum. Lower
    bound is sum of per-element minimums of the corner products."""
    a = _iv(np.float32([2, 3]), np.float32([5, 7]))
    b = _iv(np.float32([11, 13]), np.float32([17, 19]))
    bilinear = lambda x, y: jnp.dot(x, y)
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    # Upstream expected (61, 218) — but `arbitrary_bilinear` is
    # conservative when both args straddle zero; here both are strictly
    # positive so the sign-pattern split is exact. n_ulp=4 + 2 ulps for
    # the K=2 sum.
    assert_close(r.lower, np.float32(61.0), n_ulp=6)
    assert_close(r.upper, np.float32(218.0), n_ulp=6)


def test_arbitrary_bilinear_matmul_diag_intervals():
    """Bilinear=matmul, both args interval-valued diagonal matrices.
    diag([2,3]) @ [11,13] = [22, 39].
    diag([5,7]) @ [17,19] = [85, 133].
    Upstream test_arbitrary_bilinear case."""
    a_lo = jnp.diag(_arr([2, 3]))
    a_hi = jnp.diag(_arr([5, 7]))
    b_lo = _arr([11, 13])
    b_hi = _arr([17, 19])
    bilinear = lambda x, y: jnp.matmul(x, y)
    r = ia.arbitrary_bilinear(
        Interval(a_lo, a_hi), Interval(b_lo, b_hi),
        bilinear, assume_product=False)
    assert_close(r.lower, np.float32([22, 39]), n_ulp=4)
    assert_close(r.upper, np.float32([85, 133]), n_ulp=4)


def test_arbitrary_bilinear_array_array():
    """Both args plain arrays — no interval, bilinear evaluates directly.
    Upstream `assert_interval_equal` handles point intervals."""
    a = _arr(np.ones((1, 3)))
    b = _arr(np.ones((3,)))
    bilinear = lambda x, y: jnp.tensordot(x, y, axes=1)
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_close(r, np.float32([3.0]), n_ulp=2)


def test_arbitrary_bilinear_tensordot_array_interval():
    """Tensordot bilinear, array × interval. Upstream case:
    np.ones((1,3)) tensordot ([0,1,1] interval) = [0, 3]."""
    a = _arr(np.ones((1, 3)))
    b = Interval(_arr(np.zeros(3)), _arr(np.ones(3)))
    bilinear = lambda x, y: jnp.tensordot(x, y, axes=1)
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_close(r.lower, np.float32([0.0]), n_ulp=4)
    assert_close(r.upper, np.float32([3.0]), n_ulp=4)


def test_arbitrary_bilinear_tensordot_interval_array():
    """Tensordot bilinear, interval × array. Symmetric to the above."""
    a = Interval(_arr(np.zeros((1, 3))), _arr(np.ones((1, 3))))
    b = _arr(np.ones(3))
    bilinear = lambda x, y: jnp.tensordot(x, y, axes=1)
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_close(r.lower, np.float32([0.0]), n_ulp=4)
    assert_close(r.upper, np.float32([3.0]), n_ulp=4)
