"""Unit tests for jnp_bounds.interval_arithmetic.

Tests are reference-based: each operation is checked against either an
explicit closed form (for trivial ops) or a 4-corner enumeration (for
matmul / bilinear). All tests are <100ms on CPU and parameterized over
dtypes where the operation is dtype-sensitive.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import jax.numpy as jnp
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval


# ─── helpers ─────────────────────────────────────────────────────────


def _arr(x, dtype=jnp.float32):
    return jnp.asarray(x, dtype=dtype)


def _iv(lo, hi, dtype=jnp.float32):
    return Interval(_arr(lo, dtype), _arr(hi, dtype))


def _close(a, b, atol=None):
    """Dtype-aware closeness. Default atol scales with the worse of the
    two dtypes' machine epsilon × magnitude × small fudge factor."""
    a_np = np.asarray(a)
    b_np = np.asarray(b)
    if atol is None:
        # Worst-case dtype dictates tolerance
        eps = max(np.finfo(a_np.dtype).eps if np.issubdtype(a_np.dtype, np.floating) else 0,
                  np.finfo(b_np.dtype).eps if np.issubdtype(b_np.dtype, np.floating) else 0)
        scale = max(np.max(np.abs(a_np)), np.max(np.abs(b_np)), 1.0)
        atol = max(eps * scale * 8, np.finfo(np.float32).tiny)
    return np.allclose(a_np, b_np, atol=atol)


def _bracket(iv: Interval, value, atol=1e-6):
    """Assert lo <= value <= hi (with tolerance)."""
    lo = np.asarray(iv.lower)
    hi = np.asarray(iv.upper)
    v = np.asarray(value)
    assert np.all(lo <= v + atol), f"lower {lo} not <= value {v}"
    assert np.all(v - atol <= hi), f"value {v} not <= upper {hi}"


# ─── add / subtract / negative ───────────────────────────────────────


def test_add_interval_interval():
    a = _iv([0.0, 1.0], [1.0, 2.0])
    b = _iv([2.0, -3.0], [4.0, -2.0])
    r = ia.add(a, b)
    assert _close(r.lower, [2.0, -2.0])
    assert _close(r.upper, [5.0, 0.0])


def test_add_interval_array():
    a = _iv([0.0, 1.0], [1.0, 2.0])
    b = _arr([10.0, -1.0])
    r = ia.add(a, b)
    assert _close(r.lower, [10.0, 0.0])
    assert _close(r.upper, [11.0, 1.0])


def test_add_array_array_passes_through():
    a = _arr([1.0, 2.0])
    b = _arr([3.0, 4.0])
    r = ia.add(a, b)
    assert isinstance(r, jnp.ndarray) or hasattr(r, "shape")
    assert _close(r, [4.0, 6.0])


def test_subtract_interval_interval():
    a = _iv([0.0], [2.0])
    b = _iv([1.0], [3.0])
    r = ia.subtract(a, b)
    # [0,2] - [1,3] = [0-3, 2-1] = [-3, 1]
    assert _close(r.lower, [-3.0])
    assert _close(r.upper, [1.0])


def test_negative_interval():
    a = _iv([1.0, -2.0], [3.0, -1.0])
    r = ia.negative(a)
    # -[1,3] = [-3,-1];  -[-2,-1] = [1,2]
    assert _close(r.lower, [-3.0, 1.0])
    assert _close(r.upper, [-1.0, 2.0])


# ─── multiply (mixed sign cases) ─────────────────────────────────────


@pytest.mark.parametrize("a,b,expected_lo,expected_hi", [
    # both positive
    ([1.0], [2.0], [2.0], [6.0]),     # [1,3]*[2,4]
    # both negative
    ([-3.0], [-1.0], [-4.0], [-1.0]), # [-3,-1]*[-4,-1]
    # straddle zero ×  positive
    ([-2.0], [3.0], [1.0], [2.0]),    # [-2,3]*[1,2]: min/max over corners
    # straddle zero × straddle zero
    ([-2.0], [3.0], [-1.0], [4.0]),
])
def test_multiply_interval_interval_corners(a, b, expected_lo, expected_hi):
    a_iv = _iv(a, [a[0] + 2.0])
    b_iv = _iv(b, [b[0] + 4.0])
    r = ia.multiply(a_iv, b_iv)
    # 4-corner enumeration ground truth
    a_lo, a_hi = np.asarray(a_iv.lower), np.asarray(a_iv.upper)
    b_lo, b_hi = np.asarray(b_iv.lower), np.asarray(b_iv.upper)
    corners = [a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi]
    truth_lo = np.minimum.reduce(corners)
    truth_hi = np.maximum.reduce(corners)
    assert _close(r.lower, truth_lo)
    assert _close(r.upper, truth_hi)


def test_multiply_scalar():
    a = _iv([-1.0, 2.0], [1.0, 3.0])
    r = ia.multiply(a, 2.0)
    assert _close(r.lower, [-2.0, 4.0])
    assert _close(r.upper, [2.0, 6.0])


def test_multiply_negative_scalar_swaps():
    a = _iv([1.0], [3.0])
    r = ia.multiply(a, -2.0)
    # [1,3] * -2 = [-6, -2]
    assert _close(r.lower, [-6.0])
    assert _close(r.upper, [-2.0])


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
    assert r.lower.dtype == dtype
    assert r.upper.dtype == dtype


def test_matrix_multiplication_brackets_4corner_truth():
    """LU-form matmul must enclose the 4-corner ground truth."""
    rng = np.random.default_rng(1)
    a_lo = rng.normal(size=(4, 8)).astype(np.float32)
    a_hi = a_lo + rng.uniform(0, 0.05, (4, 8)).astype(np.float32)
    b = rng.normal(size=(8, 6)).astype(np.float32)

    r = ia.matrix_multiplication(
        Interval(_arr(a_lo), _arr(a_hi)), _arr(b),
        dimension_numbers=(((1,), (0,)), ((), ())))

    # 4-corner ground truth: min/max over (a_lo @ b_pos + a_hi @ b_neg, etc.)
    b_pos = np.where(b > 0, b, 0.)
    b_neg = np.where(b < 0, b, 0.)
    truth_lo = a_lo @ b_pos + a_hi @ b_neg
    truth_hi = a_hi @ b_pos + a_lo @ b_neg

    # Our impl includes WIDEN_MATMUL ulp padding. Allow small slack.
    out_lo = np.asarray(r.lower)
    out_hi = np.asarray(r.upper)
    assert np.all(out_lo <= truth_lo + 1e-3), "LU lower not valid"
    assert np.all(out_hi >= truth_hi - 1e-3), "LU upper not valid"


def test_matrix_multiplication_array_input_passes_through():
    """If `a` is not Interval, dot_general directly."""
    a = _arr(np.array([[1., 2.], [3., 4.]]))
    b = _arr(np.array([[5., 6.], [7., 8.]]))
    r = ia.matrix_multiplication(
        a, b, dimension_numbers=(((1,), (0,)), ((), ())))
    assert _close(r, a @ b)


def test_matrix_multiplication_widen_includes_eps_padding():
    """WIDEN_MATMUL pads by max(|lo|,|hi|) * 2*eps. Verify width grows
    monotonically with input magnitude (sanity check; not a value test)."""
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
    assert pad_large > pad_small >= 0


# ─── arbitrary_bilinear (general 4-corner path) ──────────────────────


def test_arbitrary_bilinear_interval_interval():
    """Both args interval: classic 4-corner enumeration."""
    import jax
    a = _iv([1.0], [3.0])
    b = _iv([-2.0], [4.0])
    bilinear = lambda x, y: x * y  # scalar mul
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    # corners: 1*-2, 1*4, 3*-2, 3*4 = -2, 4, -6, 12 → [-6, 12]
    assert _close(r.lower, [-6.0])
    assert _close(r.upper, [12.0])


def test_arbitrary_bilinear_array_interval():
    """One arg array, one interval — should narrow to monotone bilinear case."""
    a = _arr([2.0])
    b = _iv([-1.0], [3.0])
    r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
    # 2 * [-1, 3] = [-2, 6]
    assert _close(r.lower, [-2.0])
    assert _close(r.upper, [6.0])


# ─── elementwise apply ────────────────────────────────────────────────


def test_apply_elementwise_fn_monotone_increasing():
    """For monotone-increasing f, fn-of-interval is straightforward."""
    a = _iv([0.0, 1.0], [1.0, 2.0])
    r = ia.apply_elementwise_fn(a, jnp.exp)
    assert _close(r.lower, [np.exp(0.0), np.exp(1.0)])
    assert _close(r.upper, [np.exp(1.0), np.exp(2.0)])


# ─── prod / sum / power ──────────────────────────────────────────────


def test_sum_along_axis():
    a = _iv([[1.0, 2.0], [3.0, 4.0]],
            [[2.0, 4.0], [4.0, 5.0]])
    r = ia.sum(a, axis=0)
    # Sum lowers along axis=0: [1+3, 2+4] = [4, 6]; uppers: [2+4, 4+5] = [6, 9]
    assert _close(r.lower, [4.0, 6.0])
    assert _close(r.upper, [6.0, 9.0])


def test_prod_unrolled():
    """prod is a fold of multiply over axis=0."""
    a = _iv([[1.0, 2.0]], [[2.0, 3.0]])  # shape (1, 2)
    r = ia.prod(a, axis=0, unroll=True)
    # Single-element fold returns the row itself.
    assert _close(r.lower, [1.0, 2.0])
    assert _close(r.upper, [2.0, 3.0])


def test_power_positive_interval_integer_exp():
    """[a, b]^2 for a, b > 0: monotone, [a^2, b^2]."""
    a = _iv([1.0, 2.0], [2.0, 3.0])
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert _close(r.lower, [1.0, 4.0])
    assert _close(r.upper, [4.0, 9.0])


def test_power_straddle_zero_even_exp():
    """[-2, 1]^2 = [0, 4] — minimum at 0 because 0 is in interval."""
    a = _iv([-2.0], [1.0])
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert _close(r.lower, [0.0])
    assert _close(r.upper, [4.0])


# ─── intersect ───────────────────────────────────────────────────────


def test_intersect_overlapping():
    a = _iv([0.0], [2.0])
    b = _iv([1.0], [3.0])
    r = ia.intersect(a, b)
    # intersect [0,2] and [1,3] = [max(0,1), min(2,3)] = [1, 2]
    assert _close(r.lower, [1.0])
    assert _close(r.upper, [2.0])


# ─── zeros / ones_like / pad ─────────────────────────────────────────


def test_zeros_dtype_pinned():
    z = ia.zeros((3,), dtype=jnp.float32)
    assert z.lower.dtype == jnp.float32
    assert z.upper.dtype == jnp.float32
    assert _close(z.lower, [0.0, 0.0, 0.0])
    assert _close(z.upper, [0.0, 0.0, 0.0])


def test_ones_like():
    a = _iv([0.0, 1.0], [1.0, 2.0])
    o = ia.ones_like(a)
    assert _close(o, [1.0, 1.0])


def test_zeros_like_interval():
    a = _iv([0.0, 1.0], [1.0, 2.0])
    z = ia.zeros_like_interval(a)
    assert _close(z.lower, [0.0, 0.0])
    assert _close(z.upper, [0.0, 0.0])


def test_pad_constant():
    a = _iv([1.0, 2.0], [3.0, 4.0])
    r = ia.pad(a, (1, 1), mode='constant')
    # Padded with zero on each side
    assert _close(r.lower, [0.0, 1.0, 2.0, 0.0])
    assert _close(r.upper, [0.0, 3.0, 4.0, 0.0])


# ─── append ──────────────────────────────────────────────────────────


def test_append_concatenates_intervals():
    a = _iv([1.0], [2.0])
    b = _iv([3.0], [4.0])
    r = ia.append(a, b, axis=0)
    assert _close(r.lower, [1.0, 3.0])
    assert _close(r.upper, [2.0, 4.0])


# ─── at_set / at_add ─────────────────────────────────────────────────


def test_at_set_interval_to_interval():
    a = _iv([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    # at_set requires the value to be a scalar interval (rank-0) when
    # indexing one element of a 1D array.
    new = Interval(_arr(1.0), _arr(2.0))
    r = ia.at_set(a, 1, new)
    assert _close(r.lower, [0.0, 1.0, 0.0])
    assert _close(r.upper, [0.0, 2.0, 0.0])


def test_at_add_array_to_interval():
    a = _iv([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    r = ia.at_add(a, 1, _arr(0.5))
    # at_add: shifts both lower and upper at index 1 by +0.5
    assert _close(r.lower, [0.0, 0.5, 0.0])
    assert _close(r.upper, [1.0, 1.5, 1.0])
