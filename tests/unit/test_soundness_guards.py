"""Soundness guards for interval-arithmetic ops.

Tests for the four fixes shipped to address latent unsoundness:
  - apply_elementwise_fn: explicit `monotone` direction kwarg
  - arbitrary_product_bilinear: shape guard against vector contractions
  - power: ±inf saturation for negative exponent over zero-touching interval
  - intersect: NaN saturation when disjoint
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

from tests._helpers import assert_close


def _arr(x, dtype=jnp.float32):
    return jnp.asarray(x, dtype=dtype)


def _iv(lo, hi, dtype=jnp.float32):
    return Interval(_arr(lo, dtype), _arr(hi, dtype))


# ─── Item 8: apply_elementwise_fn `monotone` kwarg ───────────────────


def test_apply_elementwise_fn_default_increasing():
    """Default behavior preserved: monotone-increasing fn."""
    a = _iv([0.0, 1.0], [1.0, 2.0])
    r = ia.apply_elementwise_fn(a, jnp.exp)
    assert_close(r.lower, np.float32([np.exp(0.0), np.exp(1.0)]), n_ulp=4)
    assert_close(r.upper, np.float32([np.exp(1.0), np.exp(2.0)]), n_ulp=4)


def test_apply_elementwise_fn_decreasing_swaps_endpoints():
    """For monotone-decreasing fn, the impl swaps endpoints to keep
    lower <= upper. e.g. f(x) = -x is decreasing; on [1, 2] result is
    [-2, -1]."""
    a = _iv([1.0, 2.0], [2.0, 3.0])
    r = ia.apply_elementwise_fn(a, lambda x: -x, monotone="decreasing")
    assert_close(r.lower, np.float32([-2.0, -3.0]), n_ulp=1)
    assert_close(r.upper, np.float32([-1.0, -2.0]), n_ulp=1)


def test_apply_elementwise_fn_invalid_monotone_raises():
    a = _iv([0.0], [1.0])
    with pytest.raises(ValueError, match="monotone must be"):
        ia.apply_elementwise_fn(a, jnp.exp, monotone="unknown")


def test_apply_elementwise_fn_array_input_passes_through():
    """Plain array (non-Interval) input — no monotonicity needed."""
    a = _arr([1.0, 2.0])
    r = ia.apply_elementwise_fn(a, jnp.exp)
    assert_close(r, np.float32([np.exp(1.0), np.exp(2.0)]), n_ulp=4)


# ─── Item 9: arbitrary_product_bilinear shape guard ──────────────────


def test_arbitrary_product_bilinear_rejects_mismatched_interval_shapes():
    """Two intervals of incompatible shapes (e.g., (3,) and (5,)) signal
    a likely contraction misuse. Should raise."""
    a = _iv(np.zeros(3), np.ones(3))
    b = _iv(np.zeros(5), np.ones(5))
    with pytest.raises(ValueError, match="broadcast-compatible"):
        ia.arbitrary_product_bilinear(a, b, lambda x, y: x * y)


def test_arbitrary_product_bilinear_accepts_matching_shapes():
    """Two intervals of identical shape — broadcast-compatible
    elementwise mul. No contraction. Should succeed."""
    a = _iv([1.0, 2.0], [2.0, 3.0])
    b = _iv([3.0, 4.0], [4.0, 5.0])
    r = ia.arbitrary_product_bilinear(a, b, lambda x, y: x * y)
    # 4-corner per element: max(2*4, 3*5) = 15; min(1*3, 2*5) = 3 — wait
    # need to enumerate per-element. For elem 0: corners {1*3, 1*4, 2*3, 2*4}
    # = {3, 4, 6, 8} -> [3, 8]. For elem 1: {2*4, 2*5, 3*4, 3*5} = {8, 10, 12, 15}
    # -> [8, 15].
    assert_close(r.lower, np.float32([3.0, 8.0]), n_ulp=4)
    assert_close(r.upper, np.float32([8.0, 15.0]), n_ulp=4)


def test_arbitrary_product_bilinear_accepts_scalar_broadcast():
    """One interval scalar, other interval vector — broadcast-OK."""
    a = _iv([2.0], [3.0])
    b = _iv([1.0, 2.0], [4.0, 5.0])
    r = ia.arbitrary_product_bilinear(a, b, lambda x, y: x * y)
    # elem 0: corners {2*1, 2*4, 3*1, 3*4} = {2, 8, 3, 12} -> [2, 12]
    # elem 1: corners {2*2, 2*5, 3*2, 3*5} = {4, 10, 6, 15} -> [4, 15]
    assert_close(r.lower, np.float32([2.0, 4.0]), n_ulp=4)
    assert_close(r.upper, np.float32([12.0, 15.0]), n_ulp=4)


# ─── Item 10: power neg-integer over zero-touching interval ──────────


def test_power_neg_integer_straddle_zero_returns_inf():
    """`[-1, 1]^(-1)` true range is `(-inf, -1] ∪ [1, +inf)` — unbounded.
    Saturate to `[-inf, +inf]`."""
    a = _iv([-1.0], [1.0])
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert np.isneginf(np.asarray(r.lower)[0])
    assert np.isposinf(np.asarray(r.upper)[0])


def test_power_neg_integer_touches_zero_returns_inf():
    """`[0, 2]^(-1)` reaches +inf at x=0+. Saturate."""
    a = _iv([0.0], [2.0])
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert np.isneginf(np.asarray(r.lower)[0])
    assert np.isposinf(np.asarray(r.upper)[0])


def test_power_neg_integer_strictly_positive_is_tight():
    """`[1, 4]^(-1)` true range is `[1/4, 1]` — monotone, no saturation."""
    a = _iv([1.0], [4.0])
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert_close(r.lower, np.float32([0.25]), n_ulp=2)
    assert_close(r.upper, np.float32([1.0]), n_ulp=2)


def test_power_neg_integer_strictly_negative_is_tight():
    """`[-4, -1]^(-1)` true range is `[-1, -1/4]`."""
    a = _iv([-4.0], [-1.0])
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert_close(r.lower, np.float32([-1.0]), n_ulp=2)
    assert_close(r.upper, np.float32([-0.25]), n_ulp=2)


def test_power_nonnegative_integer_unaffected_by_fix():
    """Existing positive-exponent cases continue to work."""
    a = _iv([-2.0], [3.0])
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert_close(r.lower, np.float32([0.0]), n_ulp=1)
    assert_close(r.upper, np.float32([9.0]), n_ulp=1)


def test_power_neg_integer_per_element_mask():
    """One element straddles zero, other is positive — only the
    straddling element saturates."""
    a = _iv([-1.0, 1.0], [1.0, 4.0])
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    lo = np.asarray(r.lower)
    hi = np.asarray(r.upper)
    # Element 0: straddle → [-inf, +inf]
    assert np.isneginf(lo[0])
    assert np.isposinf(hi[0])
    # Element 1: positive → [1/4, 1]
    assert_close(lo[1:], np.float32([0.25]), n_ulp=2)
    assert_close(hi[1:], np.float32([1.0]), n_ulp=2)


# ─── Item 11: intersect NaN-saturation on disjoint ───────────────────


def test_intersect_overlapping_unaffected():
    """Overlapping case still tight (no change vs pre-fix)."""
    a = _iv([0.0], [2.0])
    b = _iv([1.0], [3.0])
    r = ia.intersect(a, b)
    assert_close(r.lower, np.float32([1.0]), n_ulp=1)
    assert_close(r.upper, np.float32([2.0]), n_ulp=1)


def test_intersect_disjoint_returns_nan():
    """`[0, 1] ∩ [2, 3]` is empty — saturate to NaN, not lo > hi."""
    a = _iv([0.0], [1.0])
    b = _iv([2.0], [3.0])
    r = ia.intersect(a, b)
    assert np.isnan(np.asarray(r.lower)[0])
    assert np.isnan(np.asarray(r.upper)[0])


def test_intersect_adjacent_at_point_is_tight():
    """`[0, 1] ∩ [1, 2]` = `{1}` — degenerate but valid (lo == hi == 1)."""
    a = _iv([0.0], [1.0])
    b = _iv([1.0], [2.0])
    r = ia.intersect(a, b)
    # Not empty (lo == hi), should not saturate
    assert_close(r.lower, np.float32([1.0]), n_ulp=1)
    assert_close(r.upper, np.float32([1.0]), n_ulp=1)


def test_intersect_per_element_mask():
    """Per-element: one disjoint, one overlapping → NaN at the disjoint
    element only, tight at the overlapping one."""
    a = _iv([0.0, 0.0], [1.0, 5.0])
    b = _iv([2.0, 1.0], [3.0, 4.0])
    r = ia.intersect(a, b)
    lo = np.asarray(r.lower)
    hi = np.asarray(r.upper)
    # Element 0: [0,1] ∩ [2,3] = empty → NaN
    assert np.isnan(lo[0]) and np.isnan(hi[0])
    # Element 1: [0,5] ∩ [1,4] = [1,4] → tight
    assert_close(lo[1:], np.float32([1.0]), n_ulp=1)
    assert_close(hi[1:], np.float32([4.0]), n_ulp=1)


def test_intersect_nan_propagates_through_arithmetic():
    """A NaN-saturated intersect output must propagate NaN through
    downstream interval arithmetic, surfacing the contradiction at
    validation rather than silently."""
    a = _iv([0.0], [1.0])
    b = _iv([2.0], [3.0])
    empty = ia.intersect(a, b)
    # Add a real interval; NaN should propagate.
    other = _iv([1.0], [2.0])
    r = ia.add(empty, other)
    assert np.isnan(np.asarray(r.lower)[0])
    assert np.isnan(np.asarray(r.upper)[0])
