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

import jax
import jax.numpy as jnp
# Enable x64 so fp64 dtype-axis tests can run alongside fp32. Must be set
# before any jax computation; conftest GPU pin still applies.
jax.config.update("jax_enable_x64", True)
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval

from tests._helpers import assert_close


# Dtype matrix for parametrize widening. Both fp32 and fp64 must hit the
# same code paths; fp64 is just a wider dtype, not a different algorithm.
_DTYPES = [jnp.float32, jnp.float64]


def _np_dtype_for(jnp_dtype):
    """Map jnp dtype to numpy dtype for casts."""
    if jnp_dtype == jnp.float64:
        return np.float64
    return np.float32


# Coverage-matrix gate: every test in this file must collectively cover
# dtype ∈ {fp32, fp64} via parametrize, OR opt out with
# @pytest.mark.no_required_axes (e.g. `pytest.raises` paths where the
# bug class is dtype-agnostic). Enforced at collection time by
# tests/conftest.py::pytest_collection_modifyitems.
pytestmark = pytest.mark.required_axes(
    dtype={"float32", "float64"},
)


def _arr(x, dtype=jnp.float32):
    return jnp.asarray(x, dtype=dtype)


def _iv(lo, hi, dtype=jnp.float32):
    return Interval(_arr(lo, dtype), _arr(hi, dtype))


# ─── Item 8: apply_elementwise_fn `monotone` kwarg ───────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_apply_elementwise_fn_default_increasing(dtype):
    """Default behavior preserved: monotone-increasing fn."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([0.0, 1.0], [1.0, 2.0], dtype=dtype)
    r = ia.apply_elementwise_fn(a, jnp.exp)
    assert_close(r.lower, np.asarray([np.exp(0.0), np.exp(1.0)], np_dtype),
                 n_ulp=4, dtype=dtype)
    assert_close(r.upper, np.asarray([np.exp(1.0), np.exp(2.0)], np_dtype),
                 n_ulp=4, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_apply_elementwise_fn_decreasing_swaps_endpoints(dtype):
    """For monotone-decreasing fn, the impl swaps endpoints to keep
    lower <= upper. e.g. f(x) = -x is decreasing; on [1, 2] result is
    [-2, -1]."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([1.0, 2.0], [2.0, 3.0], dtype=dtype)
    r = ia.apply_elementwise_fn(a, lambda x: -x, monotone="decreasing")
    assert_close(r.lower, np.asarray([-2.0, -3.0], np_dtype),
                 n_ulp=1, dtype=dtype)
    assert_close(r.upper, np.asarray([-1.0, -2.0], np_dtype),
                 n_ulp=1, dtype=dtype)


@pytest.mark.no_required_axes  # ValueError raise path; dtype-irrelevant
def test_apply_elementwise_fn_invalid_monotone_raises():
    a = _iv([0.0], [1.0])
    with pytest.raises(ValueError, match="monotone must be"):
        ia.apply_elementwise_fn(a, jnp.exp, monotone="unknown")


@pytest.mark.parametrize("dtype", _DTYPES)
def test_apply_elementwise_fn_array_input_passes_through(dtype):
    """Plain array (non-Interval) input — no monotonicity needed."""
    np_dtype = _np_dtype_for(dtype)
    a = _arr([1.0, 2.0], dtype=dtype)
    r = ia.apply_elementwise_fn(a, jnp.exp)
    assert_close(r, np.asarray([np.exp(1.0), np.exp(2.0)], np_dtype),
                 n_ulp=4, dtype=dtype)


# ─── Item 9: arbitrary_product_bilinear shape guard ──────────────────


@pytest.mark.no_required_axes  # ValueError raise path; dtype-irrelevant
def test_arbitrary_product_bilinear_rejects_mismatched_interval_shapes():
    """Two intervals of incompatible shapes (e.g., (3,) and (5,)) signal
    a likely contraction misuse. Should raise."""
    a = _iv(np.zeros(3), np.ones(3))
    b = _iv(np.zeros(5), np.ones(5))
    with pytest.raises(ValueError, match="broadcast-compatible"):
        ia.arbitrary_product_bilinear(a, b, lambda x, y: x * y)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_product_bilinear_accepts_matching_shapes(dtype):
    """Two intervals of identical shape — broadcast-compatible
    elementwise mul. No contraction. Should succeed."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([1.0, 2.0], [2.0, 3.0], dtype=dtype)
    b = _iv([3.0, 4.0], [4.0, 5.0], dtype=dtype)
    r = ia.arbitrary_product_bilinear(a, b, lambda x, y: x * y)
    # 4-corner per element: max(2*4, 3*5) = 15; min(1*3, 2*5) = 3 — wait
    # need to enumerate per-element. For elem 0: corners {1*3, 1*4, 2*3, 2*4}
    # = {3, 4, 6, 8} -> [3, 8]. For elem 1: {2*4, 2*5, 3*4, 3*5} = {8, 10, 12, 15}
    # -> [8, 15].
    assert_close(r.lower, np.asarray([3.0, 8.0], np_dtype), n_ulp=4, dtype=dtype)
    assert_close(r.upper, np.asarray([8.0, 15.0], np_dtype), n_ulp=4, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_product_bilinear_accepts_scalar_broadcast(dtype):
    """One interval scalar, other interval vector — broadcast-OK."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([2.0], [3.0], dtype=dtype)
    b = _iv([1.0, 2.0], [4.0, 5.0], dtype=dtype)
    r = ia.arbitrary_product_bilinear(a, b, lambda x, y: x * y)
    # elem 0: corners {2*1, 2*4, 3*1, 3*4} = {2, 8, 3, 12} -> [2, 12]
    # elem 1: corners {2*2, 2*5, 3*2, 3*5} = {4, 10, 6, 15} -> [4, 15]
    assert_close(r.lower, np.asarray([2.0, 4.0], np_dtype), n_ulp=4, dtype=dtype)
    assert_close(r.upper, np.asarray([12.0, 15.0], np_dtype), n_ulp=4, dtype=dtype)


# ─── Item 10: power neg-integer over zero-touching interval ──────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_power_neg_integer_straddle_zero_returns_inf(dtype):
    """`[-1, 1]^(-1)` true range is `(-inf, -1] ∪ [1, +inf)` — unbounded.
    Saturate to `[-inf, +inf]`."""
    a = _iv([-1.0], [1.0], dtype=dtype)
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert np.isneginf(np.asarray(r.lower)[0])
    assert np.isposinf(np.asarray(r.upper)[0])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_power_neg_integer_touches_zero_returns_inf(dtype):
    """`[0, 2]^(-1)` reaches +inf at x=0+. Saturate."""
    a = _iv([0.0], [2.0], dtype=dtype)
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert np.isneginf(np.asarray(r.lower)[0])
    assert np.isposinf(np.asarray(r.upper)[0])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_power_neg_integer_strictly_positive_is_tight(dtype):
    """`[1, 4]^(-1)` true range is `[1/4, 1]` — monotone, no saturation."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([1.0], [4.0], dtype=dtype)
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert_close(r.lower, np.asarray([0.25], np_dtype), n_ulp=2, dtype=dtype)
    assert_close(r.upper, np.asarray([1.0], np_dtype), n_ulp=2, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_power_neg_integer_strictly_negative_is_tight(dtype):
    """`[-4, -1]^(-1)` true range is `[-1, -1/4]`."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([-4.0], [-1.0], dtype=dtype)
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert_close(r.lower, np.asarray([-1.0], np_dtype), n_ulp=2, dtype=dtype)
    assert_close(r.upper, np.asarray([-0.25], np_dtype), n_ulp=2, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_power_nonnegative_integer_unaffected_by_fix(dtype):
    """Existing positive-exponent cases continue to work."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([-2.0], [3.0], dtype=dtype)
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert_close(r.lower, np.asarray([0.0], np_dtype), n_ulp=1, dtype=dtype)
    assert_close(r.upper, np.asarray([9.0], np_dtype), n_ulp=1, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_power_neg_integer_per_element_mask(dtype):
    """One element straddles zero, other is positive — only the
    straddling element saturates."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([-1.0, 1.0], [1.0, 4.0], dtype=dtype)
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    lo = np.asarray(r.lower)
    hi = np.asarray(r.upper)
    # Element 0: straddle → [-inf, +inf]
    assert np.isneginf(lo[0])
    assert np.isposinf(hi[0])
    # Element 1: positive → [1/4, 1]
    assert_close(lo[1:], np.asarray([0.25], np_dtype), n_ulp=2, dtype=dtype)
    assert_close(hi[1:], np.asarray([1.0], np_dtype), n_ulp=2, dtype=dtype)


# ─── Item 11: intersect NaN-saturation on disjoint ───────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_intersect_overlapping_unaffected(dtype):
    """Overlapping case still tight (no change vs pre-fix)."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([0.0], [2.0], dtype=dtype)
    b = _iv([1.0], [3.0], dtype=dtype)
    r = ia.intersect(a, b)
    assert_close(r.lower, np.asarray([1.0], np_dtype), n_ulp=1, dtype=dtype)
    assert_close(r.upper, np.asarray([2.0], np_dtype), n_ulp=1, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_intersect_disjoint_returns_nan(dtype):
    """`[0, 1] ∩ [2, 3]` is empty — saturate to NaN, not lo > hi."""
    a = _iv([0.0], [1.0], dtype=dtype)
    b = _iv([2.0], [3.0], dtype=dtype)
    r = ia.intersect(a, b)
    assert np.isnan(np.asarray(r.lower)[0])
    assert np.isnan(np.asarray(r.upper)[0])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_intersect_adjacent_at_point_is_tight(dtype):
    """`[0, 1] ∩ [1, 2]` = `{1}` — degenerate but valid (lo == hi == 1)."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([0.0], [1.0], dtype=dtype)
    b = _iv([1.0], [2.0], dtype=dtype)
    r = ia.intersect(a, b)
    # Not empty (lo == hi), should not saturate
    assert_close(r.lower, np.asarray([1.0], np_dtype), n_ulp=1, dtype=dtype)
    assert_close(r.upper, np.asarray([1.0], np_dtype), n_ulp=1, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_intersect_per_element_mask(dtype):
    """Per-element: one disjoint, one overlapping → NaN at the disjoint
    element only, tight at the overlapping one."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([0.0, 0.0], [1.0, 5.0], dtype=dtype)
    b = _iv([2.0, 1.0], [3.0, 4.0], dtype=dtype)
    r = ia.intersect(a, b)
    lo = np.asarray(r.lower)
    hi = np.asarray(r.upper)
    # Element 0: [0,1] ∩ [2,3] = empty → NaN
    assert np.isnan(lo[0]) and np.isnan(hi[0])
    # Element 1: [0,5] ∩ [1,4] = [1,4] → tight
    assert_close(lo[1:], np.asarray([1.0], np_dtype), n_ulp=1, dtype=dtype)
    assert_close(hi[1:], np.asarray([4.0], np_dtype), n_ulp=1, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_intersect_nan_propagates_through_arithmetic(dtype):
    """A NaN-saturated intersect output must propagate NaN through
    downstream interval arithmetic, surfacing the contradiction at
    validation rather than silently."""
    a = _iv([0.0], [1.0], dtype=dtype)
    b = _iv([2.0], [3.0], dtype=dtype)
    empty = ia.intersect(a, b)
    # Add a real interval; NaN should propagate.
    other = _iv([1.0], [2.0], dtype=dtype)
    r = ia.add(empty, other)
    assert np.isnan(np.asarray(r.lower)[0])
    assert np.isnan(np.asarray(r.upper)[0])


# ─── Additional gap-filling tests ────────────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_intersect_nan_propagates_through_multiply(dtype):
    """NaN from a disjoint intersect must propagate through `multiply`
    (which routes through `arbitrary_bilinear` → 4-corner enumeration).
    Different code path from `add`; both must propagate."""
    a = _iv([0.0], [1.0], dtype=dtype)
    b = _iv([2.0], [3.0], dtype=dtype)
    empty = ia.intersect(a, b)
    other = _iv([1.0], [2.0], dtype=dtype)
    r = ia.multiply(empty, other)
    assert np.isnan(np.asarray(r.lower)[0])
    assert np.isnan(np.asarray(r.upper)[0])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_intersect_nan_propagates_through_subtract(dtype):
    """NaN propagates through `subtract` (mirrors the `add` path but
    with the upper/lower swap — guard that fix didn't accidentally
    cancel NaN to a finite value)."""
    a = _iv([0.0], [1.0], dtype=dtype)
    b = _iv([2.0], [3.0], dtype=dtype)
    empty = ia.intersect(a, b)
    other = _iv([1.0], [2.0], dtype=dtype)
    r = ia.subtract(empty, other)
    assert np.isnan(np.asarray(r.lower)[0])
    assert np.isnan(np.asarray(r.upper)[0])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_power_neg_integer_touches_zero_from_below_returns_inf(dtype):
    """`[-2, 0]^(-1)` reaches -inf at x=0-. Saturate. (Mirror of the
    [0, 2]^-1 case from below; the `contains_zero_loose` mask is
    symmetric, so both sides must trigger.)"""
    a = _iv([-2.0], [0.0], dtype=dtype)
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert np.isneginf(np.asarray(r.lower)[0])
    assert np.isposinf(np.asarray(r.upper)[0])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_power_even_neg_integer_straddle_zero_returns_inf(dtype):
    """`[-1, 1]^(-2)` true range is `[1, +inf)` — also unbounded. The
    guard uses `exp < 0` (sign of exponent), independent of parity, so
    even negative exponents must saturate identically."""
    a = _iv([-1.0], [1.0], dtype=dtype)
    r = ia.power(a, jnp.asarray(-2, dtype=jnp.int32))
    assert np.isneginf(np.asarray(r.lower)[0])
    assert np.isposinf(np.asarray(r.upper)[0])


@pytest.mark.no_required_axes  # ValueError raise path; dtype-irrelevant
def test_arbitrary_product_bilinear_rejects_2d_mismatch():
    """2D shapes with mismatched non-broadcast axis ((2,3) vs (4,3)) —
    not broadcast-compatible. Guard must fire on multi-axis cases too,
    not only 1D length mismatch."""
    a = _iv(np.zeros((2, 3)), np.ones((2, 3)))
    b = _iv(np.zeros((4, 3)), np.ones((4, 3)))
    with pytest.raises(ValueError, match="broadcast-compatible"):
        ia.arbitrary_product_bilinear(a, b, lambda x, y: x * y)


@pytest.mark.no_required_axes  # ValueError raise path; dtype-irrelevant
def test_multiply_routes_through_arbitrary_product_bilinear_guard():
    """`multiply(Interval, Interval)` is implemented as
    `arbitrary_bilinear(..., assume_product=True)` →
    `arbitrary_product_bilinear`. The shape guard must therefore also
    fire through `multiply` — preventing silent unsoundness on mismatched
    interval×interval multiplies in user code."""
    a = _iv(np.zeros(3), np.ones(3))
    b = _iv(np.zeros(5), np.ones(5))
    with pytest.raises(ValueError, match="broadcast-compatible"):
        ia.multiply(a, b)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_apply_elementwise_fn_decreasing_array_passthrough(dtype):
    """For plain-array (non-Interval) input, monotone direction is
    irrelevant — fn is applied directly. Guard: passing
    `monotone='decreasing'` with an array input must not swap or error,
    and the value-domain output is just `fn(a)`."""
    np_dtype = _np_dtype_for(dtype)
    a = _arr([1.0, 2.0], dtype=dtype)
    r = ia.apply_elementwise_fn(a, lambda x: -x, monotone="decreasing")
    assert_close(r, np.asarray([-1.0, -2.0], np_dtype),
                 n_ulp=1, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_intersect_disjoint_then_intersect_with_valid_stays_nan(dtype):
    """NaN must also propagate through a second `intersect` call —
    `max(NaN, x)` and `min(NaN, x)` must yield NaN (not silently
    recover finite endpoints from the second operand)."""
    a = _iv([0.0], [1.0], dtype=dtype)
    b = _iv([2.0], [3.0], dtype=dtype)
    empty = ia.intersect(a, b)
    valid = _iv([0.5], [2.5], dtype=dtype)
    r = ia.intersect(empty, valid)
    assert np.isnan(np.asarray(r.lower)[0])
    assert np.isnan(np.asarray(r.upper)[0])
