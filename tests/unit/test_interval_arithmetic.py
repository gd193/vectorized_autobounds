"""Shared interval-protocol tests for both production representations.

The representation fixture constructs each case through the public factories;
operations are checked through protocol accessors. Storage-specific conversion
and minimal endpoint-rounding assertions are identified separately.

Tolerance discipline (see tests/_helpers.py):
  - Single fused ops (add, sub, mul, neg) → n_ulp=1, bit-precise.
  - Mul of intervals (4 corners + min/max) → n_ulp=4.
  - Matmul: strict stored-input containment tests live in test_interval_matmul.py.
  - Bracket validity (lower ≤ value ≤ upper) → n_ulp=1 unless explicit
    widening is documented.
"""

import os
import sys
from fractions import Fraction as F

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
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial, ScalarRadius
from tests._helpers import assert_close, assert_dtype


def _exact_interval_endpoints(value):
    """Exact represented set, not outward-rounded endpoint extraction."""
    rational = np.vectorize(lambda x: F(float(x)), otypes=[object])
    if isinstance(value, MidpointRadius):
        m, r = rational(np.asarray(value.midpoint)), rational(np.asarray(value.radius))
        return m - r, m + r
    return tuple(rational(np.asarray(v)) for v in ia.endpoints(value))


# Dtype matrix for parametrize widening. Both fp32 and fp64 must hit the
# same code paths; fp64 is just a wider dtype, not a different algorithm.
_DTYPES = [jnp.float32, jnp.float64]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("representation", [Interval, MidpointRadius, ScalarRadius])
def test_reciprocal_exact_reference(dtype, compiled, representation):
    """Normal stored endpoints receive an outward elementary division."""
    value = ia.from_endpoints(
        jnp.asarray([-17, -1, -0.3, 0.1, 1, 3, 2.0**-50], dtype),
        jnp.asarray([-3, -1, -0.1, 0.3, 1, 17, 2.0**-49], dtype),
        like=MidpointRadius if representation is ScalarRadius else representation,
    )
    if representation is ScalarRadius:
        value = ia.scalar_radius_compact(value, vector_axis=None)
    result = (jax.jit(ia.reciprocal) if compiled else ia.reciprocal)(value)
    assert isinstance(result, representation)
    for lo, hi, result_lo, result_hi in zip(
        *map(np.asarray, (*ia.endpoints(value), *ia.endpoints(result))), strict=True
    ):
        assert F(float(result_lo)) <= 1 / F(float(hi))
        assert F(float(result_hi)) >= 1 / F(float(lo))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
def test_reciprocal_poles_and_invalid_endpoints(dtype, compiled):
    value = Interval(
        jnp.asarray([-1, 0, -1, -jnp.inf, jnp.inf, jnp.nan, 2], dtype),
        jnp.asarray([0, 1, 1, -jnp.inf, jnp.inf, 1, 1], dtype),
    )
    result = (jax.jit(ia.reciprocal) if compiled else ia.reciprocal)(value)
    np.testing.assert_array_equal(result.lower[:3], -jnp.inf)
    np.testing.assert_array_equal(result.upper[:3], jnp.inf)
    np.testing.assert_array_equal(result.lower[3:5], jnp.zeros(2, dtype))
    np.testing.assert_array_equal(result.upper[3:5], jnp.zeros(2, dtype))
    assert np.all(np.isnan(result.lower[5:]))
    assert np.all(np.isnan(result.upper[5:]))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
def test_specialized_product_helpers_exact_reference(dtype, compiled, representation):
    a = jnp.array([-17.0, -0.1, 0.0, 0.1, 17.0], dtype=dtype)
    b = jnp.array([3.0, -7.0, 2.0, 7.0, -3.0], dtype=dtype)

    def points(a, b):
        return ia.multiply_points(a, b, like=representation)

    points = jax.jit(points) if compiled else points
    point_result = points(a, b)
    # Discrete endpoint stepping must retain the underlying product's JVP.
    _, tangent = jax.jvp(lambda x: points(x, b), (a,), (jnp.ones_like(a),))
    np.testing.assert_allclose(ia.lower(tangent), b, rtol=4 * np.finfo(dtype).eps, atol=0)
    np.testing.assert_allclose(ia.upper(tangent), b, rtol=4 * np.finfo(dtype).eps, atol=0)
    assert isinstance(point_result, representation)
    for av, bv, lo, hi in zip(
        np.asarray(a),
        np.asarray(b),
        np.asarray(ia.lower(point_result)),
        np.asarray(ia.upper(point_result)),
        strict=True,
    ):
        exact = F(float(av)) * F(float(bv))
        assert F(float(lo)) <= exact <= F(float(hi))

    interval = ia.from_endpoints(jnp.minimum(a, b), jnp.maximum(a, b), like=representation)
    scale = jnp.array([-2.0, 3.0, -1.0, 0.5, 2.0], dtype=dtype)
    scale_interval = (
        jax.jit(ia.multiply_interval_by_point) if compiled else ia.multiply_interval_by_point
    )
    interval_result = scale_interval(interval, scale)
    assert isinstance(interval_result, representation)
    for alo, ahi, bv, lo, hi in zip(
        np.asarray(ia.lower(interval)),
        np.asarray(ia.upper(interval)),
        np.asarray(scale),
        np.asarray(ia.lower(interval_result)),
        np.asarray(ia.upper(interval_result)),
        strict=True,
    ):
        exact = sorted((F(float(alo)) * F(float(bv)), F(float(ahi)) * F(float(bv))))
        assert F(float(lo)) <= exact[0] <= exact[1] <= F(float(hi))


# Coverage-matrix gate: every test in this file must collectively cover
# dtype ∈ {fp32, fp64} via parametrize, OR opt out with
# @pytest.mark.no_required_axes. The file is large (~1500 lines) and
# splits into three groups:
#   - Operation-correctness fp32-hardcoded tests (algorithm-locking;
#     dtype-irrelevant in spirit) → opt out.
#   - Cross-product structural tests (sign-pattern enumeration) → opt
#     out; the algorithm is dtype-agnostic and fp32 is the canonical
#     path tested.
#   - Numerical/randomized tests at the bottom + the dedicated
#     `*_dtype_preserved` sweep → parametrized over `_DTYPES`.
# Enforced at collection time by tests/conftest.py::pytest_collection_modifyitems.
pytestmark = pytest.mark.required_axes(
    dtype={"float32", "float64"},
)


def _np_dtype_for(jnp_dtype):
    """Map jnp dtype to numpy dtype for casts."""
    if jnp_dtype == jnp.float64:
        return np.float64
    return np.float32


# ─── helpers ─────────────────────────────────────────────────────────


def _arr(x, dtype=jnp.float32):
    return jnp.asarray(x, dtype=dtype)


def _iv(lo, hi, dtype=jnp.float32, *, representation):
    return ia.from_endpoints(_arr(lo, dtype), _arr(hi, dtype), like=representation)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── add / subtract / negative ───────────────────────────────────────


def test_add_interval_interval(representation):
    """Single fused add per element — bit-precise (n_ulp=1)."""
    a = _iv([0.0, 1.0], [1.0, 2.0], representation=representation)
    b = _iv([2.0, -3.0], [4.0, -2.0], representation=representation)
    r = ia.add(a, b)
    assert_close(ia.lower(r), np.float32([2.0, -2.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([5.0, 0.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_add_interval_array(representation):
    a = _iv([0.0, 1.0], [1.0, 2.0], representation=representation)
    b = _arr([10.0, -1.0])
    r = ia.add(a, b)
    assert_close(ia.lower(r), np.float32([10.0, 0.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([11.0, 1.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_add_array_array_passes_through():
    a = _arr([1.0, 2.0])
    b = _arr([3.0, 4.0])
    r = ia.add(a, b)
    assert_close(r, np.float32([4.0, 6.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_subtract_interval_interval(representation):
    """[0,2] - [1,3] = [0-3, 2-1] = [-3, 1]."""
    a = _iv([0.0], [2.0], representation=representation)
    b = _iv([1.0], [3.0], representation=representation)
    r = ia.subtract(a, b)
    assert_close(ia.lower(r), np.float32([-3.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([1.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_negative_interval(representation):
    """-[1,3] = [-3,-1];  -[-2,-1] = [1,2] (single fused negation)."""
    a = _iv([1.0, -2.0], [3.0, -1.0], representation=representation)
    r = ia.negative(a)
    assert_close(ia.lower(r), np.float32([-3.0, 1.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([-1.0, 2.0]), n_ulp=1)


# ─── multiply (mixed sign cases) ─────────────────────────────────────


@pytest.mark.parametrize(
    "a_lo,a_hi,b_lo,b_hi",
    [
        # both positive
        ([1.0], [3.0], [2.0], [4.0]),
        # both negative
        ([-3.0], [-1.0], [-4.0], [-1.0]),
        # mixed: a straddles, b positive
        ([-2.0], [3.0], [1.0], [2.0]),
        # mixed: a straddles, b straddles
        ([-2.0], [3.0], [-1.0], [4.0]),
    ],
)
@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_multiply_interval_interval_corners(a_lo, a_hi, b_lo, b_hi, representation):
    """4-corner ground truth: enumerate all 4 endpoint products, take
    min/max. Computation involves 4 mults + 3 min/max chained — n_ulp=4."""
    a = _iv(a_lo, a_hi, representation=representation)
    b = _iv(b_lo, b_hi, representation=representation)
    r = ia.multiply(a, b)
    a_lo_n, a_hi_n = np.float32(a_lo), np.float32(a_hi)
    b_lo_n, b_hi_n = np.float32(b_lo), np.float32(b_hi)
    corners = [a_lo_n * b_lo_n, a_lo_n * b_hi_n, a_hi_n * b_lo_n, a_hi_n * b_hi_n]
    truth_lo = np.minimum.reduce(corners)
    truth_hi = np.maximum.reduce(corners)
    assert_close(ia.lower(r), truth_lo, n_ulp=4)
    assert_close(ia.upper(r), truth_hi, n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_multiply_scalar(representation):
    """Scalar × interval: 2 mults per element, n_ulp=2."""
    a = _iv([-1.0, 2.0], [1.0, 3.0], representation=representation)
    r = ia.multiply(a, 2.0)
    assert_close(ia.lower(r), np.float32([-2.0, 4.0]), n_ulp=2)
    assert_close(ia.upper(r), np.float32([2.0, 6.0]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_multiply_negative_scalar_swaps(representation):
    """[1,3] × -2 = [-6, -2] (lower/upper swap from sign flip)."""
    a = _iv([1.0], [3.0], representation=representation)
    r = ia.multiply(a, -2.0)
    assert_close(ia.lower(r), np.float32([-6.0]), n_ulp=2)
    assert_close(ia.upper(r), np.float32([-2.0]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── arbitrary_bilinear (general 4-corner path) ──────────────────────


def test_arbitrary_bilinear_interval_interval(representation):
    """Both args interval: 4-corner enumeration of products.
    [1,3] * [-2,4]: corners {-2, 4, -6, 12} → [-6, 12]."""
    a = _iv([1.0], [3.0], representation=representation)
    b = _iv([-2.0], [4.0], representation=representation)
    bilinear = lambda x, y: x * y
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_close(ia.lower(r), np.float32([-6.0]), n_ulp=4)
    assert_close(ia.upper(r), np.float32([12.0]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_arbitrary_bilinear_array_interval(representation):
    """One arg array: simplifies to monotone bilinear via sign of array.
    2 * [-1, 3] = [-2, 6]."""
    a = _arr([2.0])
    b = _iv([-1.0], [3.0], representation=representation)
    r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
    assert_close(ia.lower(r), np.float32([-2.0]), n_ulp=2)
    assert_close(ia.upper(r), np.float32([6.0]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── elementwise apply ────────────────────────────────────────────────


def test_apply_elementwise_fn_monotone_increasing(representation):
    """f=exp on a monotone-increasing function: the bracketing ends
    are exp(lower), exp(upper). Vendor exp accuracy is ~2 ulps."""
    a = _iv([0.0, 1.0], [1.0, 2.0], representation=representation)
    r = ia.apply_elementwise_fn(a, jnp.exp)
    assert_close(ia.lower(r), np.float32([np.exp(0.0), np.exp(1.0)]), n_ulp=4)
    assert_close(ia.upper(r), np.float32([np.exp(1.0), np.exp(2.0)]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── prod / sum / power ──────────────────────────────────────────────


def test_sum_along_axis(representation):
    """Sum 2 elements per row: n_ulp=2."""
    a = _iv([[1.0, 2.0], [3.0, 4.0]], [[2.0, 4.0], [4.0, 5.0]], representation=representation)
    r = ia.sum(a, axis=0)
    assert_close(ia.lower(r), np.float32([4.0, 6.0]), n_ulp=2)
    assert_close(ia.upper(r), np.float32([6.0, 9.0]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── segment_sum ─────────────────────────────────────────────────────


def test_segment_sum_real_array_passes_through():
    """If input is a plain array (not an Interval), the unary_interval_operator
    decorator routes to `jax.ops.segment_sum` directly. Result must equal
    the bare jnp segment-sum cell-wise. Single fused add chain per
    segment — n_ulp bound by the per-segment count (here 2)."""
    import jax

    data = _arr([1.0, 2.0, 3.0, 4.0])
    segs = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    r = ia.segment_sum(data, segs, num_segments=2)
    expected = jax.ops.segment_sum(data, segs, num_segments=2)
    assert_close(r, np.asarray(expected), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_segment_sum_interval_lower_upper_independent(representation):
    """For an interval input, output.lower must equal segment_sum(lower)
    and output.upper must equal segment_sum(upper). The two endpoints
    are independent monotone reductions — sum is monotone in each
    argument, so the bracket is exact (not conservative)."""
    import jax

    a_lo = _arr([1.0, 2.0, 3.0, 4.0, 5.0])
    a_hi = _arr([1.5, 2.5, 3.5, 4.5, 5.5])
    segs = jnp.asarray([0, 0, 1, 1, 1], dtype=jnp.int32)
    r = ia.segment_sum(ia.from_endpoints(a_lo, a_hi, like=representation), segs, num_segments=2)
    expected_lo = jax.ops.segment_sum(a_lo, segs, num_segments=2)
    expected_hi = jax.ops.segment_sum(a_hi, segs, num_segments=2)
    # Per-segment accumulation of up to 3 elements → n_ulp=3.
    assert_close(ia.lower(r), np.asarray(expected_lo), n_ulp=3)
    assert_close(ia.upper(r), np.asarray(expected_hi), n_ulp=3)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_segment_sum_soundness_bracket_via_sampling(representation):
    """Pattern C: sample N truth points cell-wise from each input
    interval, compute the truth segment_sum, verify the output bracket
    contains every sampled truth. Per the implementation, the output is
    `(segment_sum(lower), segment_sum(upper))` exactly — so the bracket
    is tight (every sample inside [lower, upper] yields truth inside
    the output bracket)."""
    import jax

    rng = np.random.default_rng(seed=20260507)
    K = 12  # input length
    a_lo_n = rng.normal(size=(K,)).astype(np.float32)
    width = rng.uniform(0.0, 0.3, size=(K,)).astype(np.float32)
    a_hi_n = a_lo_n + width
    segs_n = rng.integers(0, 4, size=(K,)).astype(np.int32)
    a_lo = _arr(a_lo_n)
    a_hi = _arr(a_hi_n)
    segs = jnp.asarray(segs_n)
    out = ia.segment_sum(ia.from_endpoints(a_lo, a_hi, like=representation), segs, num_segments=4)
    out_lo = np.asarray(ia.lower(out))
    out_hi = np.asarray(ia.upper(out))

    # 256 truth samples cell-wise, each within [a_lo, a_hi]. Batch the
    # independent segment sums to avoid 256 separate JAX dispatches.
    u = rng.uniform(0.0, 1.0, size=(256, K)).astype(np.float32)
    x = a_lo_n[None, :] + u * (a_hi_n - a_lo_n)[None, :]
    truth = np.asarray(
        jax.vmap(lambda sample: jax.ops.segment_sum(sample, segs, num_segments=4))(jnp.asarray(x))
    )
    eps32 = np.finfo(np.float32).eps
    # Per-segment ulp slack scales with segment-element count K.
    slop = (K + 2) * eps32 * np.maximum(np.abs(truth), 1.0)
    assert np.all(out_lo[None, :] <= truth + slop), (
        f"lower bound violated: out_lo={out_lo}, truth={truth}"
    )
    assert np.all(truth <= out_hi[None, :] + slop), (
        f"upper bound violated: out_hi={out_hi}, truth={truth}"
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_segment_sum_dtype_preserved(dtype, representation):
    """Output dtype matches input dtype for both fp32 and fp64. fp64
    requires x64=True; enable inside the test (idempotent)."""
    if dtype == jnp.float64:
        import jax

        jax.config.update("jax_enable_x64", True)
    a_lo = _arr([1.0, 2.0, 3.0, 4.0], dtype)
    a_hi = _arr([1.5, 2.5, 3.5, 4.5], dtype)
    segs = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    r = ia.segment_sum(ia.from_endpoints(a_lo, a_hi, like=representation), segs, num_segments=2)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_segment_sum_empty_segment_yields_zero(representation):
    """When num_segments exceeds the max segment id, the trailing
    segments are empty and must yield the additive identity (0). Both
    output endpoints must be zero at empty segments."""
    a_lo = _arr([1.0, 2.0, 3.0])
    a_hi = _arr([1.5, 2.5, 3.5])
    segs = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    # Request 4 segments — id 2 and 3 are unused → empty.
    r = ia.segment_sum(ia.from_endpoints(a_lo, a_hi, like=representation), segs, num_segments=4)
    out_lo = np.asarray(ia.lower(r))
    out_hi = np.asarray(ia.upper(r))
    # Segments 2 and 3 must be exactly zero (additive identity).
    assert out_lo[2] == 0.0 and out_lo[3] == 0.0, f"empty-segment lower not zero: {out_lo}"
    assert out_hi[2] == 0.0 and out_hi[3] == 0.0, f"empty-segment upper not zero: {out_hi}"
    # Segments 0 and 1 should match the partial sums.
    assert_close(out_lo[:2], np.float32([3.0, 3.0]), n_ulp=2)
    assert_close(out_hi[:2], np.float32([4.0, 3.5]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_segment_sum_single_segment_equals_full_sum(representation):
    """When all ids = 0, segment_sum collapses to a full reduction —
    must equal `IA.sum` over the same array. This is a structural
    cross-check between two reductions that should be algebraically
    equivalent."""
    a_lo = _arr([1.0, 2.0, 3.0, 4.0])
    a_hi = _arr([1.5, 2.5, 3.5, 4.5])
    segs = jnp.zeros((4,), dtype=jnp.int32)
    iv = ia.from_endpoints(a_lo, a_hi, like=representation)
    r_seg = ia.segment_sum(iv, segs, num_segments=1)
    r_sum = ia.sum(iv, axis=0)
    # segment_sum returns shape (1,); ia.sum over axis 0 collapses to
    # scalar (). Compare flattened values. Both reductions sum 4
    # elements → n_ulp=4.
    seg_lo = np.asarray(ia.lower(r_seg)).flatten()
    seg_hi = np.asarray(ia.upper(r_seg)).flatten()
    sum_lo = np.atleast_1d(np.asarray(ia.lower(r_sum)))
    sum_hi = np.atleast_1d(np.asarray(ia.upper(r_sum)))
    assert_close(seg_lo, sum_lo, n_ulp=4)
    assert_close(seg_hi, sum_hi, n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_prod_unrolled(representation):
    """prod of length-1 axis is identity."""
    a = _iv([[1.0, 2.0]], [[2.0, 3.0]], representation=representation)
    r = ia.prod(a, axis=0, unroll=True)
    assert_close(ia.lower(r), np.float32([1.0, 2.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([2.0, 3.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_positive_interval_integer_exp(representation):
    """[a,b]^2 for a,b > 0: monotone. 1 mult per element."""
    a = _iv([1.0, 2.0], [2.0, 3.0], representation=representation)
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert_close(ia.lower(r), np.float32([1.0, 4.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([4.0, 9.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_straddle_zero_even_exp(representation):
    """[-2, 1]^2 = [0, 4] — minimum at 0 since 0 ∈ interval."""
    a = _iv([-2.0], [1.0], representation=representation)
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert_close(ia.lower(r), np.float32([0.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([4.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── intersect ───────────────────────────────────────────────────────


def test_intersect_overlapping(representation):
    """[0,2] ∩ [1,3] = [max(0,1), min(2,3)] = [1, 2]. Bit-precise."""
    a = _iv([0.0], [2.0], representation=representation)
    b = _iv([1.0], [3.0], representation=representation)
    r = ia.intersect(a, b)
    assert_close(ia.lower(r), np.float32([1.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([2.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── zeros / ones_like / pad ─────────────────────────────────────────


def test_zeros_dtype_pinned():
    z = ia.zeros((3,), dtype=jnp.float32)
    assert_dtype(z.lower, jnp.float32)
    assert_dtype(z.upper, jnp.float32)
    assert_close(
        z.lower,
        np.float32([0.0, 0.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        z.upper,
        np.float32([0.0, 0.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_ones_like(representation):
    a = _iv([0.0, 1.0], [1.0, 2.0], representation=representation)
    o = ia.ones_like(a)
    assert_close(o, np.float32([1.0, 1.0]), n_ulp=0, abs_floor=np.finfo(np.float32).tiny)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_zeros_like_interval(representation):
    a = _iv([0.0, 1.0], [1.0, 2.0], representation=representation)
    z = ia.zeros_like_interval(a)
    assert_close(ia.lower(z), np.float32([0.0, 0.0]), n_ulp=0, abs_floor=np.finfo(np.float32).tiny)
    assert_close(ia.upper(z), np.float32([0.0, 0.0]), n_ulp=0, abs_floor=np.finfo(np.float32).tiny)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_pad_constant(representation):
    """Pad with zero on each side. No arithmetic — bit-precise."""
    a = _iv([1.0, 2.0], [3.0, 4.0], representation=representation)
    r = ia.pad(a, (1, 1), mode="constant")
    assert_close(
        ia.lower(r),
        np.float32([0.0, 1.0, 2.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        ia.upper(r),
        np.float32([0.0, 3.0, 4.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── append ──────────────────────────────────────────────────────────


def test_append_concatenates_intervals(representation):
    """Concat — no arithmetic, bit-precise."""
    a = _iv([1.0], [2.0], representation=representation)
    b = _iv([3.0], [4.0], representation=representation)
    r = ia.append(a, b, axis=0)
    assert_close(ia.lower(r), np.float32([1.0, 3.0]), n_ulp=0, abs_floor=np.finfo(np.float32).tiny)
    assert_close(ia.upper(r), np.float32([2.0, 4.0]), n_ulp=0, abs_floor=np.finfo(np.float32).tiny)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── at_set / at_add ─────────────────────────────────────────────────


def test_at_set_interval_to_interval(representation):
    """at_set is a structural op (assignment); n_ulp=0 modulo dtype."""
    a = _iv([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], representation=representation)
    new = ia.from_endpoints(_arr(1.0), _arr(2.0), like=representation)
    r = ia.at_set(a, 1, new)
    assert_close(
        ia.lower(r),
        np.float32([0.0, 1.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        ia.upper(r),
        np.float32([0.0, 2.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_at_add_array_to_interval(representation):
    """at_add: 1 add per modified element."""
    a = _iv([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], representation=representation)
    r = ia.at_add(a, 1, _arr(0.5))
    assert_close(ia.lower(r), np.float32([0.0, 0.5, 0.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([1.0, 1.5, 1.0]), n_ulp=1)


# ─── Parameterized coverage mirroring upstream google/autobound ──────
#
# Upstream's interval_arithmetic_test.py exercises each op across the
# {scalar, array} × {value, interval} cross-product. We mirror those
# parameterizations for the ops our API exposes, plus add the cases
# upstream covers that we were missing (fractional exponent, all 9 sign
# combinations for scalar-interval mul, vectorized sign-cross).


# ─── add: scalar/scalar, scalar/interval, array shapes ───────────────


def _eq_or_iv(x, representation):
    """Coerce a tuple `(lo, hi)` to an Interval; pass through arrays."""
    if isinstance(x, tuple):
        return _iv(np.atleast_1d(x[0]), np.atleast_1d(x[1]), representation=representation)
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
        assert_close(ia.lower(r), lo_e, n_ulp=1)
        assert_close(ia.upper(r), hi_e, n_ulp=1)
    else:
        assert_close(r, expected, n_ulp=1)


@pytest.mark.parametrize(
    "a,b,expected",
    [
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
    ],
)
@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_add_full_cross_product(a, b, expected, representation):
    """Full {scalar,array} × {value,interval} cross product, mirroring
    upstream test_add."""
    a_in = _eq_or_iv(a, representation=representation)
    b_in = _eq_or_iv(b, representation=representation)
    e = _expected(expected)
    r = ia.add(a_in, b_in)
    _check_result(r, e)


# ─── subtract: full cross product ────────────────────────────────────


@pytest.mark.parametrize(
    "a,b,expected",
    [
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
    ],
)
@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_subtract_full_cross_product(a, b, expected, representation):
    """Mirrors upstream test_subtract — 9 cases."""
    a_in = _eq_or_iv(a, representation=representation)
    b_in = _eq_or_iv(b, representation=representation)
    e = _expected(expected)
    r = ia.subtract(a_in, b_in)
    _check_result(r, e)


# ─── negative: scalar, array, array interval ─────────────────────────


@pytest.mark.parametrize(
    "a,expected",
    [
        ((1, 2), (-2, -1)),
        (np.array([-1, 2]), np.array([1, -2])),
        (
            (np.array([-1, 2]), np.array([10, 20])),
            (np.array([-10, -20]), np.array([1, -2])),
        ),
    ],
)
@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_negative_full_cross_product(a, expected, representation):
    """Mirrors upstream test_negative."""
    a_in = _eq_or_iv(a, representation=representation)
    e = _expected(expected)
    r = ia.negative(a_in)
    _check_result(r, e)


# ─── multiply: 9 sign combinations + cross product ───────────────────


@pytest.mark.parametrize(
    "a,b,expected",
    [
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
        ((2, 3), (5, 7), (10, 21)),  # +× +
        ((-3, -2), (5, 7), (-21, -10)),  # − × +
        ((-2, 3), (5, 7), (-14, 21)),  # straddle × +
        ((2, 3), (-7, -5), (-21, -10)),  # +× −
        ((-3, -2), (-7, -5), (10, 21)),  # − × −
        ((-2, 3), (-7, -5), (-21, 14)),  # straddle × −
        ((2, 3), (-5, 7), (-15, 21)),  # +× straddle
        ((-3, -2), (-5, 7), (-21, 15)),  # − × straddle
        (
            (-2, 3),
            (-5, 7),
            (-15, 21),
        ),  # straddle × straddle (multiply uses tight 4-corner)
    ],
)
@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_multiply_full_cross_product(a, b, expected, representation):
    """Mirrors upstream test_multiply — 14 cases covering
    {scalar, array} × {value, interval} plus all 9 sign combinations
    for scalar-interval × scalar-interval."""
    a_in = _eq_or_iv(a, representation=representation)
    b_in = _eq_or_iv(b, representation=representation)
    e = _expected(expected)
    r = ia.multiply(a_in, b_in)
    _check_result(r, e)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_multiply_vectorized_9_sign_combinations(representation):
    """Single test exercising all 9 sign combinations as elements of a
    length-9 array. Upstream `test_multiply` final case."""
    a = _iv(
        np.array([2, -3, -2, 2, -3, -2, 2, -3, -2], np.float32),
        np.array([3, -2, 3, 3, -2, 3, 3, -2, 3], np.float32),
        representation=representation,
    )
    b = _iv(
        np.array([5, 5, 5, -7, -7, -7, -5, -5, -5], np.float32),
        np.array([7, 7, 7, -5, -5, -5, 7, 7, 7], np.float32),
        representation=representation,
    )
    r = ia.multiply(a, b)
    expected_lo = np.float32([10, -21, -14, -21, 10, -21, -15, -21, -15])
    expected_hi = np.float32([21, -10, 21, -10, 21, 14, 21, 15, 21])
    assert_close(ia.lower(r), expected_lo, n_ulp=4)
    assert_close(ia.upper(r), expected_hi, n_ulp=4)


# ─── power: positive/negative bases × even/odd exponents ─────────────


@pytest.mark.parametrize(
    "a,exponent,expected",
    [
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
    ],
)
@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_integer_exponents(a, exponent, expected, representation):
    """Mirrors upstream test_power positive/negative × even/odd cases."""
    a_in = _eq_or_iv(a, representation=representation)
    e_lo, e_hi = _expected(expected)
    r = ia.power(a_in, jnp.asarray(exponent, dtype=jnp.int32))
    assert_close(ia.lower(r), e_lo, n_ulp=2)
    assert_close(ia.upper(r), e_hi, n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_vectorized_array_form(representation):
    """Single test exercising 3 sign patterns simultaneously:
       [-2, 3]^2 = [0, 9]   (straddle)
       [ 2, 3]^2 = [4, 9]   (positive)
       [-3, -2]^2 = [4, 9]  (negative — sign flip swaps)
    Upstream test_power last case."""
    a = _iv(
        np.float32([-2.0, 2.0, -3.0]), np.float32([3.0, 3.0, -2.0]), representation=representation
    )
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert_close(ia.lower(r), np.float32([0.0, 4.0, 4.0]), n_ulp=2)
    assert_close(ia.upper(r), np.float32([9.0, 9.0, 9.0]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── arbitrary_bilinear: dot and matmul bilinears ────────────────────


def test_arbitrary_bilinear_dot_intervals(representation):
    """Bilinear=dot product on two interval vectors. Upstream:
    [(2,3), (5,7)] · [(11,13), (17,19)] = (61, 218).

    Truth via 4-corner enumeration of the dot products: each component-
    wise mul has 4 sign-combinations of the bounds, then sum. Lower
    bound is sum of per-element minimums of the corner products."""
    a = _iv(np.float32([2, 3]), np.float32([5, 7]), representation=representation)
    b = _iv(np.float32([11, 13]), np.float32([17, 19]), representation=representation)
    bilinear = lambda x, y: jnp.dot(x, y)
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    # Upstream expected (61, 218) — but `arbitrary_bilinear` is
    # conservative when both args straddle zero; here both are strictly
    # positive so the sign-pattern split is exact. n_ulp=4 + 2 ulps for
    # the K=2 sum.
    assert_close(ia.lower(r), np.float32(61.0), n_ulp=6)
    assert_close(ia.upper(r), np.float32(218.0), n_ulp=6)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_arbitrary_bilinear_matmul_diag_intervals(representation):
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
        ia.from_endpoints(a_lo, a_hi, like=representation),
        ia.from_endpoints(b_lo, b_hi, like=representation),
        bilinear,
        assume_product=False,
    )
    assert_close(ia.lower(r), np.float32([22, 39]), n_ulp=4)
    assert_close(ia.upper(r), np.float32([85, 133]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_arbitrary_bilinear_array_array():
    """Both args plain arrays — no interval, bilinear evaluates directly.
    Upstream `assert_interval_equal` handles point intervals."""
    a = _arr(np.ones((1, 3)))
    b = _arr(np.ones((3,)))
    bilinear = lambda x, y: jnp.tensordot(x, y, axes=1)
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_close(r, np.float32([3.0]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_arbitrary_bilinear_tensordot_array_interval(representation):
    """Tensordot bilinear, array × interval. Upstream case:
    np.ones((1,3)) tensordot ([0,1,1] interval) = [0, 3]."""
    a = _arr(np.ones((1, 3)))
    b = ia.from_endpoints(_arr(np.zeros(3)), _arr(np.ones(3)), like=representation)
    bilinear = lambda x, y: jnp.tensordot(x, y, axes=1)
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_close(ia.lower(r), np.float32([0.0]), n_ulp=4)
    assert_close(ia.upper(r), np.float32([3.0]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_arbitrary_bilinear_tensordot_interval_array(representation):
    """Tensordot bilinear, interval × array. Symmetric to the above."""
    a = ia.from_endpoints(_arr(np.zeros((1, 3))), _arr(np.ones((1, 3))), like=representation)
    b = _arr(np.ones(3))
    bilinear = lambda x, y: jnp.tensordot(x, y, axes=1)
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_close(ia.lower(r), np.float32([0.0]), n_ulp=4)
    assert_close(ia.upper(r), np.float32([3.0]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ════════════════════════════════════════════════════════════════════
#                          HARDENING — Pri 1
# ════════════════════════════════════════════════════════════════════
# Documented-correctness behaviors with previously-zero coverage.


# ─── power: negative exponent + zero-crossing → ±inf saturation ──────


def test_power_negative_exp_negative_interval_no_zero(representation):
    """`[-2, -0.5]^-1` — interval doesn't touch zero, no saturation.
    `(-2)^-1 = -0.5`, `(-0.5)^-1 = -2`. Min/max of endpoints → [-2, -0.5].
    Production lines 458-470: contains_zero_loose=False, so no NaN/inf
    branch fires; standard endpoint enumeration. n_ulp=2 (1/x + min/max)."""
    a = _iv([-2.0], [-0.5], representation=representation)
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert_close(ia.lower(r), np.float32([-2.0]), n_ulp=2)
    assert_close(ia.upper(r), np.float32([-0.5]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_negative_exp_negative_interval_even_exponent(representation):
    """`[-2, -0.5]^-2` — even negative exponent; 1/x^2 monotone over a
    strictly-negative interval. (-2)^-2 = 0.25, (-0.5)^-2 = 4.
    No zero-crossing → no saturation; locks in finite branch."""
    a = _iv([-2.0], [-0.5], representation=representation)
    r = ia.power(a, jnp.asarray(-2, dtype=jnp.int32))
    assert_close(ia.lower(r), np.float32([0.25]), n_ulp=2)
    assert_close(ia.upper(r), np.float32([4.0]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_negative_exp_zero_crossing_saturates_to_pm_inf(representation):
    """`[-1, 1]^-1` — interval STRICTLY contains zero. Production
    lines 467-469: `is_neg_exp_singular = (exp<0) AND contains_zero_loose`,
    saturate to [-inf, +inf]. Lock-in the documented saturation behavior."""
    a = _iv([-1.0], [1.0], representation=representation)
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert np.isneginf(np.asarray(ia.lower(r))[0]), f"expected -inf lower, got {ia.lower(r)}"
    assert np.isposinf(np.asarray(ia.upper(r))[0]), f"expected +inf upper, got {ia.upper(r)}"


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_negative_exp_touching_zero_saturates(representation):
    """`[0, 1]^-1` — interval touches zero at lower. `contains_zero_loose`
    is True (lower<=0 and upper>=0). Saturates to [-inf, +inf]."""
    a = _iv([0.0], [1.0], representation=representation)
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    assert np.isneginf(np.asarray(ia.lower(r))[0])
    assert np.isposinf(np.asarray(ia.upper(r))[0])


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_negative_exp_degenerate_at_zero_saturates(representation):
    """`[0, 0]^-2` — degenerate interval at zero. Singular for any
    negative exponent. Must saturate to [-inf, +inf]."""
    a = _iv([0.0], [0.0], representation=representation)
    r = ia.power(a, jnp.asarray(-2, dtype=jnp.int32))
    assert np.isneginf(np.asarray(ia.lower(r))[0])
    assert np.isposinf(np.asarray(ia.upper(r))[0])


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_negative_exp_zero_crossing_even_exponent_saturates(representation):
    """`[-1, 1]^-2` — even negative exponent over zero-crossing interval.
    True range of 1/x^2 over [-1,1]\\{0} is [1, +inf]. Production
    saturates to [-inf, +inf] uniformly for any negative exponent that
    hits zero (per docstring: ±inf is the right answer for 1/[-1,1])."""
    a = _iv([-1.0], [1.0], representation=representation)
    r = ia.power(a, jnp.asarray(-2, dtype=jnp.int32))
    assert np.isneginf(np.asarray(ia.lower(r))[0])
    assert np.isposinf(np.asarray(ia.upper(r))[0])


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_power_negative_exp_vectorized_mixed_saturation(representation):
    """Vector with mixed elements: one safe (no zero), one saturating.
    Verifies the saturation mask is per-element, not whole-array."""
    a = _iv(
        [-2.0, -1.0], [-0.5, 1.0], representation=representation
    )  # 1st: strictly neg; 2nd: crosses 0
    r = ia.power(a, jnp.asarray(-1, dtype=jnp.int32))
    lo = np.asarray(ia.lower(r))
    hi = np.asarray(ia.upper(r))
    # First element finite ≈ [-2, -0.5]
    assert np.isfinite(lo[0]) and np.isfinite(hi[0])
    assert_close(lo[:1], np.float32([-2.0]), n_ulp=2)
    assert_close(hi[:1], np.float32([-0.5]), n_ulp=2)
    # Second element saturated
    assert np.isneginf(lo[1]) and np.isposinf(hi[1])


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── intersect: NaN saturation on disjoint, edge cases ───────────────


def test_intersect_disjoint_yields_nan(representation):
    """Production lines 416-421: when `max(a_lo,b_lo) > min(a_hi,b_hi)`,
    the empty result is saturated to NaN on both endpoints. Locks in
    the documented sentinel behavior."""
    a = _iv([0.0], [1.0], representation=representation)
    b = _iv([2.0], [3.0], representation=representation)
    r = ia.intersect(a, b)
    assert np.all(np.isnan(np.asarray(ia.lower(r))))
    assert np.all(np.isnan(np.asarray(ia.upper(r))))


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_intersect_touching_at_single_point_yields_degenerate(representation):
    """`[0,1] ∩ [1,2] = [1,1]` — touching at a single point. Production
    `empty = new_lo > new_hi`; equality case keeps the point bracket
    (no NaN). Locks in the boundary semantics."""
    a = _iv([0.0], [1.0], representation=representation)
    b = _iv([1.0], [2.0], representation=representation)
    r = ia.intersect(a, b)
    assert_close(ia.lower(r), np.float32([1.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([1.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_intersect_identical_intervals(representation):
    """`[a,b] ∩ [a,b] = [a,b]` — idempotence on identical operands."""
    a = _iv([0.5, -1.0], [2.0, 3.0], representation=representation)
    b = _iv([0.5, -1.0], [2.0, 3.0], representation=representation)
    r = ia.intersect(a, b)
    assert_close(ia.lower(r), np.float32([0.5, -1.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([2.0, 3.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_intersect_one_contains_the_other(representation):
    """`[0,5] ∩ [1,2] = [1,2]` — outer ∩ inner returns inner."""
    a = _iv([0.0], [5.0], representation=representation)
    b = _iv([1.0], [2.0], representation=representation)
    r = ia.intersect(a, b)
    assert_close(ia.lower(r), np.float32([1.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([2.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_intersect_vectorized_mixed_overlap_disjoint(representation):
    """Vectorized: cell 0 overlaps → finite intersection; cell 1
    disjoint → NaN on that cell only. Verifies the empty-mask is
    per-element, not whole-array."""
    a = _iv([0.0, 0.0], [2.0, 1.0], representation=representation)
    b = _iv([1.0, 5.0], [3.0, 6.0], representation=representation)
    r = ia.intersect(a, b)
    lo = np.asarray(ia.lower(r))
    hi = np.asarray(ia.upper(r))
    # Cell 0: overlap [1, 2]
    assert lo[0] == np.float32(1.0) and hi[0] == np.float32(2.0)
    # Cell 1: disjoint [0,1] vs [5,6] → NaN
    assert np.isnan(lo[1]) and np.isnan(hi[1])


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── apply_elementwise_fn: decreasing branch + invalid + array ───────


def test_apply_elementwise_fn_decreasing_negation(representation):
    """`fn = -x` is monotone decreasing. Production line 162: returns
    `Interval(fn(upper), fn(lower))` — endpoints swap. For `[0,1]`,
    fn(1)=-1, fn(0)=0 → result [-1, 0]. Single fused op → n_ulp=1."""
    a = _iv([0.0, 1.0], [1.0, 2.0], representation=representation)
    r = ia.apply_elementwise_fn(a, lambda x: -x, monotone="decreasing")
    # fn(upper) = -[1, 2] = [-1, -2]   → lower
    # fn(lower) = -[0, 1] = [0, -1]    → upper
    assert_close(ia.lower(r), np.float32([-1.0, -2.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([0.0, -1.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_apply_elementwise_fn_decreasing_exp_neg(representation):
    """`exp(-x)` is monotone decreasing. fn(upper) < fn(lower). Vendor
    exp accuracy ~2 ulps; min/swap structural → n_ulp=4."""
    a = _iv([0.0, 1.0], [1.0, 2.0], representation=representation)
    fn = lambda x: jnp.exp(-x)
    r = ia.apply_elementwise_fn(a, fn, monotone="decreasing")
    # Lower = exp(-upper) = [exp(-1), exp(-2)]
    # Upper = exp(-lower) = [exp(0), exp(-1)]
    assert_close(ia.lower(r), np.float32([np.exp(-1.0), np.exp(-2.0)]), n_ulp=4)
    assert_close(ia.upper(r), np.float32([np.exp(0.0), np.exp(-1.0)]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_apply_elementwise_fn_invalid_monotone_raises(representation):
    """Production lines 163-166: invalid `monotone` value raises
    ValueError with a documentation-pointer message."""
    a = _iv([0.0], [1.0], representation=representation)
    with pytest.raises(ValueError, match="monotone must be"):
        ia.apply_elementwise_fn(a, jnp.exp, monotone="not_a_direction")


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_apply_elementwise_fn_array_pass_through(representation):
    """Production line 158: non-Interval input → fn applied directly,
    bare array returned. No interval-bracket wrapping."""
    a = _arr([0.0, 1.0, 2.0])
    r = ia.apply_elementwise_fn(a, jnp.exp)
    # Result is a bare array, not an Interval.
    assert not isinstance(r, representation), (
        f"expected bare array pass-through, got {type(r).__name__}"
    )
    assert_close(r, np.float32([np.exp(0.0), np.exp(1.0), np.exp(2.0)]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ════════════════════════════════════════════════════════════════════
#                          HARDENING — Pri 2
# ════════════════════════════════════════════════════════════════════
# Dispatch branches with previously-partial coverage.


# ─── at_set: 4 branches + ValueError fallthrough ─────────────────────


def test_at_set_array_base_array_value(representation):
    """Branch 1: array base + scalar/array value. Production lines
    498-499: `a.at[indices].set(values)` direct, returns bare array."""
    a = _arr([10.0, 20.0, 30.0])
    r = ia.at_set(a, 1, 99.0)
    assert not isinstance(r, representation)
    assert_close(r, np.float32([10.0, 99.0, 30.0]), n_ulp=0, abs_floor=np.finfo(np.float32).tiny)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_at_set_array_base_interval_value(representation):
    """Branch 2: array base + Interval value. Production lines 500-503:
    splits into lower_set / upper_set, returns Interval."""
    a = _arr([10.0, 20.0, 30.0])
    iv = ia.from_endpoints(_arr(1.0), _arr(3.0), like=representation)
    r = ia.at_set(a, 1, iv)
    assert isinstance(r, representation)
    assert_close(
        ia.lower(r),
        np.float32([10.0, 1.0, 30.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        ia.upper(r),
        np.float32([10.0, 3.0, 30.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_at_set_interval_base_array_value(representation):
    """Branch 4 (production lines 508-511): Interval base + scalar value.
    Both endpoints get the same scalar at the index."""
    a = _iv([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], representation=representation)
    r = ia.at_set(a, 1, _arr(5.0))
    assert isinstance(r, representation)
    assert_close(
        ia.lower(r),
        np.float32([0.0, 5.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        ia.upper(r),
        np.float32([1.0, 5.0, 1.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_at_set_invalid_types_raises():
    """Production lines 512-513: fall-through raises ValueError with
    documented message. Pass non-array, non-Interval types."""

    class NotArrayOrInterval:
        pass

    with pytest.raises(TypeError, match="Invalid types for at_set"):
        ia.at_set(NotArrayOrInterval(), 0, 1.0)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── at_add: 4 branches + ValueError fallthrough ─────────────────────


def test_at_add_array_base_array_value(representation):
    """Branch 1 (production lines 528-529): array base + array value,
    returns bare array."""
    a = _arr([10.0, 20.0, 30.0])
    r = ia.at_add(a, 1, 0.5)
    assert not isinstance(r, representation)
    assert_close(r, np.float32([10.0, 20.5, 30.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_at_add_array_base_interval_value(representation):
    """Branch 2 (production lines 530-533): array base + Interval value,
    returns Interval — base broadcast onto both endpoints, plus lo/hi."""
    a = _arr([10.0, 20.0, 30.0])
    iv = ia.from_endpoints(_arr(1.0), _arr(3.0), like=representation)
    r = ia.at_add(a, 1, iv)
    assert isinstance(r, representation)
    assert_close(ia.lower(r), np.float32([10.0, 21.0, 30.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([10.0, 23.0, 30.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_at_add_interval_base_interval_value(representation):
    """Branch 3 (production lines 534-537): Interval base + Interval
    value. Lower of base + lower of value at index, etc."""
    a = _iv([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], representation=representation)
    iv = ia.from_endpoints(_arr(1.0), _arr(3.0), like=representation)
    r = ia.at_add(a, 1, iv)
    assert isinstance(r, representation)
    assert_close(ia.lower(r), np.float32([0.0, 1.0, 0.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([1.0, 4.0, 1.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_at_add_invalid_types_raises():
    """Production lines 542-543: fall-through ValueError."""

    class NotArrayOrInterval:
        pass

    with pytest.raises(TypeError, match="Invalid types for at_add"):
        ia.at_add(NotArrayOrInterval(), 0, 1.0)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── prod: non-trivial reductions ────────────────────────────────────


def test_prod_three_positive_factors(representation):
    """Three strictly-positive intervals reduce monotonically.
    [1,2]*[2,3]*[3,4]: lower = 1*2*3 = 6, upper = 2*3*4 = 24.
    Two scan-multiplies → 4 corners each → n_ulp=8."""
    a = _iv([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], representation=representation)
    r = ia.prod(a, axis=0)
    # Result is a scalar (0-d) since axis collapses len-3 into shape ().
    assert_close(np.atleast_1d(np.asarray(ia.lower(r))), np.float32([6.0]), n_ulp=8)
    assert_close(np.atleast_1d(np.asarray(ia.upper(r))), np.float32([24.0]), n_ulp=8)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_prod_mixed_sign_factors(representation):
    """Mixed-sign reduction: [-1,1]*[2,3]*[-3,-2].
    Step 1: [-1,1]*[2,3] = [-3, 3] (corners: -3,-2,2,3).
    Step 2: [-3,3]*[-3,-2] = [-9, 9] (corners: 9,6,-9,-6).
    Two 4-corner steps → n_ulp=8."""
    a = _iv([-1.0, 2.0, -3.0], [1.0, 3.0, -2.0], representation=representation)
    r = ia.prod(a, axis=0)
    assert_close(np.atleast_1d(np.asarray(ia.lower(r))), np.float32([-9.0]), n_ulp=8)
    assert_close(np.atleast_1d(np.asarray(ia.upper(r))), np.float32([9.0]), n_ulp=8)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_prod_straddle_zero_factor(representation):
    """Reduction including a zero-straddling factor pins lower≤0 and
    upper≥0. [1,2]*[-1,1] = [-2, 2]."""
    a = _iv([1.0, -1.0], [2.0, 1.0], representation=representation)
    r = ia.prod(a, axis=0)
    assert_close(np.atleast_1d(np.asarray(ia.lower(r))), np.float32([-2.0]), n_ulp=4)
    assert_close(np.atleast_1d(np.asarray(ia.upper(r))), np.float32([2.0]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_prod_unroll_false_branch(representation):
    """`unroll=False` exercises the rolled `jax.lax.scan` path.
    Same input as a known-good unroll=True case → same result."""
    a = _iv([1.0, 2.0], [2.0, 3.0], representation=representation)
    r_rolled = ia.prod(a, axis=0, unroll=False)
    r_unrolled = ia.prod(a, axis=0, unroll=True)
    assert_close(
        np.atleast_1d(np.asarray(ia.lower(r_rolled))),
        np.atleast_1d(np.asarray(ia.lower(r_unrolled))),
        n_ulp=1,
    )
    assert_close(
        np.atleast_1d(np.asarray(ia.upper(r_rolled))),
        np.atleast_1d(np.asarray(ia.upper(r_unrolled))),
        n_ulp=1,
    )
    assert_close(np.atleast_1d(np.asarray(ia.lower(r_rolled))), np.float32([2.0]), n_ulp=4)
    assert_close(np.atleast_1d(np.asarray(ia.upper(r_rolled))), np.float32([6.0]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_prod_along_inner_axis_2d(representation):
    """2-D input, reduce over axis=1 (inner). Each row has 2 factors:
    row 0: [1,2]*[3,4] = [3, 8].
    row 1: [2,3]*[4,5] = [8, 15]."""
    a = _iv([[1.0, 3.0], [2.0, 4.0]], [[2.0, 4.0], [3.0, 5.0]], representation=representation)
    r = ia.prod(a, axis=1)
    assert_close(np.asarray(ia.lower(r)), np.float32([3.0, 8.0]), n_ulp=4)
    assert_close(np.asarray(ia.upper(r)), np.float32([8.0, 15.0]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ════════════════════════════════════════════════════════════════════
#                          HARDENING — Pri 3
# ════════════════════════════════════════════════════════════════════
# Boundary / mode / axis coverage on existing ops.


# ─── add / subtract: empty-shape branch ──────────────────────────────


def test_add_empty_shape_branch(representation):
    """Production lines 109-110: both inputs of shape (0,) — early
    return path. Result must have shape (0,) and the same dtype."""
    a = ia.from_endpoints(jnp.zeros(0), jnp.zeros(0), like=representation)
    b = ia.from_endpoints(jnp.zeros(0), jnp.zeros(0), like=representation)
    r = ia.add(a, b)
    assert isinstance(r, representation)
    assert ia.lower(r).shape == (0,)
    assert ia.upper(r).shape == (0,)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_add_empty_a_nonempty_b_returns_b(representation):
    """Production lines 105-106: a empty, b non-empty → returns b.
    Locks in the asymmetric early-return."""
    a = ia.from_endpoints(jnp.zeros(0), jnp.zeros(0), like=representation)
    b = _iv([1.0, 2.0], [3.0, 4.0], representation=representation)
    r = ia.add(a, b)
    assert isinstance(r, representation)
    assert_close(ia.lower(r), np.float32([1.0, 2.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([3.0, 4.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_add_nonempty_a_empty_b_returns_a(representation):
    """Production lines 107-108: a non-empty, b empty → returns a."""
    a = _iv([1.0, 2.0], [3.0, 4.0], representation=representation)
    b = ia.from_endpoints(jnp.zeros(0), jnp.zeros(0), like=representation)
    r = ia.add(a, b)
    assert isinstance(r, representation)
    assert_close(ia.lower(r), np.float32([1.0, 2.0]), n_ulp=1)
    assert_close(ia.upper(r), np.float32([3.0, 4.0]), n_ulp=1)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── sum: keepdims, axis=None, multi-axis ────────────────────────────


def test_sum_keepdims_preserves_rank(representation):
    """`keepdims=True` must keep a length-1 axis where the reduction
    happened. Sum over axis=0 of a (2,2) → shape (1,2)."""
    a = _iv([[1.0, 2.0], [3.0, 4.0]], [[2.0, 3.0], [4.0, 5.0]], representation=representation)
    r = ia.sum(a, axis=0, keepdims=True)
    assert ia.lower(r).shape == (1, 2)
    assert ia.upper(r).shape == (1, 2)
    assert_close(np.asarray(ia.lower(r)), np.float32([[4.0, 6.0]]), n_ulp=2)
    assert_close(np.asarray(ia.upper(r)), np.float32([[6.0, 8.0]]), n_ulp=2)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_sum_axis_none_full_reduction(representation):
    """`axis=None` collapses to a scalar. Sum 4 elems → n_ulp=4."""
    a = _iv([[1.0, 2.0], [3.0, 4.0]], [[2.0, 3.0], [4.0, 5.0]], representation=representation)
    r = ia.sum(a, axis=None)
    assert np.asarray(ia.lower(r)).shape == ()
    assert_close(np.atleast_1d(np.asarray(ia.lower(r))), np.float32([10.0]), n_ulp=4)
    assert_close(np.atleast_1d(np.asarray(ia.upper(r))), np.float32([14.0]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_sum_multi_axis_tuple(representation):
    """Tuple axis collapses both dims. Same total as axis=None."""
    a = _iv([[1.0, 2.0], [3.0, 4.0]], [[2.0, 3.0], [4.0, 5.0]], representation=representation)
    r = ia.sum(a, axis=(0, 1))
    assert_close(np.atleast_1d(np.asarray(ia.lower(r))), np.float32([10.0]), n_ulp=4)
    assert_close(np.atleast_1d(np.asarray(ia.upper(r))), np.float32([14.0]), n_ulp=4)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── pad: edge / reflect / non-zero constant ─────────────────────────


def test_pad_edge_mode(representation):
    """`mode='edge'` replicates boundary values. No arithmetic →
    bit-precise."""
    a = _iv([1.0, 2.0], [3.0, 4.0], representation=representation)
    r = ia.pad(a, (1, 1), mode="edge")
    assert_close(
        np.asarray(ia.lower(r)),
        np.float32([1.0, 1.0, 2.0, 2.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        np.float32([3.0, 3.0, 4.0, 4.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_pad_reflect_mode(representation):
    """`mode='reflect'` mirrors values around the edge (excluding the
    edge itself). For input length 3: pad reflects the interior. No
    arithmetic → bit-precise."""
    a = _iv([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], representation=representation)
    r = ia.pad(a, (1, 1), mode="reflect")
    # Reflect: [interior_2, original..., interior_n-1]
    # For [1,2,3]: pad → [2, 1,2,3, 2]
    assert_close(
        np.asarray(ia.lower(r)),
        np.float32([2.0, 1.0, 2.0, 3.0, 2.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        np.float32([5.0, 4.0, 5.0, 6.0, 5.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_pad_constant_nonzero_value(representation):
    """Constant pad with a non-zero value via kwargs. Tests forwarding
    of `constant_values` through `jnp.pad`."""
    a = _iv([1.0, 2.0], [3.0, 4.0], representation=representation)
    r = ia.pad(a, (1, 1), mode="constant", constant_values=7.0)
    assert_close(
        np.asarray(ia.lower(r)),
        np.float32([7.0, 1.0, 2.0, 7.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        np.float32([7.0, 3.0, 4.0, 7.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_pad_mode_wrap_lower_and_upper_independent(representation):
    """`mode='wrap'` cycles boundary values from the opposite end.
    Both lower and upper bounds must be wrap-padded independently;
    no arithmetic → bit-precise. For input [1,2,3] with pad (1,1):
    wrap → [3, 1,2,3, 1]. Cross-checks against `jnp.pad(..., 'wrap')`
    cell-wise for both endpoints to confirm the kwarg + mode are
    forwarded to `jnp.pad` for *each* of `a.lower` and `a.upper`
    (not just one)."""
    a = _iv([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], representation=representation)
    r = ia.pad(a, (1, 1), mode="wrap")
    expected_lower = np.asarray(jnp.pad(ia.lower(a), (1, 1), mode="wrap"))
    expected_upper = np.asarray(jnp.pad(ia.upper(a), (1, 1), mode="wrap"))
    # Sanity: wrap is non-trivial here (differs from reflect/edge).
    assert not np.array_equal(expected_lower, np.float32([1.0, 1.0, 2.0, 3.0, 3.0]))
    assert_close(
        np.asarray(ia.lower(r)),
        expected_lower,
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        expected_upper,
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    # Pin the explicit cyclic pattern for [1,2,3] → [3,1,2,3,1].
    assert_close(
        np.asarray(ia.lower(r)),
        np.float32([3.0, 1.0, 2.0, 3.0, 1.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        np.float32([6.0, 4.0, 5.0, 6.0, 4.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_pad_mode_symmetric(representation):
    """`mode='symmetric'` mirrors values around the edge *including*
    the edge itself — distinct from `reflect`, which excludes the edge.
    For input [1,2,3] with pad (1,1):
      symmetric → [1, 1,2,3, 3]   (edge value duplicated on the fold)
      reflect   → [2, 1,2,3, 2]   (interior value mirrored)
    No arithmetic → bit-precise. Cross-checks against `jnp.pad(...,
    'symmetric')` cell-wise for both lower and upper."""
    a = _iv([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], representation=representation)
    r = ia.pad(a, (1, 1), mode="symmetric")
    expected_lower = np.asarray(jnp.pad(ia.lower(a), (1, 1), mode="symmetric"))
    expected_upper = np.asarray(jnp.pad(ia.upper(a), (1, 1), mode="symmetric"))
    # Sanity: symmetric on length-3 differs from reflect (the spec
    # asked us to confirm this so we don't accidentally duplicate the
    # reflect test).
    reflect_lower = np.asarray(jnp.pad(ia.lower(a), (1, 1), mode="reflect"))
    assert not np.array_equal(expected_lower, reflect_lower), (
        "symmetric and reflect must differ on length-3 input"
    )
    assert_close(
        np.asarray(ia.lower(r)),
        expected_lower,
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        expected_upper,
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    # Pin the explicit symmetric pattern.
    assert_close(
        np.asarray(ia.lower(r)),
        np.float32([1.0, 1.0, 2.0, 3.0, 3.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        np.float32([4.0, 4.0, 5.0, 6.0, 6.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── append: non-zero axis ───────────────────────────────────────────


def test_append_axis_one_2d(representation):
    """Append along axis=1 stacks columns. No arithmetic → bit-precise."""
    a = _iv([[1.0, 2.0]], [[2.0, 3.0]], representation=representation)
    b = _iv([[3.0, 4.0]], [[4.0, 5.0]], representation=representation)
    r = ia.append(a, b, axis=1)
    assert ia.lower(r).shape == (1, 4)
    assert_close(
        np.asarray(ia.lower(r)),
        np.float32([[1.0, 2.0, 3.0, 4.0]]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        np.float32([[2.0, 3.0, 4.0, 5.0]]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
# ─── arbitrary_product_bilinear: ValueError shape guard ──────────────


def test_arbitrary_product_bilinear_shape_guard_raises(representation):
    """Production lines 198-206: two interval operands with shapes that
    cannot broadcast together raise ValueError. This is the soundness
    guard against accidentally routing a contracting bilinear (dot,
    matmul) through `assume_product=True` — the 4-corner enumeration
    would under-approximate. Use shape (3,) vs (4,)."""
    a = ia.from_endpoints(jnp.zeros((3,)), jnp.ones((3,)), like=representation)
    b = ia.from_endpoints(jnp.zeros((4,)), jnp.ones((4,)), like=representation)
    with pytest.raises(ValueError, match="broadcast-compatible interval shapes"):
        ia.arbitrary_product_bilinear(a, b, lambda x, y: x * y)


@pytest.mark.no_required_axes  # operation-correctness fp32 fixture; numeric dtype matrix lives in *_dtype_preserved tests below
def test_arbitrary_product_bilinear_compatible_shapes_no_raise(representation):
    """Negative case — broadcast-compatible shapes (3,1) and (1,3) tile
    to (3,3) without contraction; the guard must NOT fire. Result is
    the 4-corner outer-product."""
    a = ia.from_endpoints(jnp.zeros((3, 1)), jnp.ones((3, 1)), like=representation)
    b = ia.from_endpoints(jnp.zeros((1, 3)), jnp.ones((1, 3)), like=representation)
    r = ia.arbitrary_product_bilinear(a, b, lambda x, y: x * y)
    assert isinstance(r, representation)
    assert ia.lower(r).shape == (3, 3)


# ════════════════════════════════════════════════════════════════════
#                          HARDENING — Pri 4
# ════════════════════════════════════════════════════════════════════
# Systematic dtype axis: fp32 + fp64 across IA ops. fp64 hits the same
# code paths; locks in dtype preservation and that no path silently
# casts to fp32.


@pytest.mark.parametrize("dtype", _DTYPES)
def test_add_dtype_preserved(dtype, representation):
    """add over both fp dtypes: result dtype matches input dtype."""
    a = _iv([1.0, 2.0], [2.0, 3.0], dtype=dtype, representation=representation)
    b = _iv([10.0, 20.0], [11.0, 21.0], dtype=dtype, representation=representation)
    r = ia.add(a, b)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)
    np_dt = _np_dtype_for(dtype)
    assert_close(np.asarray(ia.lower(r)), np.asarray([11.0, 22.0], np_dt), n_ulp=1)
    assert_close(np.asarray(ia.upper(r)), np.asarray([13.0, 24.0], np_dt), n_ulp=1)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_subtract_dtype_preserved(dtype, representation):
    a = _iv([10.0], [20.0], dtype=dtype, representation=representation)
    b = _iv([1.0], [2.0], dtype=dtype, representation=representation)
    r = ia.subtract(a, b)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)
    np_dt = _np_dtype_for(dtype)
    assert_close(np.asarray(ia.lower(r)), np.asarray([8.0], np_dt), n_ulp=1)
    assert_close(np.asarray(ia.upper(r)), np.asarray([19.0], np_dt), n_ulp=1)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_multiply_dtype_preserved(dtype, representation):
    """multiply uses arbitrary_product_bilinear → 4 corners."""
    a = _iv([-2.0, 1.0], [3.0, 2.0], dtype=dtype, representation=representation)
    b = _iv([1.0, -1.0], [2.0, 3.0], dtype=dtype, representation=representation)
    r = ia.multiply(a, b)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)
    # Just check the values are finite and not NaN; exact corners
    # already covered for fp32.
    assert np.all(np.isfinite(np.asarray(ia.lower(r))))
    assert np.all(np.isfinite(np.asarray(ia.upper(r))))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_power_dtype_preserved(dtype, representation):
    a = _iv([1.0, 2.0], [2.0, 3.0], dtype=dtype, representation=representation)
    r = ia.power(a, jnp.asarray(2, dtype=jnp.int32))
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)
    np_dt = _np_dtype_for(dtype)
    assert_close(np.asarray(ia.lower(r)), np.asarray([1.0, 4.0], np_dt), n_ulp=2)
    assert_close(np.asarray(ia.upper(r)), np.asarray([4.0, 9.0], np_dt), n_ulp=2)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_dtype_preserved(dtype, representation):
    """arbitrary_bilinear with assume_product=False, both intervals
    (conservative path). Locks in dtype preservation through the
    sign-split branch."""
    import warnings as _w

    a = _iv([1.0], [3.0], dtype=dtype, representation=representation)
    b = _iv([-2.0], [4.0], dtype=dtype, representation=representation)
    bilinear = lambda x, y: x * y
    with _w.catch_warnings():
        _w.simplefilter("ignore", ia.ConservativeBilinearWarning)
        r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_apply_elementwise_fn_dtype_preserved(dtype, representation):
    a = _iv([0.0, 1.0], [1.0, 2.0], dtype=dtype, representation=representation)
    r = ia.apply_elementwise_fn(a, jnp.exp)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_intersect_dtype_preserved(dtype, representation):
    """intersect uses jnp.minimum/maximum — result dtype matches input.
    NaN is representable in both fp32 and fp64."""
    a = _iv([0.0], [2.0], dtype=dtype, representation=representation)
    b = _iv([1.0], [3.0], dtype=dtype, representation=representation)
    r = ia.intersect(a, b)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)
    np_dt = _np_dtype_for(dtype)
    assert_close(np.asarray(ia.lower(r)), np.asarray([1.0], np_dt), n_ulp=1)
    assert_close(np.asarray(ia.upper(r)), np.asarray([2.0], np_dt), n_ulp=1)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_sum_dtype_preserved(dtype, representation):
    a = _iv(
        [[1.0, 2.0], [3.0, 4.0]],
        [[2.0, 3.0], [4.0, 5.0]],
        dtype=dtype,
        representation=representation,
    )
    r = ia.sum(a, axis=0)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_prod_dtype_preserved(dtype, representation):
    a = _iv([1.0, 2.0], [2.0, 3.0], dtype=dtype, representation=representation)
    r = ia.prod(a, axis=0)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)


# ─── arbitrary_bilinear: fp64 value-correctness (parametric) ─────────
# The IA hardening pass added fp64 to `arbitrary_bilinear` for dtype
# preservation only. These tests parametrize the existing concrete
# value-correctness cells (dot, matmul-diag, scalar-mul) over both
# dtypes — same n_ulp budget; fp64 just gets a smaller absolute slack
# because eps is smaller.


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_dot_intervals_value_correct(dtype, representation):
    """[2,5] · [3,7] dot [11,17] · [13,19] = [61, 218] for strictly-
    positive bounds (sign-pattern split is exact). n_ulp=6 (4-corner
    enumeration + K=2 sum)."""
    np_dt = _np_dtype_for(dtype)
    a = _iv(
        np.asarray([2, 3], np_dt),
        np.asarray([5, 7], np_dt),
        dtype=dtype,
        representation=representation,
    )
    b = _iv(
        np.asarray([11, 13], np_dt),
        np.asarray([17, 19], np_dt),
        dtype=dtype,
        representation=representation,
    )
    bilinear = lambda x, y: jnp.dot(x, y)
    r = ia.arbitrary_bilinear(a, b, bilinear, assume_product=False)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)
    assert_close(ia.lower(r), np.asarray(61.0, np_dt), n_ulp=6)
    assert_close(ia.upper(r), np.asarray(218.0, np_dt), n_ulp=6)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_matmul_diag_intervals_value_correct(dtype, representation):
    """diag([2,3])..diag([5,7]) @ [11,13]..[17,19]: lower=[22,39],
    upper=[85,133]. assume_product=False with one array operand → tight
    sign-aware bound. n_ulp=4."""
    np_dt = _np_dtype_for(dtype)
    a_lo = jnp.diag(_arr(np.asarray([2, 3], np_dt), dtype=dtype))
    a_hi = jnp.diag(_arr(np.asarray([5, 7], np_dt), dtype=dtype))
    b_lo = _arr(np.asarray([11, 13], np_dt), dtype=dtype)
    b_hi = _arr(np.asarray([17, 19], np_dt), dtype=dtype)
    bilinear = lambda x, y: jnp.matmul(x, y)
    r = ia.arbitrary_bilinear(
        ia.from_endpoints(a_lo, a_hi, like=representation),
        ia.from_endpoints(b_lo, b_hi, like=representation),
        bilinear,
        assume_product=False,
    )
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)
    assert_close(ia.lower(r), np.asarray([22, 39], np_dt), n_ulp=4)
    assert_close(ia.upper(r), np.asarray([85, 133], np_dt), n_ulp=4)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_scalar_mul_array_interval_value_correct(dtype, representation):
    """Scalar array × straddling interval: 2 * [-1, 3] = [-2, 6]. Mixed
    array/interval routes through the `binary_interval_operator` tighter
    path (not the conservative sign-split). n_ulp=2."""
    np_dt = _np_dtype_for(dtype)
    a = _arr(np.asarray([2.0], np_dt), dtype=dtype)
    b = _iv([-1.0], [3.0], dtype=dtype, representation=representation)
    r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
    assert_dtype(ia.lower(r), dtype)
    assert_dtype(ia.upper(r), dtype)
    assert_close(ia.lower(r), np.asarray([-2.0], np_dt), n_ulp=2)
    assert_close(ia.upper(r), np.asarray([6.0], np_dt), n_ulp=2)


# ─── arbitrary_bilinear ──────────────────────────────────────────────
# Folded in from tests/unit/test_arbitrary_bilinear.py: branch coverage
# beyond the value-correctness cases above — sign-pattern enclosure
# against 4-corner truth, interval×array swap, validity-via-sampling,
# `assume_product=True` fast path, and the output-width invariant.


def _sample_in(a_lo, a_hi, n_samples, rng):
    """Uniformly sample n points in box [a_lo, a_hi]. Returns array of
    shape (n_samples,) + a_lo.shape with dtype matching `a_lo`."""
    a_lo = np.asarray(a_lo)
    a_hi = np.asarray(a_hi)
    u = rng.uniform(0, 1, (n_samples, *a_lo.shape)).astype(a_lo.dtype)
    return a_lo[None] + u * (a_hi - a_lo)[None]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "a_lo,a_hi,b_lo,b_hi",
    [
        ([1.0], [3.0], [2.0], [4.0]),  # both positive
        ([-3.0], [-1.0], [-4.0], [-1.0]),  # both negative
        ([-2.0], [3.0], [1.0], [2.0]),  # a straddles
        ([-2.0], [3.0], [-1.0], [4.0]),  # both straddle (conservative case)
    ],
)
def test_arbitrary_bilinear_encloses_4corner_truth_scalar_mul(
    a_lo, a_hi, b_lo, b_hi, dtype, representation
):
    """`arbitrary_bilinear` (assume_product=False) is a CONSERVATIVE
    enclosure — it splits each operand into positive/negative parts
    and bounds the product via 4 sign-pattern terms. The result is
    guaranteed to enclose the 4-corner truth, but is tighter than truth
    only when one operand has a definite sign. When both straddle zero,
    the bound is strictly looser than the corner enumeration.

    Test enclosure (not equality)."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv(a_lo, a_hi, dtype=dtype, representation=representation)
    b = _iv(b_lo, b_hi, dtype=dtype, representation=representation)
    r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)

    a_lo_n = np.asarray(a_lo, np_dtype)
    a_hi_n = np.asarray(a_hi, np_dtype)
    b_lo_n = np.asarray(b_lo, np_dtype)
    b_hi_n = np.asarray(b_hi, np_dtype)
    corners = [a_lo_n * b_lo_n, a_lo_n * b_hi_n, a_hi_n * b_lo_n, a_hi_n * b_hi_n]
    truth_lo = np.minimum.reduce(corners)
    truth_hi = np.maximum.reduce(corners)

    out_lo = np.asarray(ia.lower(r))
    out_hi = np.asarray(ia.upper(r))
    eps = np.finfo(np_dtype).eps
    # Enclosure: out must contain [truth_lo, truth_hi].
    assert np.all(out_lo <= truth_lo + eps * 4 * np.maximum(np.abs(truth_lo), eps)), (
        f"lower bound not below truth_lo: out_lo={out_lo}, truth_lo={truth_lo}"
    )
    assert np.all(truth_hi - eps * 4 * np.maximum(np.abs(truth_hi), eps) <= out_hi), (
        f"upper bound not above truth_hi: out_hi={out_hi}, truth_hi={truth_hi}"
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_interval_array_scalar_mul(dtype, representation):
    """Interval × array (symmetric to `array_interval`): same monotone
    scaling, args swapped. [-1, 3] * 2 = [-2, 6]."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([-1.0], [3.0], dtype=dtype, representation=representation)
    b = _arr([2.0], dtype=dtype)
    r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
    assert_close(ia.lower(r), np.asarray([-2.0], np_dtype), n_ulp=2, dtype=dtype)
    assert_close(ia.upper(r), np.asarray([6.0], np_dtype), n_ulp=2, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_array_interval_negative_scalar_swaps(dtype, representation):
    """Array (-2) × [1, 3] = [-6, -2]. Negative scalar flips the order
    of the bound endpoints."""
    np_dtype = _np_dtype_for(dtype)
    a = _arr([-2.0], dtype=dtype)
    b = _iv([1.0], [3.0], dtype=dtype, representation=representation)
    r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
    assert_close(ia.lower(r), np.asarray([-6.0], np_dtype), n_ulp=2, dtype=dtype)
    assert_close(ia.upper(r), np.asarray([-2.0], np_dtype), n_ulp=2, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_validity_scalar_mul_random(dtype, representation):
    """For random x ∈ a, y ∈ b: x*y must lie in result. Validates the
    bracket invariant `lower ≤ truth ≤ upper` over 500 (x, y) pairs."""
    np_dtype = _np_dtype_for(dtype)
    rng = np.random.default_rng(0)
    a_lo = rng.uniform(-2, 2, (5,)).astype(np_dtype)
    a_hi = a_lo + rng.uniform(0.1, 1.0, (5,)).astype(np_dtype)
    b_lo = rng.uniform(-2, 2, (5,)).astype(np_dtype)
    b_hi = b_lo + rng.uniform(0.1, 1.0, (5,)).astype(np_dtype)

    r = ia.arbitrary_bilinear(
        ia.from_endpoints(_arr(a_lo, dtype), _arr(a_hi, dtype), like=representation),
        ia.from_endpoints(_arr(b_lo, dtype), _arr(b_hi, dtype), like=representation),
        lambda x, y: x * y,
        assume_product=False,
    )
    out_lo = np.asarray(ia.lower(r))
    out_hi = np.asarray(ia.upper(r))

    eps = np.finfo(np_dtype).eps
    for x in _sample_in(a_lo, a_hi, 100, rng):
        for y in _sample_in(b_lo, b_hi, 5, rng):
            truth = x * y
            slop = 4 * eps * np.maximum(np.abs(truth), eps)
            assert np.all(out_lo <= truth + slop)
            assert np.all(truth - slop <= out_hi)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_dot_general_vector_vector_validity(dtype, representation):
    """Vector-vector dot product via arbitrary_bilinear with
    assume_product=False. Both args interval, contracting axis 0.
    Validity sampling: dot(x, y) ∈ [out_lo, out_hi] for x ∈ a, y ∈ b.
    n_ulp budget is K + 4 (K-deep sum + 4-corner enumeration)."""
    np_dtype = _np_dtype_for(dtype)
    K = 6
    rng = np.random.default_rng(1)
    a_lo = rng.normal(size=(K,)).astype(np_dtype) * 0.5
    a_hi = a_lo + rng.uniform(0.01, 0.1, (K,)).astype(np_dtype)
    b_lo = rng.normal(size=(K,)).astype(np_dtype) * 0.5
    b_hi = b_lo + rng.uniform(0.01, 0.1, (K,)).astype(np_dtype)

    bilinear = lambda x, y: jax.lax.dot_general(x, y, dimension_numbers=(((0,), (0,)), ((), ())))

    r = ia.arbitrary_bilinear(
        ia.from_endpoints(_arr(a_lo, dtype), _arr(a_hi, dtype), like=representation),
        ia.from_endpoints(_arr(b_lo, dtype), _arr(b_hi, dtype), like=representation),
        bilinear,
        assume_product=False,
    )
    out_lo = float(np.asarray(ia.lower(r)))
    out_hi = float(np.asarray(ia.upper(r)))

    eps = np.finfo(np_dtype).eps
    for x in _sample_in(a_lo, a_hi, 50, rng):
        for y in _sample_in(b_lo, b_hi, 5, rng):
            truth = float(x @ y)
            slop = (K + 4) * eps * max(abs(truth), eps)
            assert out_lo <= truth + slop, f"lower violated: {out_lo} > {truth} + {slop}"
            assert truth - slop <= out_hi, f"upper violated: {truth} - {slop} > {out_hi}"


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_assume_product_true_scalar_mul_brackets_truth(dtype, representation):
    """`assume_product=True` enumerates 4 corner products and takes
    min/max. This is exact for **scalar × scalar** with bilinear=mul,
    which is the case the dispatcher actually selects this path for
    (when rhs's data_shape is a scalar fiber: (1, N) or (N, 1)).

    For K-vector dot product with both operands as full intervals, the
    contract is NOT met (there are 2^K independent corner choices, not 4)
    and the output may under-approximate the true range. So we test the
    contract on its actual use case: scalar × scalar."""
    np_dtype = _np_dtype_for(dtype)
    rng = np.random.default_rng(2)
    for _trial in range(8):
        a_lo = float(rng.uniform(-2, 2))
        a_hi = a_lo + float(rng.uniform(0.1, 1.0))
        b_lo = float(rng.uniform(-2, 2))
        b_hi = b_lo + float(rng.uniform(0.1, 1.0))
        a = ia.from_endpoints(_arr(a_lo, dtype), _arr(a_hi, dtype), like=representation)
        b = ia.from_endpoints(_arr(b_lo, dtype), _arr(b_hi, dtype), like=representation)
        r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=True)
        # Reference the actual stored inputs, not pre-conversion Python floats.
        al, au = _exact_interval_endpoints(a)
        bl, bu = _exact_interval_endpoints(b)
        corners = [al * bl, al * bu, au * bl, au * bu]
        truth_lo, truth_hi = min(corners), max(corners)
        assert_close(ia.lower(r), np.asarray(truth_lo, np_dtype), n_ulp=4, dtype=dtype)
        assert_close(ia.upper(r), np.asarray(truth_hi, np_dtype), n_ulp=4, dtype=dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_assume_product_true_tighter_than_false_for_scalar_mul(
    dtype, representation
):
    """For scalar mul where both operands straddle zero, assume_product=True
    is exact while assume_product=False is conservative. So the tight
    result is contained in (and possibly strictly inside) the loose one."""
    np_dtype = _np_dtype_for(dtype)
    a = _iv([-2.0], [3.0], dtype=dtype, representation=representation)  # straddles
    b = _iv([-1.0], [4.0], dtype=dtype, representation=representation)  # straddles
    r_tight = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=True)
    r_loose = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
    eps = np.finfo(np_dtype).eps
    tight_lo = np.asarray(ia.lower(r_tight))
    tight_hi = np.asarray(ia.upper(r_tight))
    loose_lo = np.asarray(ia.lower(r_loose))
    loose_hi = np.asarray(ia.upper(r_loose))
    # tight ⊂ loose: per-element tight.lower >= loose.lower, etc.
    assert np.all(tight_lo >= loose_lo - 4 * eps), f"tight={tight_lo}, loose={loose_lo}"
    assert np.all(tight_hi <= loose_hi + 4 * eps), f"tight={tight_hi}, loose={loose_hi}"


@pytest.mark.parametrize("dtype", _DTYPES)
def test_arbitrary_bilinear_output_width_nonnegative(dtype, representation):
    """For any inputs, r.upper >= r.lower per element. Width invariant
    that any valid interval enclosure must satisfy."""
    np_dtype = _np_dtype_for(dtype)
    rng = np.random.default_rng(5)
    a_lo = rng.normal(size=(4,)).astype(np_dtype)
    a_hi = a_lo + rng.uniform(0, 0.1, (4,)).astype(np_dtype)
    b_lo = rng.normal(size=(4,)).astype(np_dtype)
    b_hi = b_lo + rng.uniform(0, 0.1, (4,)).astype(np_dtype)
    r = ia.arbitrary_bilinear(
        ia.from_endpoints(_arr(a_lo, dtype), _arr(a_hi, dtype), like=representation),
        ia.from_endpoints(_arr(b_lo, dtype), _arr(b_hi, dtype), like=representation),
        lambda x, y: x * y,
        assume_product=False,
    )
    width = np.asarray(ia.upper(r)) - np.asarray(ia.lower(r))
    assert np.all(width >= -np.finfo(np_dtype).tiny), f"negative width: min = {np.min(width)}"


# ════════════════════════════════════════════════════════════════════
#                  HARDENING — Audit gap-fillers
# ════════════════════════════════════════════════════════════════════
# Coverage gaps surfaced by the post-hardening audit. Each test pins a
# previously-untested branch or invariant in `interval_arithmetic.py`.


# ─── ConservativeBilinearWarning emission ────────────────────────────


@pytest.mark.no_required_axes  # warning-emission branch is dtype-agnostic; warning is structural
def test_arbitrary_bilinear_emits_conservative_warning_on_interval_interval(representation):
    """Production lines 280-294: when both operands are intervals AND
    `assume_product=False`, emit `ConservativeBilinearWarning` at trace
    time. Locks in the documented routing-visibility signal."""
    import warnings as _w

    # Reset suppress flag for this test — module-level `_SUPPRESS_...`
    # is captured at import, so we must directly patch the flag if env
    # var disabled it. Use catch_warnings + simplefilter to make sure
    # the warning is recorded even if filters elsewhere suppress it.
    a = _iv([-1.0], [2.0], representation=representation)
    b = _iv([-3.0], [1.0], representation=representation)
    saved = ia._SUPPRESS_CONSERVATIVE_BILINEAR_WARNING
    ia._SUPPRESS_CONSERVATIVE_BILINEAR_WARNING = False
    try:
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always", ia.ConservativeBilinearWarning)
            r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
        # Force trace by accessing result.
        _ = np.asarray(ia.lower(r))
        matched = [w for w in caught if issubclass(w.category, ia.ConservativeBilinearWarning)]
        assert len(matched) >= 1, (
            f"expected ConservativeBilinearWarning, got categories: "
            f"{[w.category.__name__ for w in caught]}"
        )
    finally:
        ia._SUPPRESS_CONSERVATIVE_BILINEAR_WARNING = saved


@pytest.mark.no_required_axes  # silencing-path test, dtype-agnostic
def test_arbitrary_bilinear_suppresses_warning_when_flag_set(representation):
    """Production line 280: `_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING=True`
    short-circuits the warning emission. Locks in the env-var silencing
    contract."""
    import warnings as _w

    a = _iv([-1.0], [2.0], representation=representation)
    b = _iv([-3.0], [1.0], representation=representation)
    saved = ia._SUPPRESS_CONSERVATIVE_BILINEAR_WARNING
    ia._SUPPRESS_CONSERVATIVE_BILINEAR_WARNING = True
    try:
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always", ia.ConservativeBilinearWarning)
            r = ia.arbitrary_bilinear(a, b, lambda x, y: x * y, assume_product=False)
            _ = np.asarray(ia.lower(r))
        matched = [w for w in caught if issubclass(w.category, ia.ConservativeBilinearWarning)]
        assert len(matched) == 0, f"warning was emitted despite suppression flag: {matched}"
    finally:
        ia._SUPPRESS_CONSERVATIVE_BILINEAR_WARNING = saved


# ─── power: exponent=0 branch (case0) ────────────────────────────────


@pytest.mark.no_required_axes  # exponent=0 branch, dtype-agnostic
def test_power_exponent_zero_returns_ones_interval(representation):
    """Production lines 454-455 + 472: `exponent == 0` switches to
    `case0`, returns `[1, 1]` cell-wise regardless of input interval.
    The `jax.lax.switch` index becomes 0 → `ones_like(lower), ones_like(upper)`."""
    a = _iv([-2.0, 0.0, 3.0], [-1.0, 1.0, 5.0], representation=representation)
    r = ia.power(a, jnp.asarray(0, dtype=jnp.int32))
    assert_close(
        np.asarray(ia.lower(r)),
        np.float32([1.0, 1.0, 1.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        np.float32([1.0, 1.0, 1.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # exponent=0 branch on degenerate (zero) interval
def test_power_exponent_zero_on_degenerate_zero_interval(representation):
    """`[0,0]^0 = [1,1]` per the case0 convention (0**0 → 1 in the
    pinned branch, not NaN). This pins the convention against an
    accidental switch to the case_non_zero path."""
    a = _iv([0.0], [0.0], representation=representation)
    r = ia.power(a, jnp.asarray(0, dtype=jnp.int32))
    assert float(np.asarray(ia.lower(r))[0]) == 1.0
    assert float(np.asarray(ia.upper(r))[0]) == 1.0


# ─── zeros: default-dtype branch ─────────────────────────────────────


@pytest.mark.no_required_axes  # default-dtype branch is jax-policy dependent
def test_zeros_no_dtype_uses_jax_default(representation):
    """Production line 360: `dtype=None` branch uses `jnp.zeros(shape)`
    which adopts the jax default float dtype. Lock in (a) Interval is
    returned (b) lower == upper == 0 (c) dtype is one of the float
    family. fp64 may be selected since x64 is enabled in this file."""
    z = ia.zeros((4,), like=representation)
    assert isinstance(z, representation)
    assert ia.lower(z).shape == (4,)
    assert ia.upper(z).shape == (4,)
    assert np.issubdtype(np.asarray(ia.lower(z)).dtype, np.floating)
    assert np.issubdtype(np.asarray(ia.upper(z)).dtype, np.floating)
    assert np.all(np.asarray(ia.lower(z)) == 0.0)
    assert np.all(np.asarray(ia.upper(z)) == 0.0)


# ─── zeros_like: standalone (returns plain array, not Interval) ──────


@pytest.mark.no_required_axes  # standalone zeros_like is dtype-agnostic
def test_zeros_like_returns_bare_array_for_interval_input(representation):
    """Production lines 364-367: `zeros_like` on an Interval returns
    `jnp.zeros_like(a.lower)` — a *plain array*, NOT an Interval.
    Distinct from `zeros_like_interval` (lines 370-372). Locks in the
    return-type contract."""
    a = _iv([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], representation=representation)
    r = ia.zeros_like(a)
    assert not isinstance(r, representation), (
        f"zeros_like must return bare array on Interval input, got {type(r).__name__}"
    )
    assert_close(
        np.asarray(r),
        np.float32([0.0, 0.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # standalone zeros_like on bare array, dtype-agnostic
def test_zeros_like_pass_through_on_array_input(representation):
    """`zeros_like` decorated with `unary_interval_operator(jnp.zeros_like)`
    — for non-Interval input it routes through to `jnp.zeros_like(a)`
    and returns a bare array (production decorator lines 49-52)."""
    a = _arr([1.5, 2.5, 3.5])
    r = ia.zeros_like(a)
    assert not isinstance(r, representation)
    assert_close(
        np.asarray(r),
        np.float32([0.0, 0.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


# ─── at_set / at_add: previously-uncovered branches ──────────────────


@pytest.mark.no_required_axes  # at_set Interval base + Interval value, fp32 fixture
def test_at_set_interval_base_interval_value(representation):
    """Production lines 504-507 (at_set branch 3): Interval base + Interval
    value — replace at index in both lower and upper independently."""
    a = _iv([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], representation=representation)
    new = ia.from_endpoints(_arr(2.0), _arr(3.0), like=representation)
    r = ia.at_set(a, 1, new)
    assert isinstance(r, representation)
    assert_close(
        np.asarray(ia.lower(r)),
        np.float32([0.0, 2.0, 0.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        np.asarray(ia.upper(r)),
        np.float32([1.0, 3.0, 1.0]),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.no_required_axes  # at_add Interval base + scalar value, fp32 fixture
def test_at_add_interval_base_scalar_value(representation):
    """Production lines 538-541 (at_add branch 4): Interval base + scalar
    value — both endpoints get the scalar added at the index."""
    a = _iv([0.0, 1.0, 0.0], [2.0, 3.0, 4.0], representation=representation)
    r = ia.at_add(a, 1, 0.5)
    assert isinstance(r, representation)
    assert_close(np.asarray(ia.lower(r)), np.float32([0.0, 1.5, 0.0]), n_ulp=1)
    assert_close(np.asarray(ia.upper(r)), np.float32([2.0, 3.5, 4.0]), n_ulp=1)


# ─── multiply: bracket-soundness via random sampling (Pattern C) ─────


@pytest.mark.no_required_axes  # validity sampling on multiply, fp32 fixture
def test_multiply_bracket_soundness_random(representation):
    """Pattern C: for random x ∈ a, y ∈ b, x*y must lie in the
    interval `multiply(a, b)`. 256 samples cell-wise, deterministic
    seed."""
    rng = np.random.default_rng(seed=20260513)
    K = 8
    a_lo = rng.uniform(-2.0, 2.0, (K,)).astype(np.float32)
    a_hi = a_lo + rng.uniform(0.1, 1.0, (K,)).astype(np.float32)
    b_lo = rng.uniform(-2.0, 2.0, (K,)).astype(np.float32)
    b_hi = b_lo + rng.uniform(0.1, 1.0, (K,)).astype(np.float32)
    r = ia.multiply(
        ia.from_endpoints(_arr(a_lo), _arr(a_hi), like=representation),
        ia.from_endpoints(_arr(b_lo), _arr(b_hi), like=representation),
    )
    out_lo = np.asarray(ia.lower(r))
    out_hi = np.asarray(ia.upper(r))
    eps32 = np.finfo(np.float32).eps
    for _ in range(256):
        u = rng.uniform(0.0, 1.0, (K,)).astype(np.float32)
        v = rng.uniform(0.0, 1.0, (K,)).astype(np.float32)
        x = a_lo + u * (a_hi - a_lo)
        y = b_lo + v * (b_hi - b_lo)
        truth = x * y
        slop = 4 * eps32 * np.maximum(np.abs(truth), eps32)
        assert np.all(out_lo <= truth + slop), f"lower violated: out_lo={out_lo}, truth={truth}"
        assert np.all(truth <= out_hi + slop), f"upper violated: out_hi={out_hi}, truth={truth}"


# ─── power: bracket-soundness via random sampling (Pattern C) ────────


@pytest.mark.no_required_axes  # validity sampling on power, fp32 fixture
def test_power_bracket_soundness_random_positive_base(representation):
    """Pattern C on `power`: x^n for random x ∈ [a_lo, a_hi] with
    a_lo > 0 must lie in `power([a_lo, a_hi], n)`. Strictly positive
    base → monotone → exact bracket; 256 samples."""
    rng = np.random.default_rng(seed=20260514)
    K = 8
    a_lo = rng.uniform(0.1, 2.0, (K,)).astype(np.float32)
    a_hi = a_lo + rng.uniform(0.1, 0.5, (K,)).astype(np.float32)
    for exp in (1, 2, 3):
        r = ia.power(
            ia.from_endpoints(_arr(a_lo), _arr(a_hi), like=representation),
            jnp.asarray(exp, dtype=jnp.int32),
        )
        out_lo = np.asarray(ia.lower(r))
        out_hi = np.asarray(ia.upper(r))
        eps32 = np.finfo(np.float32).eps
        # Per-element ulp slack scales with exp (chained mults).
        n_ulp = 2 * exp
        for _ in range(256):
            u = rng.uniform(0.0, 1.0, (K,)).astype(np.float32)
            x = a_lo + u * (a_hi - a_lo)
            truth = x**exp
            slop = n_ulp * eps32 * np.maximum(np.abs(truth), eps32)
            assert np.all(out_lo <= truth + slop), (
                f"exp={exp}: lower violated; out_lo={out_lo}, truth={truth}"
            )
            assert np.all(truth <= out_hi + slop), (
                f"exp={exp}: upper violated; out_hi={out_hi}, truth={truth}"
            )


# ─── Inclusion-monotonicity law on add / multiply / negative ─────────


@pytest.mark.no_required_axes  # algebraic-law check on fp32 fixture
def test_add_inclusion_monotonicity(representation):
    """Algebraic law: if `a ⊆ a'` (cell-wise) and `b ⊆ b'`, then
    `add(a, b) ⊆ add(a', b')`. A fundamental IA contract that any sound
    extension must satisfy."""
    rng = np.random.default_rng(seed=20260515)
    K = 6
    # Outer interval
    aprime_lo = rng.uniform(-2.0, 2.0, (K,)).astype(np.float32)
    aprime_hi = aprime_lo + rng.uniform(0.5, 1.5, (K,)).astype(np.float32)
    bprime_lo = rng.uniform(-2.0, 2.0, (K,)).astype(np.float32)
    bprime_hi = bprime_lo + rng.uniform(0.5, 1.5, (K,)).astype(np.float32)
    # Inner: tighten both ends by random amounts within [0, half-width]
    a_lo = aprime_lo + 0.1 * (aprime_hi - aprime_lo)
    a_hi = aprime_hi - 0.1 * (aprime_hi - aprime_lo)
    b_lo = bprime_lo + 0.1 * (bprime_hi - bprime_lo)
    b_hi = bprime_hi - 0.1 * (bprime_hi - bprime_lo)
    inner = ia.add(
        ia.from_endpoints(_arr(a_lo), _arr(a_hi), like=representation),
        ia.from_endpoints(_arr(b_lo), _arr(b_hi), like=representation),
    )
    outer = ia.add(
        ia.from_endpoints(_arr(aprime_lo), _arr(aprime_hi), like=representation),
        ia.from_endpoints(_arr(bprime_lo), _arr(bprime_hi), like=representation),
    )
    eps32 = np.finfo(np.float32).eps
    slop = 4 * eps32 * np.maximum(np.abs(np.asarray(ia.lower(outer))), 1.0)
    assert np.all(np.asarray(ia.lower(outer)) <= np.asarray(ia.lower(inner)) + slop)
    assert np.all(np.asarray(ia.upper(inner)) <= np.asarray(ia.upper(outer)) + slop)


@pytest.mark.no_required_axes  # algebraic-law check on fp32 fixture
def test_multiply_inclusion_monotonicity(representation):
    """If `a ⊆ a'` and `b ⊆ b'`, then `multiply(a, b) ⊆ multiply(a', b')`."""
    rng = np.random.default_rng(seed=20260516)
    K = 6
    aprime_lo = rng.uniform(-2.0, 2.0, (K,)).astype(np.float32)
    aprime_hi = aprime_lo + rng.uniform(0.5, 1.5, (K,)).astype(np.float32)
    bprime_lo = rng.uniform(-2.0, 2.0, (K,)).astype(np.float32)
    bprime_hi = bprime_lo + rng.uniform(0.5, 1.5, (K,)).astype(np.float32)
    a_lo = aprime_lo + 0.1 * (aprime_hi - aprime_lo)
    a_hi = aprime_hi - 0.1 * (aprime_hi - aprime_lo)
    b_lo = bprime_lo + 0.1 * (bprime_hi - bprime_lo)
    b_hi = bprime_hi - 0.1 * (bprime_hi - bprime_lo)
    inner = ia.multiply(
        ia.from_endpoints(_arr(a_lo), _arr(a_hi), like=representation),
        ia.from_endpoints(_arr(b_lo), _arr(b_hi), like=representation),
    )
    outer = ia.multiply(
        ia.from_endpoints(_arr(aprime_lo), _arr(aprime_hi), like=representation),
        ia.from_endpoints(_arr(bprime_lo), _arr(bprime_hi), like=representation),
    )
    eps32 = np.finfo(np.float32).eps
    slop = 8 * eps32 * np.maximum(np.abs(np.asarray(ia.lower(outer))), 1.0)
    assert np.all(np.asarray(ia.lower(outer)) <= np.asarray(ia.lower(inner)) + slop)
    slop = 8 * eps32 * np.maximum(np.abs(np.asarray(ia.upper(outer))), 1.0)
    assert np.all(np.asarray(ia.upper(inner)) <= np.asarray(ia.upper(outer)) + slop)


# ─── negative: involution law ────────────────────────────────────────


@pytest.mark.no_required_axes  # algebraic-law check on fp32 fixture
def test_negative_involution_returns_input_bitwise(representation):
    """`negative(negative(a)) == a` bit-exactly. Two endpoint swaps
    composed are the identity; only the sign-bit toggles cancel."""
    rng = np.random.default_rng(seed=20260517)
    K = 8
    a_lo = rng.uniform(-3.0, 3.0, (K,)).astype(np.float32)
    a_hi = a_lo + rng.uniform(0.1, 1.0, (K,)).astype(np.float32)
    a = ia.from_endpoints(_arr(a_lo), _arr(a_hi), like=representation)
    r = ia.negative(ia.negative(a))
    jax.tree.map(np.testing.assert_array_equal, r, a)


# ─── intersect: idempotence (a ∩ a = a) on random intervals ──────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
def test_intersect_idempotence_random(dtype, compiled, representation):
    """Intersection preserves stored coefficients for equal or nested operands."""
    rng = np.random.default_rng(seed=20260518)
    a_lo = jnp.asarray(rng.uniform(-2.0, 2.0, (10,)), dtype)
    a_hi = a_lo + jnp.asarray(rng.uniform(0.01, 1.0, (10,)), dtype)
    a = ia.from_endpoints(a_lo, a_hi, like=representation)
    equal = jax.tree.map(jnp.copy, a)
    wider = ia.from_endpoints(a_lo - 1, a_hi + 1, like=representation)
    intersect = jax.jit(ia.intersect) if compiled else ia.intersect
    for other in (equal, wider):
        jax.tree.map(np.testing.assert_array_equal, intersect(a, other), a)
        jax.tree.map(np.testing.assert_array_equal, intersect(other, a), a)


# ─── subtract: cross-product Interval × array ─────────────────────────


@pytest.mark.no_required_axes  # fp32 fixture; subtract mixed-input branch
def test_subtract_interval_minus_array(representation):
    """`[a_lo, a_hi] - x = [a_lo - x, a_hi - x]` (array on the rhs is
    not interval — `lower - rhs.upper` collapses to `lower - rhs`,
    same for upper). Mixed-input route through binary_interval_operator's
    to_interval path."""
    a = _iv([0.0, 1.0], [2.0, 3.0], representation=representation)
    b = _arr([0.5, 1.5])
    r = ia.subtract(a, b)
    assert isinstance(r, representation)
    assert_close(np.asarray(ia.lower(r)), np.float32([-0.5, -0.5]), n_ulp=1)
    assert_close(np.asarray(ia.upper(r)), np.float32([1.5, 1.5]), n_ulp=1)


@pytest.mark.no_required_axes  # fp32 fixture; subtract mixed-input branch (swapped)
def test_subtract_array_minus_interval(representation):
    """`x - [b_lo, b_hi] = [x - b_hi, x - b_lo]` — sign flip swaps
    endpoints when lhs is constant."""
    a = _arr([5.0, 10.0])
    b = _iv([1.0, 2.0], [2.0, 4.0], representation=representation)
    r = ia.subtract(a, b)
    assert isinstance(r, representation)
    assert_close(np.asarray(ia.lower(r)), np.float32([3.0, 6.0]), n_ulp=1)
    assert_close(np.asarray(ia.upper(r)), np.float32([4.0, 8.0]), n_ulp=1)


# Exact stored-input regressions for endpoint rounding (no ULP tolerance).


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("operation", ["add", "subtract", "multiply", "sum", "at_add"])
def test_exact_stored_inputs(dtype, compiled, operation, representation):
    dtype = _np_dtype_for(dtype)
    rng = np.random.default_rng(217)
    a, b = np.ldexp(rng.uniform(-1, 1, (2, 128)), rng.integers(-10, 11, (2, 128))).astype(dtype)
    # Product with an inward-rounded upper endpoint, plus exact identities.
    a[:4] = [1 + 2 ** (-13 if dtype == np.float32 else -27), 1, 0, 2]
    b[:4] = [a[0], 0, 1, 3]

    def evaluate(a, b):
        x, y = (
            ia.from_endpoints(a, a, like=representation),
            ia.from_endpoints(b, b, like=representation),
        )
        if operation == "sum":
            values = jnp.stack([a, b])
            return ia.sum(ia.from_endpoints(values, values, like=representation), axis=0)
        if operation == "at_add":
            values = a[None, :]
            return ia.at_add(ia.from_endpoints(values, values, like=representation), 0, y)[0]
        return getattr(ia, operation)(x, y)

    out = (jax.jit(evaluate) if compiled else evaluate)(jnp.asarray(a), jnp.asarray(b))
    for x, y, lo, hi in zip(
        a, b, np.asarray(ia.lower(out)), np.asarray(ia.upper(out)), strict=True
    ):
        x, y = F(float(x)), F(float(y))
        truth = x * y if operation == "multiply" else x - y if operation == "subtract" else x + y
        assert F(float(lo)) <= truth <= F(float(hi))
        if operation == "multiply":
            # The budgeted product path uses at most one step from RN, not a
            # software product residual. Addition still has minimal endpoints.
            rounded = dtype(float(truth))
            assert lo >= np.nextafter(rounded, dtype(-np.inf))
            assert hi <= np.nextafter(rounded, dtype(np.inf))
        elif representation is Interval:
            # Minimal directed endpoints are an endpoint-storage guarantee,
            # not the common contract for a symmetric stored interval.
            assert F(float(np.nextafter(lo, dtype(np.inf)))) > truth
            assert F(float(np.nextafter(hi, dtype(-np.inf)))) < truth


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("operation", ["add", "multiply"])
@pytest.mark.parametrize("compiled", [False, True])
def test_endpoint_finite_input_overflow(dtype, operation, compiled):
    """Endpoint recovery only; native midpoint/radius arithmetic excludes overflow."""
    dtype = _np_dtype_for(dtype)
    limit = np.finfo(dtype).max
    a = jnp.asarray([limit, -limit], dtype)
    b = a if operation == "add" else jnp.full_like(a, 2)
    evaluate = getattr(ia, operation)
    out = (jax.jit(evaluate) if compiled else evaluate)(
        ia.from_endpoints(a, a, like=Interval), ia.from_endpoints(b, b, like=Interval)
    )
    assert np.all(np.asarray(ia.lower(out)) <= [limit, -np.inf])
    assert np.all(np.asarray(ia.upper(out)) >= [np.inf, -limit])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_duplicate_index_accumulation(dtype, representation):
    dtype = _np_dtype_for(dtype)
    a = jnp.ones((1,), dtype)
    small = dtype(2 ** (-25 if dtype == np.float32 else -54))
    values = jnp.full((2,), small, dtype)
    out = jax.jit(ia.at_add)(
        ia.from_endpoints(a, a, like=representation), jnp.asarray([0, 0]), values
    )
    truth = F(1) + 2 * F(float(small))
    assert F(float(ia.lower(out)[0])) <= truth <= F(float(ia.upper(out)[0]))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("exponent", [0, 1, 2, 3, 4, 7, 8, 16])
def test_static_integer_power_exact_range(dtype, compiled, exponent, representation):
    dtype = _np_dtype_for(dtype)
    s = dtype(1 + 2 ** (-13 if dtype == np.float32 else -27))
    rng = np.random.default_rng(941)
    endpoints = np.sort(rng.uniform(-2, 2, (2, 32)).astype(dtype), axis=0)
    lo = np.concatenate([np.array([-s, -s, 0, s, -1, 0, 1], dtype), endpoints[0]])
    hi = np.concatenate([np.array([-s, s, s, s, 1, 0, 1], dtype), endpoints[1]])
    evaluate = jax.vmap(
        lambda l, u: ia.power(ia.from_endpoints(l, u, like=representation), exponent)
    )
    out = (jax.jit(evaluate) if compiled else evaluate)(jnp.asarray(lo), jnp.asarray(hi))
    for l, u, lower, upper in zip(lo, hi, ia.lower(out), ia.upper(out), strict=True):
        ends = [F(float(l)) ** exponent, F(float(u)) ** exponent]
        if exponent > 0 and exponent % 2 == 0 and l <= 0 <= u:
            ends.append(F(0))
            assert float(lower) == 0
        assert F(float(lower)) <= min(ends) <= max(ends) <= F(float(upper))
    if exponent < 2:
        expected = (
            ia.from_point(jnp.ones_like(lo), like=representation)
            if exponent == 0
            else ia.from_endpoints(jnp.asarray(lo), jnp.asarray(hi), like=representation)
        )
        jax.tree.map(np.testing.assert_array_equal, out, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("exponent", [0, 1, 2, 3, 4])
def test_static_integer_power_derivative(dtype, exponent, representation):
    dtype = _np_dtype_for(dtype)
    xs = jnp.asarray([-2, 0, 2], dtype)

    def upper(x):
        return ia.upper(ia.power(ia.from_endpoints(x, x, like=representation), exponent))

    derivative = jax.jit(jax.vmap(jax.grad(upper)))(xs)
    expected = jnp.zeros_like(xs) if exponent == 0 else exponent * xs ** (exponent - 1)
    assert_close(derivative, expected, n_ulp=8)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", _DTYPES)
def test_warp_corrected_endpoints_exact_reference(dtype):
    """Stored-input arithmetic, including cancellation and overflow endpoints."""
    import warp as wp

    from jnp_bounds.warp_kernels.common.interval_arithmetic import corrected_interval_arithmetic

    wd = wp.float32 if dtype == jnp.float32 else wp.float64
    vec = wp.vec2f if dtype == jnp.float32 else wp.vec2d
    add, points, point, mul, square, mul_nonneg, nonneg_mul, point_nonneg = (
        corrected_interval_arithmetic(wd)
    )
    arr = wp.array(dtype=wd)
    out_arr = wp.array2d(dtype=wd)

    @wp.kernel(enable_backward=False, module="unique")
    def evaluate(a: arr, b: arr, out: out_arr):
        i = wp.tid()
        summed = add(vec(a[i], a[i]), vec(b[i], b[i]))
        multiplied = points(a[i], b[i])
        region = vec(wp.min(a[i], b[i]), wp.max(a[i], b[i]))
        scaled = point(region, b[i])
        squared = square(region)
        product = mul(region, vec(wp.min(wd(-1), b[i]), wp.max(wd(-1), b[i])))
        nonneg = vec(wp.abs(b[i]) * wd(0.5), wp.abs(b[i]))
        right = mul_nonneg(region, nonneg)
        left = nonneg_mul(nonneg, region)
        by_abs = point_nonneg(region, wp.abs(b[i]))
        out[i, 0] = summed[0]
        out[i, 1] = summed[1]
        out[i, 2] = multiplied[0]
        out[i, 3] = multiplied[1]
        out[i, 4] = scaled[0]
        out[i, 5] = scaled[1]
        out[i, 6] = squared[0]
        out[i, 7] = squared[1]
        out[i, 8] = product[0]
        out[i, 9] = product[1]
        out[i, 10] = right[0]
        out[i, 11] = right[1]
        out[i, 12] = left[0]
        out[i, 13] = left[1]
        out[i, 14] = by_abs[0]
        out[i, 15] = by_abs[1]

    dt = np.dtype(dtype)
    info = np.finfo(dt)
    rng = np.random.default_rng(119)
    a = np.r_[rng.uniform(-10, 10, 256), 0, 1, -1, info.max, -info.max, 1, -1].astype(dt)
    b = np.r_[rng.uniform(-10, 10, 256), 3, -7, 11, 2, 2, info.eps / 4, -info.eps / 4].astype(dt)
    # Include gradual underflow and the half-minimum-subnormal tie, not just
    # normal products. The CPU fallback and CUDA directed operations must both
    # enclose the exact real result of the stored inputs.
    sub = info.smallest_subnormal
    a = np.r_[a, info.tiny, -info.tiny, sub, -sub, 1.5].astype(dt)
    b = np.r_[b, 0.5, 0.5, 0.5, 0.5, 2].astype(dt)
    # Deterministic signs, zero crossings, signed zeros and degenerate intervals.
    a = np.r_[a, -3, -3, 1, 1, -1, -1, -0.0, 0.0, 2].astype(dt)
    b = np.r_[b, -2, 2, 2, -2, -0.0, 0.0, 0.0, -0.0, 2].astype(dt)
    for device in wp.get_devices():
        out = wp.empty((len(a), 16), dtype=wd, device=device)
        wp.launch(
            evaluate,
            dim=len(a),
            inputs=[wp.array(a, device=device), wp.array(b, device=device), out],
            device=device,
        )
        result = out.numpy()
        for av, bv, row in zip(a, b, result):
            fa, fb = F(float(av)), F(float(bv))
            lo, hi = min(fa, fb), max(fa, fb)
            scaled = (lo * fb, hi * fb)
            squared = (lo * lo, hi * hi)
            product = (-lo, lo * fb, -hi, hi * fb)
            # abs(b)*0.5 is exact except below the smallest subnormal.
            m = (F(float(abs(bv) * dt.type(0.5))), abs(fb))
            nonneg = tuple(x * y for x in (lo, hi) for y in m)
            by_abs = (lo * abs(fb), hi * abs(fb))
            exact_bounds = (
                (fa + fb, fa + fb),
                (fa * fb, fa * fb),
                (min(scaled), max(scaled)),
                (0 if lo <= 0 <= hi else min(squared), max(squared)),
                (min(product), max(product)),
                (min(nonneg), max(nonneg)),
                (min(nonneg), max(nonneg)),
                (min(by_abs), max(by_abs)),
            )
            for k, (lower, upper) in enumerate(exact_bounds):
                context = (device, dt, av, bv, k)
                assert row[2 * k] == -np.inf or F(float(row[2 * k])) <= lower, context
                assert row[2 * k + 1] == np.inf or upper <= F(float(row[2 * k + 1])), context


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("case", ["half_subnormal", "subnormal_product", "subnormal_radius"])
def test_product_gradual_underflow(dtype, compiled, case, representation):
    """Expose FTZ failures; a half-subnormal error bound must not round to zero."""
    from mpmath import mp

    from tests._containment import ContainmentCheck

    dt = np.dtype(dtype).type
    info = np.finfo(dt)
    if case == "subnormal_radius":
        # Dropping a subnormal radius can matter at normal output magnitudes.
        m = np.ldexp(dt(1), info.minexp + 4)
        n = -np.ldexp(dt(1), -info.minexp - 4)
        a = ia.convert(
            MidpointRadius(jnp.asarray([m]), jnp.asarray([m * info.eps])), representation
        )
        b = ia.convert(
            MidpointRadius(jnp.asarray([n]), jnp.asarray([-n * info.eps])), representation
        )
    else:
        value = (
            info.smallest_subnormal
            if case == "half_subnormal"
            else np.nextafter(dt(info.tiny), dt(np.inf))
        )
        values = jnp.asarray([value, -value], dtype)
        a = ia.from_point(values, like=representation)
        b = ia.from_point(jnp.full_like(values, 0.5), like=representation)
    out = (jax.jit(ia.multiply) if compiled else ia.multiply)(a, b)
    lo, hi = _exact_interval_endpoints(out)
    al, au = _exact_interval_endpoints(a)
    bl, bu = _exact_interval_endpoints(b)
    corners = np.stack([al * bl, al * bu, au * bl, au * bu])
    with mp.workprec(200):
        convert = np.vectorize(lambda x: mp.mpf(x.numerator) / x.denominator, otypes=[object])
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        for truth in (corners.min(axis=0), corners.max(axis=0)):
            check.observe(convert(lo), convert(hi), convert(truth), msg=case)
        check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("operation", ["add", "multiply", "sum"])
def test_native_arithmetic_exact_stored_reference(dtype, compiled, operation, representation):
    """Check exact represented sets; outward endpoint extraction must not hide misses."""
    from fractions import Fraction

    def make(midpoint, radius):
        return ia.convert(MidpointRadius(midpoint, radius), representation)

    rng = np.random.default_rng(417)
    a = make(
        jnp.asarray(rng.normal(size=(4, 8)), dtype), jnp.asarray(rng.uniform(0, 0.2, (4, 8)), dtype)
    )
    b = make(
        jnp.asarray(rng.normal(size=(4, 8)), dtype), jnp.asarray(rng.uniform(0, 0.2, (4, 8)), dtype)
    )
    if operation == "multiply":
        from itertools import product

        # All signs, zero-crossings, points, ties, and each possible minimum k.
        grid = np.asarray(list(product([-2, -1, 0, 1, 2], [0, 0.5, 1, 2], repeat=2)))
        random = np.ldexp(rng.uniform(0.5, 2, (256, 4)), rng.integers(-30, 31, (256, 4)))
        random[:, (0, 2)] *= rng.choice([-1, 1], (256, 2))
        # Binade neighbors with reciprocal exponent scales stress recentering
        # and cancellation without relying on underflow behavior.
        dt = np.dtype(dtype).type
        edges = np.array([np.nextafter(dt(1), dt(0)), 1, np.nextafter(dt(1), dt(2))], dt)
        extent = 30 if dtype == jnp.float32 else 400
        boundary = np.asarray(
            [
                [
                    np.ldexp(x, e),
                    np.ldexp(dt(0.25), e),
                    np.ldexp(sign * y, -e),
                    np.ldexp(dt(0.25), -e),
                ]
                for e in (-extent, 0, extent)
                for x in edges
                for y in edges
                for sign in (-1, 1)
            ]
        )
        data = jnp.asarray(np.concatenate((grid, random, boundary)), dtype)
        a, b = make(data[:, 0], data[:, 1]), make(data[:, 2], data[:, 3])
    al, au = _exact_interval_endpoints(a)
    bl, bu = _exact_interval_endpoints(b)
    if operation == "sum":
        fn = lambda x, y: ia.sum(x, axis=0)
        lower, upper = al.sum(axis=0), au.sum(axis=0)
    elif operation == "add":
        fn = ia.add
        lower, upper = al + bl, au + bu
    else:
        fn = ia.multiply
        corners = np.stack((al * bl, al * bu, au * bl, au * bu))
        lower, upper = corners.min(axis=0), corners.max(axis=0)
    out = (jax.jit(fn) if compiled else fn)(a, b)
    assert isinstance(out, representation)
    assert out.shape == lower.shape and out.dtype == dtype
    ol, ou = _exact_interval_endpoints(out)
    assert np.all(ol <= lower)
    assert np.all(ou >= upper)
    if operation == "multiply":
        # Width excess must be rounding-scale, not the old extra 2*min(p,q,t).
        # Containment above remains strict exact-rational comparison.
        scale = np.maximum(np.abs(lower), np.abs(upper))
        excess = (ou - ol) - (upper - lower)
        assert np.all(excess <= 32 * Fraction(float(np.finfo(dtype).eps)) * scale)
        shifted = (al == 1) & (au == 3) & (bl == 1) & (bu == 3)
        np.testing.assert_allclose(
            np.asarray(ol[shifted], float), 1, atol=16 * np.finfo(dtype).eps, rtol=0
        )
        np.testing.assert_allclose(
            np.asarray(ou[shifted], float), 9, atol=16 * np.finfo(dtype).eps, rtol=0
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_midpoint_radius_conversion(dtype):
    from fractions import Fraction

    from jnp_bounds.types import MidpointRadius

    lo = jnp.asarray([-1.0, 0.1, 1e-20, 0.0, -jnp.inf, 2.0, jnp.inf], dtype)
    hi = jnp.asarray([2.0, 0.1001, 1e-20, 0.0, 3.0, jnp.inf, jnp.inf], dtype)
    value = jax.jit(lambda l, h: ia.from_endpoints(l, h, like=MidpointRadius))(lo, hi)
    for i in range(4):
        m, r, l, h = (
            Fraction(float(x)) for x in (value.midpoint[i], value.radius[i], lo[i], hi[i])
        )
        assert m - r <= l <= h <= m + r
    assert value.radius[2] == value.radius[3] == value.radius[6] == 0
    assert value.midpoint[6] == jnp.inf
    assert np.all(np.isinf(np.asarray(value.radius)[4:6]))
    lower, upper = ia.endpoints(value)
    assert np.all(np.asarray(lower) <= np.asarray(lo))
    assert np.all(np.asarray(upper) >= np.asarray(hi))
    assert ia.convert(value, MidpointRadius) is value
    invalid = ia.from_endpoints(
        jnp.asarray([1.0], dtype), jnp.asarray([-1.0], dtype), like=MidpointRadius
    )
    assert np.isnan(invalid.midpoint[0]) and np.isnan(invalid.radius[0])


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
def test_scalar_radius_native_box_containment(dtype, compiled):
    """Exact stored-parameter boxes, independently for each query vector."""
    from jnp_bounds.types import ScalarRadius

    m = jnp.asarray([[0.1, -3.0, 2.0], [17.0, -0.25, 9.0]], dtype)
    r = jnp.asarray([[0.2], [0.75]], dtype)
    a = ScalarRadius(m, r)
    b = ScalarRadius(-m * 0.5, r * 0.25)
    rational = np.vectorize(lambda x: F(float(x)), otypes=[object])
    am, ar, bm, br = (rational(np.asarray(x)) for x in (m, r, b.midpoint, b.radius))
    for operation, reference in (
        (ia.add, (am + bm - ar - br, am + bm + ar + br)),
        (ia.multiply, None),
    ):
        result = (jax.jit(operation) if compiled else operation)(a, b)
        ia.validate(result)
        assert result.radius.shape == (2, 1)
        lo = rational(np.asarray(result.midpoint)) - rational(np.asarray(result.radius))
        hi = rational(np.asarray(result.midpoint)) + rational(np.asarray(result.radius))
        if reference is None:
            corners = [(am + sa * ar) * (bm + sb * br) for sa in (-1, 1) for sb in (-1, 1)]
            reference = (np.minimum.reduce(corners), np.maximum.reduce(corners))
        assert np.all(lo <= reference[0])
        assert np.all(hi >= reference[1])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_scalar_radius_structure_and_scalar_queries(dtype):
    from jnp_bounds.types import ScalarRadius

    a = ScalarRadius(
        jnp.arange(24, dtype=dtype).reshape(2, 3, 4),
        jnp.asarray([[[0.1], [0.2], [0.3]], [[1.0], [2.0], [3.0]]], dtype),
    )
    ia.validate(a)
    assert a.radius.size == 6
    selected = a[:, :, 0]
    assert selected.vector_axis is None
    assert selected.radius.shape == (2, 3)
    np.testing.assert_array_equal(selected.radius, a.radius[..., 0])
    result = jax.jit(jax.vmap(lambda x: ia.add(x, 1), in_axes=1, out_axes=1))(a)
    ia.validate(result)
    assert result.radius.shape == a.radius.shape
    scalar_result = jax.jit(ia.multiply)(selected, 2)
    assert scalar_result.vector_axis is None
    assert scalar_result.radius.shape == (2, 3)
    promoted = ia.multiply(
        ScalarRadius(jnp.asarray(2, dtype), 0.25), jnp.asarray([1, -3, 5], dtype)
    )
    assert promoted.radius.shape == (1,)
    assert promoted.vector_axis == -1
    dynamic = jax.jit(lambda x, i: x[i])(a, jnp.asarray(1))
    assert dynamic.radius.shape == (3, 1)
    assert dynamic.vector_axis == -1
    summed = jax.jit(lambda x: ia.sum(x, axis=-1))(a)
    assert summed.vector_axis is None
    assert summed.radius.shape == (2, 3)
    np.testing.assert_array_less(np.asarray(a.radius[..., 0]) * 3.9, np.asarray(summed.radius))
    coefficients = MixedIntervalPolynomial(
        jnp.empty((0,), dtype), ScalarRadius(jnp.ones((3,), dtype), jnp.ones((1,), dtype))
    )
    assert coefficients.interval_coeffs.vector_axis is None
    assert coefficients.interval_coeffs.radius.shape == (3,)
    template = ScalarRadius(jnp.asarray(0, dtype), jnp.asarray(0, dtype))
    scalar_box = ia.from_endpoints(
        jnp.zeros((3,), dtype), jnp.asarray([1, 2, 4], dtype), like=template
    )
    assert scalar_box.vector_axis is None
    np.testing.assert_array_equal(scalar_box.radius, jnp.asarray([0.5, 1, 2], dtype))
    reshaped = ia.map_structure(lambda x: jnp.swapaxes(x, 1, 2), a)
    assert reshaped.vector_axis is None
    np.testing.assert_array_equal(
        reshaped.radius, jnp.swapaxes(jnp.broadcast_to(a.radius, a.shape), 1, 2)
    )
    joined = ia.concatenate((a, a), axis=-1)
    assert joined.radius.shape == (2, 3, 1)
    stacked = ia.stack((a, a), axis=-1)
    assert stacked.vector_axis == -2
    assert stacked.radius.shape == (2, 3, 1, 2)
    square = ScalarRadius(jnp.zeros((2, 3, 3), dtype), jnp.arange(6, dtype=dtype).reshape(2, 3, 1))
    permuted = ia.map_structure(lambda x: jnp.swapaxes(x, 1, 2), square)
    assert permuted.vector_axis is None
    np.testing.assert_array_equal(
        permuted.radius, jnp.swapaxes(jnp.broadcast_to(square.radius, square.shape), 1, 2)
    )
    dot = ia.matrix_multiplication(
        a, jnp.ones((4,), dtype), dimension_numbers=(((2,), (0,)), ((), ()))
    )
    assert dot.vector_axis is None
    assert dot.radius.shape == (2, 3)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_scalar_radius_endpoint_conversion_and_affine(dtype):
    from jnp_bounds.types import ScalarRadius

    lo = jnp.asarray([[0.1, -3, 2], [5, -7, 1]], dtype)
    hi = lo + jnp.asarray([[0.2, 2, 1], [0.5, 0.25, 3]], dtype)
    a = ia.from_endpoints(lo, hi, like=ScalarRadius)
    assert a.radius.shape == (2, 1)
    assert np.all(np.asarray(ia.lower(a)) <= np.asarray(lo))
    assert np.all(np.asarray(ia.upper(a)) >= np.asarray(hi))
    weights = jnp.asarray([[1, -2], [-3, 0.25], [2, 5]], dtype)
    params = {"dimension_numbers": (((1,), (0,)), ((), ())), "precision": jax.lax.Precision.HIGHEST}
    result = jax.jit(lambda x: ia.matrix_multiplication(x, weights, **params))(a)
    assert result.radius.shape == (2, 1)
    expanded = ia.scalar_radius_expand(a)
    aligned = ia.matrix_multiplication(expanded, weights, **params)
    np.testing.assert_array_equal(result.midpoint, aligned.midpoint)
    # The compact contraction skips the radius GEMM: exact in the radius term,
    # it bounds only the eps-sized midpoint rounding term by max abs(midpoint).
    np.testing.assert_allclose(
        result.radius,
        jnp.max(aligned.radius, axis=-1, keepdims=True),
        rtol=32 * float(jnp.finfo(dtype).eps),
    )
    rational = np.vectorize(lambda x: F(float(x)), otypes=[object])
    m, radius, w = (rational(np.asarray(x)) for x in (a.midpoint, a.radius, weights))
    expected_lo = m @ w - radius * np.sum(np.abs(w), axis=0)
    expected_hi = m @ w + radius * np.sum(np.abs(w), axis=0)
    actual_lo = rational(np.asarray(result.midpoint)) - rational(np.asarray(result.radius))
    actual_hi = rational(np.asarray(result.midpoint)) + rational(np.asarray(result.radius))
    assert np.all(actual_lo <= expected_lo)
    assert np.all(actual_hi >= expected_hi)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_scalar_radius_reductions_empty_and_invalid_storage(dtype):
    from jnp_bounds.types import ScalarRadius

    midpoint = jnp.asarray([[0.5, -2, 4], [7, 1, -3]], dtype)
    a = ScalarRadius(midpoint, 0.25)
    constructed = jax.jit(jax.vmap(lambda m: ScalarRadius(m, 0.25)))(midpoint)
    ia.validate(constructed)
    np.testing.assert_array_equal(constructed.radius, a.radius)
    scalar_radius = jnp.asarray(0.1, jnp.float64)
    from_array = jax.jit(lambda m, r: ScalarRadius(m, r))(midpoint, scalar_radius)
    ia.validate(from_array)
    assert np.all(np.asarray(from_array.radius, np.float64) >= float(scalar_radius))
    rational = np.vectorize(lambda x: F(float(x)), otypes=[object])
    lo, hi = rational(np.asarray(a.midpoint)) - F(1, 4), rational(np.asarray(a.midpoint)) + F(1, 4)
    for operation in (ia.sum, ia.prod):
        result = jax.jit(lambda x: operation(x, axis=-1))(a)
        actual_lo = rational(np.asarray(result.midpoint)) - rational(np.asarray(result.radius))
        actual_hi = rational(np.asarray(result.midpoint)) + rational(np.asarray(result.radius))
        if operation is ia.sum:
            expected_lo, expected_hi = np.sum(lo, axis=-1), np.sum(hi, axis=-1)
        else:
            corners = [
                np.prod(
                    np.stack(
                        [hi[:, i] if bits & (1 << i) else lo[:, i] for i in range(3)], axis=-1
                    ),
                    axis=-1,
                )
                for bits in range(8)
            ]
            expected_lo, expected_hi = np.minimum.reduce(corners), np.maximum.reduce(corners)
        assert result.vector_axis is None
        assert np.all(actual_lo <= expected_lo)
        assert np.all(actual_hi >= expected_hi)
    for shape in ((2, 0), (0, 3), (0, 2, 3)):
        empty = ScalarRadius(jnp.empty(shape, dtype), 0.25)
        ia.validate(empty)
        result = jax.jit(ia.add)(empty, empty)
        ia.validate(result)
        assert result.radius.shape == (*shape[:-1], 1)
    with pytest.raises(ValueError, match="radius shape"):
        ia.validate(ScalarRadius(midpoint, jnp.ones_like(midpoint)))
    with pytest.raises(ValueError, match="vector_axis"):
        ia.validate(ScalarRadius(midpoint, jnp.ones((2, 1), dtype), vector_axis=-3))
    other_dtype = jnp.float64 if dtype == jnp.float32 else jnp.float32
    with pytest.raises(ValueError, match="dtype"):
        ia.validate(ScalarRadius(midpoint, jnp.ones((2, 1), other_dtype)))
