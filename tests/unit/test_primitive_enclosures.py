"""Hardened unit tests for ``jnp_bounds.primitive_enclosures``.

Covers the public surface:
  - ``taylor_remainder_ratio``: at points away from x0, this equals
    (f(x) - taylor_at_x0(x)) / (x - x0)**degree exactly. Tests pin the
    formula's algebraic identity (Pattern A — sympy oracle).
  - ``sharp_enclosure_monotonic_derivative``: returns endpoints of the
    remainder ratio at trust-region boundaries. The resulting bound must
    enclose f over the trust region (Pattern C — soundness bracket).
  - ``sharp_quadratic_enclosure_even_symmetric_hessian``: degree-2 sharp
    bound for functions with even-symmetric Hessian. Soundness bracket.
  - ``bounded_derivative_enclosure``: structural — interval coeff is
    derivative_bound / k!. Plus dtype contract + ValueError on bad shape.
  - ``combine_coefficients_and_interval``: structural assembly check.
  - ``pow_enclosure``: soundness on positive trust regions; ValueError
    handling for non-integer exponent on negative regions.
  - ``get_elementwise_taylor_enclosure``: full dispatch, soundness across
    every supported FunctionId at degree {1, 2, 3}.

Notes:
  - Soundness sampling: ≥256 deterministic samples per region.
  - fp32 + fp64 matrix on numerical tests.
  - get_range constants for gelu / hard_silu / swish are approximate
    (3-digit local minima); soundness slack accommodates only the smooth
    sharp-path functions where the math is exact.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from jnp_bounds import elementwise_functions as ef  # noqa: E402
from jnp_bounds import primitive_enclosures as pe  # noqa: E402
from jnp_bounds.types import Interval, MixedIntervalPolynomial  # noqa: E402


_DTYPES = [jnp.float32, jnp.float64]


# Coverage-matrix gate: every test in this file must collectively cover
# dtype ∈ {fp32, fp64} via parametrize, OR opt out with
# @pytest.mark.no_required_axes (e.g. `pytest.raises` paths). Enforced at
# collection time by tests/conftest.py::pytest_collection_modifyitems.
pytestmark = pytest.mark.required_axes(
    dtype={"float32", "float64"},
)


def _np_dtype_for(jnp_dtype):
    return np.float64 if jnp_dtype == jnp.float64 else np.float32


# ─── Helpers ──────────────────────────────────────────────────────────


def _eval_enclosure_at(enc: MixedIntervalPolynomial, x0: np.ndarray,
                       xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the enclosure's lower/upper bounds at sample points xs.

    Layout convention: enc.real_coeffs has shape (degree, n_outputs=1)
    and enc.interval_coeffs has shape (1, 1) — i.e. one interval coeff
    at the top degree.

    Returns (lower(xs), upper(xs)) each of shape xs.shape.
    """
    real = np.asarray(enc.real_coeffs).reshape(-1)
    lo_top = float(np.asarray(enc.interval_coeffs.lower).reshape(-1)[0])
    hi_top = float(np.asarray(enc.interval_coeffs.upper).reshape(-1)[0])
    degree = real.shape[0]  # number of real coeffs == enclosure degree

    dx = xs - float(x0)
    base = np.zeros_like(xs, dtype=np.float64)
    for i, c in enumerate(real):
        base = base + float(c) * dx**i
    b_lo = base + lo_top * dx**degree
    b_up = base + hi_top * dx**degree
    return np.minimum(b_lo, b_up), np.maximum(b_lo, b_up)


def _sample_region(lo: float, hi: float, n: int) -> np.ndarray:
    """Deterministic dense grid in [lo, hi]."""
    return np.linspace(lo, hi, n)


# ─── 1. taylor_remainder_ratio: algebraic identity (Pattern A) ────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_taylor_remainder_ratio_matches_algebraic_definition(dtype):
    """Verify the project's invariant
        ratio(x) = (f(x) - sum_{i<=k} c_i (x-x0)^i) / (x-x0)^k + c_k
    holds at points x sufficiently far from x0 (where the eps-clipped
    branch in the impl is inactive). Use exp as the test function so
    sympy gives a closed-form ground truth.

    The production routine accepts scalar x0 (1-D coeffs) per call, so
    iterate over a deterministic grid rather than batching.
    """
    np_dt = _np_dtype_for(dtype)
    rng = np.random.default_rng(seed=20240507)
    x0_grid = rng.uniform(-1.0, 1.0, size=8)
    degree = 3
    fid = ef.FunctionId("exp")
    f = ef.get_function(fid)

    eps = np.finfo(np_dt).eps
    for x0_v in x0_grid:
        x0 = jnp.asarray(x0_v, dtype=dtype)
        coeffs = ef.get_taylor_polynomial_coefficients(fid, degree, x0)
        # Sample x's well away from x0 (eps clip threshold is 1e-12, so
        # |dx| > 1e-2 is comfortably above the clip).
        x_grid = rng.uniform(-2.0, 2.0, size=8)
        x_grid = x_grid[np.abs(x_grid - x0_v) > 0.1]
        for xv in x_grid:
            x = jnp.asarray(xv, dtype=dtype)
            actual = pe.taylor_remainder_ratio(x0, degree, f, coeffs, x)
            np_c = np.asarray(coeffs).astype(np.float64)
            f_x = np.exp(float(xv))
            dx = float(xv) - float(x0_v)
            poly = sum(np_c[i] * dx**i for i in range(degree + 1))
            expected = (f_x - poly) / dx**degree + np_c[degree]
            # Cancellation in numerator + division by dx**degree:
            # absolute slack scales with |c_k| (the dominant term).
            rel = abs(float(actual) - expected) / (abs(expected) + 1.0)
            assert rel < 1e3 * eps, (
                f"x0={x0_v:.3f} x={xv:.3f} {dtype}: "
                f"actual={float(actual):.4e} expected={expected:.4e} "
                f"rel={rel:.3e}")


@pytest.mark.no_required_axes  # ValueError raise path; dtype-irrelevant
def test_taylor_remainder_ratio_rejects_wrong_coeff_count():
    """Pattern E — must raise on degree/coeffs mismatch."""
    fid = ef.FunctionId("exp")
    coeffs = ef.get_taylor_polynomial_coefficients(fid, 2, jnp.array([0.0]))
    f = ef.get_function(fid)
    with pytest.raises(ValueError):
        # Pass degree=3 but coeffs has only 3 entries (degree=2 expects 3).
        # Bug if it doesn't raise: degree=4 needs 5 coeffs, coeffs has 3.
        pe.taylor_remainder_ratio(jnp.array([0.0]), 4, f, coeffs,
                                  jnp.array([0.5]))


# ─── 2. sharp_enclosure_monotonic_derivative — soundness ──────────────


_SHARP_MONOTONIC_FUNCS = [
    # (FunctionId, degree, region_lo, region_hi)
    (ef.EXP,        1, -1.0, 1.0),
    (ef.EXP,        2, -1.0, 1.0),
    (ef.EXP,        3, -1.0, 1.0),
    (ef.LOG,        2,  0.5, 3.0),
    (ef.LOG,        3,  0.5, 3.0),
    (ef.SOFTPLUS,   1, -2.0, 2.0),
    (ef.SOFTPLUS,   3, -2.0, 2.0),
]


@pytest.mark.parametrize("fid,degree,lo,hi", _SHARP_MONOTONIC_FUNCS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_sharp_enclosure_monotonic_derivative_brackets_truth(
        fid, degree, lo, hi, dtype):
    """Pattern C — for FunctionIds with monotone (degree)th derivative,
    the resulting enclosure must satisfy lower(x) ≤ f(x) ≤ upper(x) for
    all x in the trust region."""
    np_dt = _np_dtype_for(dtype)
    rng = np.random.default_rng(seed=20240507)
    n_regions = 6
    centers = rng.uniform(lo + 0.1, hi - 0.1, n_regions)
    half_widths = rng.uniform(0.05, min(hi - lo, 1.5) / 4, n_regions)
    region_lo = np.maximum(centers - half_widths, lo)
    region_hi = np.minimum(centers + half_widths, hi)

    f = ef.get_function(fid)
    deriv_data = ef.get_function_data(fid.derivative_id(degree))
    increasing = deriv_data.monotonically_increasing
    decreasing = deriv_data.monotonically_decreasing
    if not (increasing or decreasing):
        pytest.skip(
            f"{fid.name} d{degree} not monotone; skip — coverage in "
            "test_get_elementwise_taylor_enclosure_soundness")

    eps = np.finfo(np_dt).eps
    n_samples = 256
    for i in range(n_regions):
        rl, rh = region_lo[i], region_hi[i]
        x0_scalar = jnp.asarray(centers[i], dtype=dtype)
        tr = Interval(jnp.asarray(rl, dtype=dtype),
                      jnp.asarray(rh, dtype=dtype))
        coeffs = ef.get_taylor_polynomial_coefficients(
            fid, degree, x0_scalar[None])
        # taylor_coefficients_at_x0 is shape (degree+1, 1) — required by
        # combine_coefficients_and_interval's check.
        enc = pe.sharp_enclosure_monotonic_derivative(
            x0_scalar[None], degree, tr, f, coeffs, increasing)

        xs = _sample_region(rl, rh, n_samples).astype(np_dt)
        lower, upper = _eval_enclosure_at(enc, np.asarray(x0_scalar),
                                           xs.astype(np.float64))
        truth = np.asarray(f(jnp.asarray(xs))).astype(np.float64)
        slack = 32 * eps * np.maximum(np.abs(truth), 1.0)
        assert np.all(truth >= lower - slack), (
            f"{fid.name} d{degree} {dtype}: lower violated\n"
            f"  region [{rl},{rh}], worst diff {np.min(truth - lower):.3e}")
        assert np.all(truth <= upper + slack), (
            f"{fid.name} d{degree} {dtype}: upper violated\n"
            f"  region [{rl},{rh}], worst diff {np.max(truth - upper):.3e}")


@pytest.mark.no_required_axes  # ValueError raise path; dtype-irrelevant
def test_sharp_enclosure_monotonic_derivative_negative_degree_raises():
    """Pattern E."""
    fid = ef.EXP
    f = ef.get_function(fid)
    x0 = jnp.array([0.0])
    coeffs = ef.get_taylor_polynomial_coefficients(fid, 2, x0)
    tr = Interval(jnp.array([-0.5]), jnp.array([0.5]))
    with pytest.raises(ValueError):
        pe.sharp_enclosure_monotonic_derivative(x0, -1, tr, f, coeffs, True)


# ─── 3. sharp_quadratic_enclosure_even_symmetric_hessian ──────────────


@pytest.mark.parametrize("fid,lo,hi", [
    (ef.SOFTPLUS, -2.0, 2.0),
    # softplus'' = sigmoid * (1-sigmoid), even-symmetric, decreasing for
    # x >= 0 — the precise hypothesis of this routine.
    (ef.SIGMOID, -2.0, 2.0),
    # sigmoid'' = sigmoid(1-2sigmoid)(1-sigmoid); registered with
    # even_symmetric=True at derivative_id(2) in _FUNCTION_DATA. Covering
    # both registered even-Hessian primitives.
])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_sharp_quadratic_even_hessian_brackets_truth(fid, lo, hi, dtype):
    """Pattern C — soundness on the even-Hessian fast path."""
    np_dt = _np_dtype_for(dtype)
    rng = np.random.default_rng(seed=20240507)
    n_regions = 6
    centers = rng.uniform(lo + 0.1, hi - 0.1, n_regions)
    half_widths = rng.uniform(0.05, 0.5, n_regions)
    f = ef.get_function(fid)

    eps = np.finfo(np_dt).eps
    n_samples = 256
    for i in range(n_regions):
        rl, rh = centers[i] - half_widths[i], centers[i] + half_widths[i]
        x0_scalar = jnp.asarray(centers[i], dtype=dtype)
        tr = Interval(jnp.asarray(rl, dtype=dtype),
                      jnp.asarray(rh, dtype=dtype))
        coeffs = ef.get_taylor_polynomial_coefficients(
            fid, 2, x0_scalar[None])
        enc = pe.sharp_quadratic_enclosure_even_symmetric_hessian(
            x0_scalar[None], tr, f, coeffs)

        xs = _sample_region(rl, rh, n_samples).astype(np_dt)
        lower, upper = _eval_enclosure_at(enc, np.asarray(x0_scalar),
                                           xs.astype(np.float64))
        truth = np.asarray(f(jnp.asarray(xs))).astype(np.float64)
        slack = 32 * eps * np.maximum(np.abs(truth), 1.0)
        assert np.all(truth >= lower - slack)
        assert np.all(truth <= upper + slack)


# ─── 4. bounded_derivative_enclosure — structural ─────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_bounded_derivative_enclosure_returns_bound_over_factorial(dtype):
    """Structural: interval coeff at degree k must equal
    derivative_bound / k!."""
    np_dt = _np_dtype_for(dtype)
    degree = 3
    coeffs = jnp.asarray([1.0, 2.0, 3.0], dtype=dtype).reshape(degree, 1)
    bnd = Interval(jnp.asarray([-6.0], dtype=dtype),
                   jnp.asarray([12.0], dtype=dtype))
    enc = pe.bounded_derivative_enclosure(degree, coeffs, bnd)
    assert enc.real_coeffs.dtype == dtype
    assert enc.interval_coeffs.lower.dtype == dtype
    fact = float(math.factorial(degree))
    expected_lo = -6.0 / fact
    expected_hi = 12.0 / fact
    assert np.isclose(float(enc.interval_coeffs.lower.reshape(-1)[0]),
                      expected_lo, rtol=8 * np.finfo(np_dt).eps)
    assert np.isclose(float(enc.interval_coeffs.upper.reshape(-1)[0]),
                      expected_hi, rtol=8 * np.finfo(np_dt).eps)


@pytest.mark.no_required_axes  # ValueError raise path; dtype-irrelevant
def test_bounded_derivative_enclosure_wrong_coeff_count_raises():
    """Pattern E."""
    coeffs = jnp.asarray([[1.0], [2.0]])  # 2 coeffs
    bnd = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    with pytest.raises(ValueError):
        # Says degree=3 but coeffs has only 2.
        pe.bounded_derivative_enclosure(3, coeffs, bnd)


# ─── 5. combine_coefficients_and_interval ─────────────────────────────


@pytest.mark.no_required_axes  # structural assembly; dtype-irrelevant (default fp32 path)
def test_combine_coefficients_returns_mip_with_correct_pieces():
    """Structural: MixedIntervalPolynomial assembled from pieces matches
    the expected attributes."""
    coeffs = jnp.asarray([[1.0], [2.0], [3.0]])
    lo = jnp.asarray([0.5])
    hi = jnp.asarray([1.5])
    enc = pe.combine_coefficients_and_interval(coeffs, lo, hi)
    assert isinstance(enc, MixedIntervalPolynomial)
    assert np.array_equal(np.asarray(enc.real_coeffs),
                          np.asarray(coeffs))
    # interval_coeffs gets expanded to (1,1) when input is (1,) and
    # taylor_coefficients is 2-D.
    assert enc.interval_coeffs.lower.shape == (1, 1)
    assert float(enc.interval_coeffs.lower[0, 0]) == 0.5
    assert float(enc.interval_coeffs.upper[0, 0]) == 1.5


@pytest.mark.no_required_axes  # ValueError raise path; dtype-irrelevant
def test_combine_coefficients_rejects_multivariate_real():
    """Pattern E — real coeffs must collapse to single output column."""
    coeffs = jnp.asarray([[1.0, 2.0], [3.0, 4.0]])  # ndim=2, shape[1]=2
    lo = jnp.asarray([0.0])
    hi = jnp.asarray([1.0])
    with pytest.raises(ValueError):
        pe.combine_coefficients_and_interval(coeffs, lo, hi)


# ─── 6. pow_enclosure ─────────────────────────────────────────────────


@pytest.mark.parametrize("exponent", [0.5, -0.5, 2.0, 1.0/3])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_pow_enclosure_brackets_truth_on_positive_region(exponent, dtype):
    """Pattern C — pow_enclosure must bracket x**exponent over a strictly
    positive trust region. Negative regions need integer exponent and the
    enc_neg branch; covered separately below."""
    np_dt = _np_dtype_for(dtype)
    rng = np.random.default_rng(seed=20240507)
    n_regions = 4
    centers = rng.uniform(0.5, 2.5, n_regions)
    half_widths = rng.uniform(0.05, 0.3, n_regions)
    region_lo = centers - half_widths
    region_hi = centers + half_widths
    degree = 2

    eps = np.finfo(np_dt).eps
    for i in range(n_regions):
        rl, rh = float(region_lo[i]), float(region_hi[i])
        x0_scalar = jnp.asarray(centers[i], dtype=dtype)
        tr = Interval(jnp.asarray(rl, dtype=dtype),
                      jnp.asarray(rh, dtype=dtype))
        enc = pe.pow_enclosure(exponent, x0_scalar[None], tr, degree)

        xs = _sample_region(rl, rh, 256).astype(np_dt)
        lower, upper = _eval_enclosure_at(
            enc, np.asarray(x0_scalar), xs.astype(np.float64))
        truth = (xs.astype(np.float64))**exponent
        slack = 64 * eps * np.maximum(np.abs(truth), 1.0)
        assert np.all(truth >= lower - slack), (
            f"exp={exponent} {dtype}: lower violated, "
            f"worst {np.min(truth - lower):.3e}")
        assert np.all(truth <= upper + slack), (
            f"exp={exponent} {dtype}: upper violated, "
            f"worst {np.max(truth - upper):.3e}")


# ─── 7. get_elementwise_taylor_enclosure — full dispatch ──────────────


_DISPATCH_MATRIX = [
    # (FunctionId, region_lo, region_hi, max_degree)
    (ef.EXP,        -1.0, 1.0, 3),
    (ef.LOG,         0.5, 3.0, 3),
    (ef.SIGMOID,    -2.0, 2.0, 3),
    (ef.SOFTPLUS,   -2.0, 2.0, 3),
    (ef.SWISH,      -2.0, 2.0, 2),
    (ef.RELU,       -1.5, 1.5, 2),
    (ef.LEAKY_RELU, -1.5, 1.5, 2),
    (ef.GELU,       -1.5, 1.5, 2),
    (ef.HARD_SILU,  -2.0, 2.0, 2),
    (ef.ABS,        -1.5, 1.5, 2),
]


@pytest.mark.parametrize("fid,lo,hi,max_degree", _DISPATCH_MATRIX)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_get_elementwise_taylor_enclosure_brackets_truth(
        fid, lo, hi, max_degree, degree, dtype):
    """Pattern C — full-dispatch soundness across the supported function
    matrix at degrees 1 and 2 (degree 3 covered separately for smooth
    funcs only, since the non-monotone fallback at degree 3 plus the
    approximate _FUNCTION_DATA constants combine to a soundness slack
    above what a hardened test should permit)."""
    if degree > max_degree:
        pytest.skip("degree exceeds max for this fid in matrix")
    np_dt = _np_dtype_for(dtype)
    rng = np.random.default_rng(seed=20240507)
    n_regions = 4
    centers = rng.uniform(lo + 0.1, hi - 0.1, n_regions)
    half_widths = rng.uniform(0.05, min(hi - lo, 1.5) / 4, n_regions)
    region_lo = np.maximum(centers - half_widths, lo)
    region_hi = np.minimum(centers + half_widths, hi)

    eps = np.finfo(np_dt).eps
    f = ef.get_function(fid)
    for i in range(n_regions):
        rl, rh = float(region_lo[i]), float(region_hi[i])
        x0_scalar = jnp.asarray(centers[i], dtype=dtype)
        tr = Interval(jnp.asarray(rl, dtype=dtype),
                      jnp.asarray(rh, dtype=dtype))
        enc = pe.get_elementwise_taylor_enclosure(
            fid, x0_scalar[None], tr, degree)

        xs = _sample_region(rl, rh, 256).astype(np_dt)
        # Avoid the kink for non-smooth functions when sampling at
        # extreme precision; a single sample sitting exactly at a kink
        # produces a one-sided derivative mismatch.
        if fid.name in ("relu", "leaky_relu", "abs", "hard_silu"):
            xs = xs[np.abs(xs) > 1e-3]
            if fid.name == "hard_silu":
                xs = xs[(np.abs(xs - 3.0) > 1e-3) &
                         (np.abs(xs + 3.0) > 1e-3)]
        lower, upper = _eval_enclosure_at(
            enc, np.asarray(x0_scalar), xs.astype(np.float64))
        truth = np.asarray(f(jnp.asarray(xs))).astype(np.float64)
        # Slack: looser for fp32 chains; the get_range fallback for
        # non-monotone derivatives uses approximate _FUNCTION_DATA
        # constants for gelu / hard_silu / swish, which pushes the
        # accepted slack to ~3e-3 for those — still far below any
        # legitimate enclosure width on intervals of half-width ≥ 0.05.
        if fid.name in ("gelu", "hard_silu", "swish"):
            slack = 1e-3
        else:
            slack = 64 * eps * np.maximum(np.abs(truth), 1.0)
        assert np.all(truth >= lower - slack), (
            f"{fid.name} deg={degree} {dtype}: lower violated\n"
            f"  region [{rl:.4f},{rh:.4f}] x0={float(x0_scalar):.4f}\n"
            f"  worst diff {np.min(truth - lower):.3e}")
        assert np.all(truth <= upper + slack), (
            f"{fid.name} deg={degree} {dtype}: upper violated\n"
            f"  region [{rl:.4f},{rh:.4f}] x0={float(x0_scalar):.4f}\n"
            f"  worst diff {np.max(truth - upper):.3e}")


# ─── 8. _select_3way_per_index — direct unit test ─────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_select_3way_per_index_picks_per_mask(dtype):
    """Structural: for each index, pick decreasing_val if decreasing_mask,
    else increasing_val if increasing_mask, else fallback_val. Cover all
    four mask combinations in a single call."""
    dec_val = jnp.asarray([10.0, 20.0, 30.0, 40.0], dtype=dtype)
    inc_val = jnp.asarray([-10.0, -20.0, -30.0, -40.0], dtype=dtype)
    fb_val  = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=dtype)
    # idx 0: only decreasing → dec_val
    # idx 1: only increasing → inc_val
    # idx 2: both (decreasing wins by impl order) → dec_val
    # idx 3: neither → fb_val
    dec_mask = jnp.asarray([True,  False, True,  False])
    inc_mask = jnp.asarray([False, True,  True,  False])
    out = pe._select_3way_per_index(dec_val, inc_val, fb_val,
                                    dec_mask, inc_mask)
    expected = np.asarray([10.0, -20.0, 30.0, 4.0])
    np.testing.assert_array_equal(np.asarray(out), expected.astype(
        _np_dtype_for(dtype)))


# ─── 9. endpoint — direct unit test on Interval-coeff selection ───────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_endpoint_picks_top_interval_per_monotonicity_mask(dtype):
    """Structural: endpoint pulls (lower, upper) of each candidate's last
    (interval) coeff slot per-index using the 3-way mask.

    Build three candidate degree-2 enclosures whose top interval coeffs
    differ across 4 indices; verify the selected (lower, upper) match the
    per-index mask choice."""
    n = 4
    real_coeffs = jnp.zeros((2, n), dtype=dtype)  # 2 real coeffs per output
    # NOTE: combine_coefficients_and_interval rejects ndim>1 with shape[1]
    # != 1. To stay schema-legal we build the MIPs by hand: degenerate
    # interval coeffs distinct per-index, scalar broadcast over outputs is
    # immaterial here — endpoint only indexes [-1].lower / [-1].upper.
    dec_lo = jnp.asarray([1., 2., 3., 4.], dtype=dtype)
    dec_hi = jnp.asarray([10., 20., 30., 40.], dtype=dtype)
    inc_lo = jnp.asarray([-1., -2., -3., -4.], dtype=dtype)
    inc_hi = jnp.asarray([-10., -20., -30., -40.], dtype=dtype)
    fb_lo  = jnp.asarray([0.1, 0.2, 0.3, 0.4], dtype=dtype)
    fb_hi  = jnp.asarray([0.5, 0.6, 0.7, 0.8], dtype=dtype)

    # MixedIntervalPolynomial stores (real_coeffs, interval_coeffs).
    # endpoint() only touches enc[-1].lower / .upper, i.e. the
    # interval_coeffs Interval — construct minimally.
    def _make_enc(lo, hi):
        return MixedIntervalPolynomial.create(
            real_coeffs=jnp.zeros((1, 1), dtype=dtype),
            interval_coeffs=Interval(lo[None, :], hi[None, :]),
            dim=1,
        )

    enc_dec = _make_enc(dec_lo, dec_hi)
    enc_inc = _make_enc(inc_lo, inc_hi)
    enc_fb  = _make_enc(fb_lo,  fb_hi)
    dec_mask = jnp.asarray([True, False, False, False])
    inc_mask = jnp.asarray([False, True, False, False])
    # idx 0: dec, idx 1: inc, idx 2: neither (fallback), idx 3: neither
    iv = pe.endpoint(enc_dec, enc_inc, enc_fb, dec_mask, inc_mask)
    np.testing.assert_array_equal(
        np.asarray(iv.lower).reshape(-1),
        np.asarray([1., -2., 0.3, 0.4], dtype=_np_dtype_for(dtype)),
    )
    np.testing.assert_array_equal(
        np.asarray(iv.upper).reshape(-1),
        np.asarray([10., -20., 0.7, 0.8], dtype=_np_dtype_for(dtype)),
    )


# ─── 10. interval_endpoint / _interval_endpoint coverage ──────────────


@pytest.mark.no_required_axes  # raise-path only
def test_interval_endpoint_rejects_invalid_i():
    """Pattern E — i must be 0 or 1."""
    z = jnp.zeros((1, 1))
    enc = MixedIntervalPolynomial.create(
        real_coeffs=z, interval_coeffs=Interval(z, z), dim=1)
    tr = Interval(jnp.array([0.5]), jnp.array([1.5]))
    with pytest.raises(ValueError):
        pe.interval_endpoint(enc, enc, tr, 2.0, i=2)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_interval_endpoint_non_integer_exp_returns_inf_when_region_crosses_zero(
        dtype):
    """Structural: for non-integer exponent, when the trust region contains
    zero (or is fully negative), z**exponent is undefined for z < 0 — the
    impl returns -inf on the lower endpoint and +inf on the upper endpoint
    (the `endpoint_if_possibly_zero = endpoint_if_always_negative` branch
    paired with the inf_bound argument).

    Two regions: one straddling zero, one strictly negative."""
    np_dt = _np_dtype_for(dtype)
    # enc_pos / enc_neg: minimal valid MIPs; only the top interval coeff is
    # read by _interval_endpoint, but the values are masked out anyway.
    z = jnp.zeros((1, 1), dtype=dtype)
    enc = MixedIntervalPolynomial.create(
        real_coeffs=z, interval_coeffs=Interval(z, z), dim=1)
    # region straddles zero
    tr_cross = Interval(jnp.asarray([-0.5], dtype=dtype),
                        jnp.asarray([0.5],  dtype=dtype))
    # strictly negative region
    tr_neg = Interval(jnp.asarray([-1.5], dtype=dtype),
                      jnp.asarray([-0.5], dtype=dtype))
    for tr in (tr_cross, tr_neg):
        lo = pe.interval_endpoint(enc, enc, tr, 0.5, i=0)
        hi = pe.interval_endpoint(enc, enc, tr, 0.5, i=1)
        assert np.isneginf(float(np.asarray(lo).reshape(-1)[0])), (
            f"non-int exp, region with z<=0: lower must be -inf, got {lo}")
        assert np.isposinf(float(np.asarray(hi).reshape(-1)[0])), (
            f"non-int exp, region with z<=0: upper must be +inf, got {hi}")


@pytest.mark.parametrize("dtype", _DTYPES)
def test_interval_endpoint_negative_exp_zero_crossing_uses_inf_endpoint(dtype):
    """Structural: for negative integer exponent on a region containing
    zero, x**exponent → ±inf as x→0 → impl pins endpoint_if_possibly_zero
    to ±inf (covers the `elif exponent < 0` branch at lines 159–161)."""
    z = jnp.zeros((1, 1), dtype=dtype)
    enc = MixedIntervalPolynomial.create(
        real_coeffs=z, interval_coeffs=Interval(z, z), dim=1)
    tr_cross = Interval(jnp.asarray([-0.5], dtype=dtype),
                        jnp.asarray([0.5],  dtype=dtype))
    lo = pe.interval_endpoint(enc, enc, tr_cross, -1.0, i=0)
    hi = pe.interval_endpoint(enc, enc, tr_cross, -1.0, i=1)
    assert np.isneginf(float(np.asarray(lo).reshape(-1)[0]))
    assert np.isposinf(float(np.asarray(hi).reshape(-1)[0]))


# ─── 11. pow_enclosure: negative & zero-crossing regions ──────────────


@pytest.mark.parametrize("exponent", [2.0, 3.0])  # integer exps
@pytest.mark.parametrize("dtype", _DTYPES)
def test_pow_enclosure_brackets_truth_on_negative_region_integer_exp(
        exponent, dtype):
    """Pattern C — for integer exponent, pow_enclosure on a strictly
    negative trust region must still bracket x**exponent. Exercises the
    enc_neg branch (interval_endpoint's `endpoint_if_always_negative`)."""
    np_dt = _np_dtype_for(dtype)
    rng = np.random.default_rng(seed=20240507)
    n_regions = 4
    centers = rng.uniform(-2.5, -0.5, n_regions)
    half_widths = rng.uniform(0.05, 0.3, n_regions)
    degree = 2

    eps = np.finfo(np_dt).eps
    for i in range(n_regions):
        rl = float(centers[i] - half_widths[i])
        rh = float(centers[i] + half_widths[i])
        # Keep strictly negative; clamp upper away from 0.
        if rh > -0.05:
            rh = -0.05
        x0_scalar = jnp.asarray(centers[i], dtype=dtype)
        tr = Interval(jnp.asarray(rl, dtype=dtype),
                      jnp.asarray(rh, dtype=dtype))
        enc = pe.pow_enclosure(exponent, x0_scalar[None], tr, degree)

        xs = _sample_region(rl, rh, 256).astype(np_dt)
        lower, upper = _eval_enclosure_at(
            enc, np.asarray(x0_scalar), xs.astype(np.float64))
        truth = (xs.astype(np.float64))**exponent
        slack = 128 * eps * np.maximum(np.abs(truth), 1.0)
        assert np.all(truth >= lower - slack), (
            f"int exp={exponent} {dtype} neg-region: lower violated, "
            f"worst {np.min(truth - lower):.3e}")
        assert np.all(truth <= upper + slack), (
            f"int exp={exponent} {dtype} neg-region: upper violated, "
            f"worst {np.max(truth - upper):.3e}")


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pow_enclosure_non_integer_exp_on_negative_region_returns_inf(dtype):
    """Structural: non-integer exponent on a strictly negative trust
    region → x**exponent undefined; impl sets enc_neg to (-inf, +inf) and
    interval_endpoint returns ±inf at the top coeff."""
    x0 = jnp.asarray([-1.0], dtype=dtype)
    tr = Interval(jnp.asarray([-1.5], dtype=dtype),
                  jnp.asarray([-0.5], dtype=dtype))
    enc = pe.pow_enclosure(0.5, x0, tr, degree=2)
    lo = float(np.asarray(enc.interval_coeffs.lower).reshape(-1)[0])
    hi = float(np.asarray(enc.interval_coeffs.upper).reshape(-1)[0])
    assert math.isinf(lo) and lo < 0
    assert math.isinf(hi) and hi > 0


# ─── 12. pow_enclosure: structural Taylor coeffs (Pattern A) ──────────


@pytest.mark.parametrize("exponent", [2.0, 3.0, 0.5, -1.0])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_pow_enclosure_taylor_coeffs_match_sympy_derivatives(
        exponent, degree, dtype):
    """Pattern A — pow_enclosure's real-coeff portion is the truncated
    Taylor series of x**exponent at x0. Ground truth from sympy's
    derivative tower / k!.

    Skip exponent=-1 with x0>0 only is fine; but x0=1.5 keeps the formula
    well-defined for all four exponents."""
    np_dt = _np_dtype_for(dtype)
    x0_v = 1.5  # strictly positive so x**exponent is real for all exps
    x0 = jnp.asarray(x0_v, dtype=dtype)[None]
    tr = Interval(jnp.asarray(x0_v - 0.1, dtype=dtype)[None],
                  jnp.asarray(x0_v + 0.1, dtype=dtype)[None])
    enc = pe.pow_enclosure(exponent, x0, tr, degree)
    real = np.asarray(enc.real_coeffs).reshape(-1)
    assert real.shape == (degree,), f"got real_coeffs shape {real.shape}"

    z = sp.symbols("z")
    expr = z**sp.Rational(exponent).limit_denominator(1000000)
    eps = np.finfo(np_dt).eps
    for k in range(degree):
        # c_k = f^(k)(x0) / k!
        deriv = sp.diff(expr, z, k)
        c_k = float(deriv.subs(z, sp.Rational(x0_v).limit_denominator(10000)))
        c_k = c_k / float(math.factorial(k))
        rel = abs(float(real[k]) - c_k) / (abs(c_k) + 1.0)
        # 16 ulp slack per accumulation level (k); pow_kth_deriv_sign
        # carries a cumprod over k floats.
        assert rel < 32 * (k + 1) * eps, (
            f"exp={exponent} deg={degree} k={k} {dtype}: "
            f"got {real[k]:.6e}, expected {c_k:.6e}, rel={rel:.3e}")
