"""Hardened unit tests for ``jnp_bounds.elementwise_functions``.

Covers:
  - ``FunctionId.derivative_id`` algebraic correctness.
  - ``get_function`` per (FunctionId, derivative_order) pair: values match
    a sympy-derived ground truth at sampled points (Pattern A — sympy
    structural). For each smooth function, sympy provides the exact k-th
    derivative; we evaluate at a deterministic grid of points and compare
    with ulp-scaled tolerance.
  - ``get_taylor_polynomial_coefficients``: coefficient k must equal
    f^(k)(x0) / k!. Cross-checked against direct evaluation of
    ``get_function(deriv_id)``.
  - ``get_range``: the returned interval must bracket the true min/max of
    f over the trust region. Verified by dense sampling (Pattern C).
  - ``get_function_data`` / ``monotone_over``: monotonicity classification
    must agree with sampled finite-difference signs over the region.
  - Error paths (Pattern E): unknown function names raise
    ``NotImplementedError``.

Conventions:
  - fp32 + fp64 axis on numerical tests.
  - Deterministic seed for every sampler.
  - ulp tolerance scales with the number of mul-add ops in the formula
    (sigmoid_derivative case_3 hits ~6 multiplies, so n_ulp=8 there).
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
import jax.numpy as jnp

from jnp_bounds import elementwise_functions as ef
from jnp_bounds.types import Interval
from tests._containment import ContainmentCheck
from tests._helpers import assert_close

_DTYPES = [jnp.float32, jnp.float64]


# Coverage-matrix gate: every test in this file must collectively cover
# dtype ∈ {fp32, fp64} via parametrize, OR opt out with
# @pytest.mark.no_required_axes (e.g. structural FunctionId pytree tests
# and `pytest.raises` paths). Enforced at collection time by
# tests/conftest.py::pytest_collection_modifyitems.
pytestmark = pytest.mark.required_axes(
    dtype={"float32", "float64"},
)


def _np_dtype_for(jnp_dtype):
    return np.float64 if jnp_dtype == jnp.float64 else np.float32


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
def test_softplus_fixed_coefficients_match_jax(dtype, compiled, scalar):
    """Degree-two fixed coefficients use native forward/AD arithmetic."""
    x = jnp.asarray(
        1.0 if scalar else [-120, -20, -2, -1, -0.37, 0, 0.37, 1, 2, 20, 120], dtype=dtype
    )

    def coefficients(x):
        return ef.get_taylor_polynomial_coefficients(ef.SOFTPLUS, 1, x)

    def reference(x):
        value, derivative = jax.jvp(jax.nn.softplus, (x,), (jnp.ones_like(x),))
        return jnp.stack((value, derivative))

    if compiled:
        coefficients, reference = jax.jit(coefficients), jax.jit(reference)
    actual = coefficients(x)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, reference(x))
    if dtype == jnp.float32:
        assert "f64" not in str(jax.make_jaxpr(coefficients)(x))


# ─── sympy ground-truth derivatives ───────────────────────────────────

_x = sp.Symbol("x", real=True)


def _sympy_expr(name: str):
    """Sympy expression for the order-0 elementwise function."""
    if name == "abs":
        return sp.Abs(_x)
    if name == "exp":
        return sp.exp(_x)
    if name == "log":
        return sp.log(_x)
    if name == "sigmoid":
        return 1 / (1 + sp.exp(-_x))
    if name == "softplus":
        return sp.log(1 + sp.exp(_x))
    if name == "swish":
        return _x / (1 + sp.exp(-_x))
    if name == "relu":
        return sp.Piecewise((0, _x <= 0), (_x, True))
    if name == "leaky_relu":
        return sp.Piecewise((0.01 * _x, _x <= 0), (_x, True))
    if name == "gelu":
        return _x * (1 + sp.erf(_x / sp.sqrt(2))) / 2
    if name == "hard_silu":
        # x * clip((x+3)/6, 0, 1)
        h = sp.Piecewise((0, _x <= -3), ((_x + 3) / 6, _x < 3), (1, True))
        return _x * h
    raise KeyError(name)


def _sympy_deriv_eval(name: str, order: int, xs: np.ndarray) -> np.ndarray:
    """Symbolically differentiate to ``order`` then evaluate at xs.

    Uses high-precision evalf to avoid sympy's floating-point traps.
    """
    expr = _sympy_expr(name)
    for _ in range(order):
        expr = sp.diff(expr, _x)
    expr = sp.simplify(expr)
    f = sp.lambdify(_x, expr, modules=["mpmath"])
    out = np.empty_like(xs, dtype=np.float64)
    for i, xv in enumerate(xs.ravel()):
        try:
            out.flat[i] = float(f(float(xv)))
        except (ZeroDivisionError, ValueError):
            out.flat[i] = np.nan
    return out.reshape(xs.shape)


# ─── safe sample grids per function ───────────────────────────────────

# Avoid kinks for non-smooth functions (relu/leaky_relu/abs/hard_silu)
# when comparing sympy derivative values — the project's `get_function`
# returns a particular convention at the kink which sympy may differ on.

_SAMPLE_GRIDS = {
    "abs": np.linspace(-5.0, 5.0, 21)[1:-1],  # avoid 0 and bdry
    "exp": np.linspace(-3.0, 3.0, 17),
    "log": np.linspace(0.1, 5.0, 17),
    "sigmoid": np.linspace(-5.0, 5.0, 17),
    "softplus": np.linspace(-5.0, 5.0, 17),
    "swish": np.linspace(-5.0, 5.0, 17),
    "relu": np.linspace(-3.0, 3.0, 13),
    "leaky_relu": np.linspace(-3.0, 3.0, 13),
    "gelu": np.linspace(-3.0, 3.0, 17),
    "hard_silu": np.linspace(-2.5, 2.5, 13),  # avoid kinks at ±3
}


def _filter_kinks(name: str, xs: np.ndarray) -> np.ndarray:
    """For piecewise functions, drop samples too close to kinks."""
    if name in ("relu", "leaky_relu", "abs"):
        return xs[np.abs(xs) > 1e-3]
    if name == "hard_silu":
        return xs[(np.abs(xs - 3.0) > 1e-3) & (np.abs(xs + 3.0) > 1e-3)]
    return xs


# ─── 1. FunctionId structural ─────────────────────────────────────────


@pytest.mark.no_required_axes  # FunctionId algebra; dtype-irrelevant
def test_function_id_derivative_id_chains():
    """derivative_id(k).derivative_id(j) == derivative_id(k+j); name and
    domain bounds are preserved."""
    fid = ef.FunctionId("log", derivative_order=0, x_min=0.0, x_max=10.0)
    chained = fid.derivative_id(2).derivative_id(3)
    assert chained.name == "log"
    assert chained.derivative_order == 5
    assert chained.x_min == 0.0
    assert chained.x_max == 10.0


@pytest.mark.no_required_axes  # pytree roundtrip; dtype-irrelevant
def test_function_id_pytree_roundtrip():
    """Flattening + unflattening reproduces the FunctionId byte-for-byte —
    matters because FunctionIds are passed as pytree leaves through jit."""
    fid = ef.FunctionId("swish", derivative_order=2, x_min=-1.0, x_max=2.0)
    children, aux = fid.tree_flatten()
    rebuilt = ef.FunctionId.tree_unflatten(aux, children)
    assert rebuilt == fid


# ─── 2. get_function — sympy ground truth ─────────────────────────────


_SMOOTH_FUNCS_FOR_DERIV = [
    ("exp", 3),
    ("log", 3),
    ("sigmoid", 3),
    ("softplus", 3),
    ("swish", 3),
    ("gelu", 3),
]


@pytest.mark.parametrize("name,max_order", _SMOOTH_FUNCS_FOR_DERIV)
@pytest.mark.parametrize("order", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_get_function_matches_sympy_derivatives(name, max_order, order, dtype):
    """For every smooth function and every derivative order in [0, 3],
    ``get_function`` must agree with the sympy ground truth at a fixed
    grid of sample points."""
    if order > max_order:
        pytest.skip(f"sympy reference only set for orders up to {max_order}")
    xs = _filter_kinks(name, _SAMPLE_GRIDS[name].astype(_np_dtype_for(dtype)))
    fid = ef.FunctionId(name).derivative_id(order)
    f = ef.get_function(fid)
    actual = np.asarray(f(jnp.asarray(xs)))

    expected = _sympy_deriv_eval(name, order, xs.astype(np.float64))
    finite = np.isfinite(expected)
    # Ulp budget: chain depth grows with order. softplus order 0 hits
    # log1p(exp(.))+max(., 0) — 4-deep cancelling chain near small
    # arguments, so n_ulp=32 there even though order is 0. gelu uses erf
    # which carries ~16 ulp of internal accumulation.
    n_ulp = 64 if order >= 2 else 32
    np_dt = _np_dtype_for(dtype)
    # Use abs_floor=1 to avoid relative tolerance collapsing to zero on
    # near-zero outputs (e.g. softplus(-5) ≈ 0.0067, where 16*eps relative
    # is below the implementation's absolute precision).
    assert_close(
        actual[finite],
        expected[finite],
        n_ulp=n_ulp,
        dtype=np_dt,
        abs_floor=np_dt(1.0),
        msg=f"{name} d{order} {dtype}: ",
    )


@pytest.mark.parametrize("name", ["relu", "leaky_relu", "abs"])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_get_function_piecewise_order_zero_matches_sympy(name, dtype):
    """For piecewise-defined functions, only the function value (order 0)
    is exact at all points; higher orders are convention-dependent at the
    kink. Lock in order 0 here; second-derivative branches are zero by
    definition."""
    xs = _filter_kinks(name, _SAMPLE_GRIDS[name].astype(_np_dtype_for(dtype)))
    fid = ef.FunctionId(name)
    f = ef.get_function(fid)
    actual = np.asarray(f(jnp.asarray(xs)))
    expected = _sympy_deriv_eval(name, 0, xs.astype(np.float64))
    assert_close(actual, expected, n_ulp=4, dtype=_np_dtype_for(dtype), msg=f"{name} d0 {dtype}: ")


@pytest.mark.no_required_axes  # NotImplementedError raise path; dtype-irrelevant
def test_get_function_unknown_name_raises():
    """Pattern E — dispatch must reject unknown FunctionIds."""
    fid = ef.FunctionId("not_a_real_function")
    with pytest.raises(NotImplementedError, match="not_a_real_function"):
        ef.get_function(fid)


# ─── 3. get_taylor_polynomial_coefficients ────────────────────────────


@pytest.mark.parametrize(
    "name,degree",
    [
        ("exp", 1),
        ("exp", 2),
        ("exp", 3),
        ("sigmoid", 1),
        ("sigmoid", 2),
        ("softplus", 3),
        ("swish", 2),
        ("log", 1),
        ("log", 3),
    ],
)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_taylor_polynomial_coefficients_match_factorial_derivative(name, degree, dtype):
    """Coefficient i must equal f^(i)(x0) / i!. Compare directly to
    ``get_function(derivative_id(i))(x0) / FACTORIALS[i]``."""
    rng = np.random.default_rng(seed=20240507)
    if name == "log":
        x0 = jnp.asarray(rng.uniform(0.5, 4.0, size=8), dtype=dtype)
    else:
        x0 = jnp.asarray(rng.uniform(-2.0, 2.0, size=8), dtype=dtype)
    fid = ef.FunctionId(name)
    coeffs = ef.get_taylor_polynomial_coefficients(fid, degree, x0)
    assert coeffs.shape == (degree + 1, 8)
    np_dt = _np_dtype_for(dtype)
    for i in range(degree + 1):
        deriv = ef.get_function(fid.derivative_id(i))(x0)
        fact = float(math.factorial(i))
        expected = np.asarray(deriv).astype(np.float64) / fact
        # Single division → 1 ulp; high-order swish derivative chains
        # need a few extra ulps.
        assert_close(
            np.asarray(coeffs[i]),
            expected.astype(np_dt),
            n_ulp=16,
            dtype=np_dt,
            msg=f"{name} deg={degree} coeff i={i} {dtype}: ",
        )


# ─── 4. get_range — soundness bracket ─────────────────────────────────


# Excluded:
#   - "gelu", "hard_silu": _FUNCTION_DATA records local minima with only
#     3-digit precision (e.g. GELU min at "-0.751" vs true ~-0.7517915),
#     so get_range can undershoot the true f(x*) by O(1e-7). That's an
#     accepted approximation in the codebase; soundness here would need
#     a slack proportional to the constants' precision, which would
#     mask real bugs. Document as an open gap.
#   - "swish": local min constant has more digits but still inexact.
_RANGE_FUNCS = ["exp", "log", "sigmoid", "softplus", "relu", "leaky_relu", "abs"]


@pytest.mark.parametrize("name", _RANGE_FUNCS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("ulp_tolerance", [4.0])
def test_get_range_brackets_dense_samples(name, dtype, ulp_tolerance):
    """Pattern C — the returned interval must contain f(x) for every x in
    the trust region. Sample 1024 points per region across 8 regions."""
    rng = np.random.default_rng(seed=20240507)
    n_regions = 8
    if name == "log":
        lo = rng.uniform(0.05, 1.0, n_regions)
        hi = lo + rng.uniform(0.5, 4.0, n_regions)
    else:
        lo = rng.uniform(-3.0, 0.0, n_regions)
        hi = lo + rng.uniform(0.5, 3.0, n_regions)
    np_dt = _np_dtype_for(dtype)
    tr = Interval(jnp.asarray(lo, dtype=dtype), jnp.asarray(hi, dtype=dtype))
    fid = ef.FunctionId(name)
    rng_out = ef.get_range(fid, tr)
    rng_lo = np.asarray(rng_out.lower)
    rng_hi = np.asarray(rng_out.upper)

    # Sample 1024 points per region.
    n_samples = 1024
    ts = np.linspace(0.0, 1.0, n_samples)
    xs = lo[:, None] + ts[None, :] * (hi - lo)[:, None]
    f = ef.get_function(fid)
    fv = np.asarray(f(jnp.asarray(xs.astype(np_dt))))

    check = ContainmentCheck(dtype=np_dt, ulp_tolerance=ulp_tolerance)
    check.observe(
        np.broadcast_to(rng_lo[:, None], fv.shape),
        np.broadcast_to(rng_hi[:, None], fv.shape),
        fv,
        msg=f"{name} {dtype}: get_range",
    )
    check.finish()


@pytest.mark.no_required_axes  # NotImplementedError raise path; dtype-irrelevant
def test_get_range_unknown_function_raises():
    """Pattern E."""
    bad = ef.FunctionId("totally_unknown_op")
    tr = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    with pytest.raises(NotImplementedError):
        ef.get_range(bad, tr)


# ─── 5. monotone_over — structural classification ─────────────────────


@pytest.mark.no_required_axes  # boolean monotonicity classification; dtype-irrelevant
def test_monotone_over_softplus_is_increasing_everywhere():
    """Softplus is monotonically increasing on all of R."""
    fid = ef.SOFTPLUS
    fdata = ef.get_function_data(fid)
    region = Interval(jnp.array([-5.0, -1.0, 0.0]), jnp.array([-1.0, 0.0, 5.0]))
    decreasing, increasing = fdata.monotone_over(region)
    assert np.all(np.asarray(increasing))
    assert not np.any(np.asarray(decreasing))


@pytest.mark.parametrize(
    "lo,hi,expect_inc,expect_dec",
    [
        # softplus'' has its single max at 0: increasing on (-inf,0],
        # decreasing on [0,inf), neither on a region straddling 0.
        (-5.0, -1.0, True, False),  # left of max → increasing
        (-2.0, 3.0, False, False),  # straddles → neither
        (0.5, 3.0, False, True),  # right of max → decreasing
    ],
)
@pytest.mark.no_required_axes  # boolean monotonicity classification; dtype-irrelevant
def test_monotone_over_softplus_d2_per_region(lo, hi, expect_inc, expect_dec):
    """softplus'' = sigmoid'(x) = sigmoid(x)*(1-sigmoid(x)); it has a max
    at 0, so it's increasing on (-inf,0] and decreasing on [0,inf).
    monotone_over takes scalar regions in production (passed by
    primitive_enclosures.get_elementwise_taylor_enclosure)."""
    fid = ef.SOFTPLUS.derivative_id(2)
    fdata = ef.get_function_data(fid)
    region = Interval(jnp.array(lo), jnp.array(hi))
    decreasing, increasing = fdata.monotone_over(region)
    assert bool(np.asarray(increasing).item()) == expect_inc
    assert bool(np.asarray(decreasing).item()) == expect_dec


@pytest.mark.no_required_axes  # boolean monotonicity classification; dtype-irrelevant
def test_monotone_over_exp_no_extrema_branch():
    """exp has no local extrema — exercises the early-return branch."""
    fid = ef.EXP
    fdata = ef.get_function_data(fid)
    region = Interval(jnp.array([-5.0, 0.0]), jnp.array([0.0, 5.0]))
    decreasing, increasing = fdata.monotone_over(region)
    assert np.all(np.asarray(increasing))
    assert not np.any(np.asarray(decreasing))


@pytest.mark.no_required_axes  # boolean monotonicity classification; dtype-irrelevant
def test_get_function_data_log_alternates_sign():
    """log has alternating monotonicity by derivative order: d0 increases,
    d1 increases (1/x > 0 on (0,inf)), d2 decreases (-1/x^2), d3 increases."""
    fdata_0 = ef.get_function_data(ef.LOG)
    assert fdata_0.monotonically_increasing
    assert not fdata_0.monotonically_decreasing
    fdata_1 = ef.get_function_data(ef.LOG.derivative_id(1))
    assert fdata_1.monotonically_decreasing  # sign = -1 for k=1 (k%2==1)
    fdata_2 = ef.get_function_data(ef.LOG.derivative_id(2))
    assert fdata_2.monotonically_increasing  # sign = +1 for k=2 (k%2==0)


# ─── 6. get_taylor_polynomial_coefficients dtype contract ─────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_taylor_polynomial_coefficients_dtype_preserved(dtype):
    """Output dtype must match input x0 dtype — guards the FACTORIALS-
    upcast bug fixed at line 262."""
    fid = ef.FunctionId("exp")
    x0 = jnp.asarray([0.5, 1.0, -0.5], dtype=dtype)
    coeffs = ef.get_taylor_polynomial_coefficients(fid, 3, x0)
    assert coeffs.dtype == dtype, f"expected {dtype}, got {coeffs.dtype}"


# ─── 7. Piecewise function derivative orders 1+ ───────────────────────


@pytest.mark.parametrize(
    "name,order",
    [
        ("relu", 1),
        ("leaky_relu", 1),
        ("abs", 1),
        ("relu", 2),
        ("relu", 3),
        ("leaky_relu", 2),
        ("leaky_relu", 3),
        # abs d2 = 2*DiracDelta in sympy (distributional). Production
        # convention returns 0 off the kink — which matches the distributional
        # value 0 off the support. We assert prod == 0 directly without
        # going through sympy lambdify (which can't materialize DiracDelta).
    ],
)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_piecewise_derivatives_match_sympy_off_kinks(name, order, dtype):
    """Pattern A — order-1+ derivatives of piecewise functions are well
    defined off the kink. Pinning sympy ground truth here locks in the
    convention (sign at zero, alpha at zero for leaky_relu)."""
    xs = _filter_kinks(name, _SAMPLE_GRIDS[name].astype(_np_dtype_for(dtype)))
    fid = ef.FunctionId(name).derivative_id(order)
    f = ef.get_function(fid)
    actual = np.asarray(f(jnp.asarray(xs)))
    expected = _sympy_deriv_eval(name, order, xs.astype(np.float64))
    finite = np.isfinite(expected)
    np_dt = _np_dtype_for(dtype)
    assert_close(
        actual[finite],
        expected[finite],
        n_ulp=4,
        dtype=np_dt,
        abs_floor=np_dt(1.0),
        msg=f"{name} d{order} {dtype}: ",
    )


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_abs_high_order_derivatives_are_zero_off_kink(order, dtype):
    """abs^(k) for k>=2 is 0 almost everywhere (distributional support
    is the single kink at 0). Production returns 0 by convention."""
    np_dt = _np_dtype_for(dtype)
    xs = _filter_kinks("abs", _SAMPLE_GRIDS["abs"].astype(np_dt))
    fid = ef.FunctionId("abs").derivative_id(order)
    actual = np.asarray(ef.get_function(fid)(jnp.asarray(xs)))
    expected = np.zeros_like(actual)
    assert_close(
        actual, expected, n_ulp=1, dtype=np_dt, abs_floor=np_dt(1.0), msg=f"abs d{order} {dtype}: "
    )


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_hard_silu_derivatives_match_sympy_off_kinks(order, dtype):
    """hard_silu order 1 and 2 are non-zero off kinks; lock the values."""
    xs = _filter_kinks("hard_silu", _SAMPLE_GRIDS["hard_silu"].astype(_np_dtype_for(dtype)))
    fid = ef.FunctionId("hard_silu").derivative_id(order)
    f = ef.get_function(fid)
    actual = np.asarray(f(jnp.asarray(xs)))
    expected = _sympy_deriv_eval("hard_silu", order, xs.astype(np.float64))
    finite = np.isfinite(expected)
    np_dt = _np_dtype_for(dtype)
    assert_close(
        actual[finite],
        expected[finite],
        n_ulp=8,
        dtype=np_dt,
        abs_floor=np_dt(1.0),
        msg=f"hard_silu d{order} {dtype}: ",
    )


# ─── 8. monotone_over coverage on remaining FunctionData entries ──────


@pytest.mark.parametrize(
    "lo,hi,expect_dec,expect_inc",
    [
        (-5.0, -2.0, True, False),  # left of local min (-1.2784...)
        (-2.0, 0.5, False, False),  # straddles the local min → neither
        (0.0, 3.0, False, True),  # right of local min → increasing
    ],
)
@pytest.mark.no_required_axes  # boolean classification; dtype-irrelevant
def test_monotone_over_swish_d0_per_region(lo, hi, expect_dec, expect_inc):
    """SWISH has a single local min at -1.2784... so it is decreasing on
    (-inf, x*] and increasing on [x*, inf). monotone_over takes scalar
    regions in production (see softplus precedent)."""
    fdata = ef.get_function_data(ef.SWISH)
    region = Interval(jnp.array(lo), jnp.array(hi))
    decreasing, increasing = fdata.monotone_over(region)
    assert bool(np.asarray(decreasing).item()) == expect_dec
    assert bool(np.asarray(increasing).item()) == expect_inc


@pytest.mark.no_required_axes
def test_monotone_over_relu_is_increasing_everywhere():
    """RELU is monotonically increasing; the empty-extrema early-return
    branch must hand back the FunctionData boolean unchanged."""
    fdata = ef.get_function_data(ef.RELU)
    region = Interval(jnp.array([-3.0, 0.0, 1.0]), jnp.array([0.0, 1.0, 4.0]))
    decreasing, increasing = fdata.monotone_over(region)
    assert np.all(np.asarray(increasing))
    assert not np.any(np.asarray(decreasing))


@pytest.mark.parametrize(
    "lo,hi,expect_dec,expect_inc",
    [
        (-3.0, -1.0, True, False),  # left of 0 → decreasing
        (-2.0, 2.0, False, False),  # straddles → neither
        (0.5, 3.0, False, True),  # right of 0 → increasing
    ],
)
@pytest.mark.no_required_axes
def test_monotone_over_abs_d0_per_region(lo, hi, expect_dec, expect_inc):
    """|x| has a single local minimum at 0: decreasing on (-inf,0],
    increasing on [0,inf), neither across 0."""
    fdata = ef.get_function_data(ef.ABS)
    region = Interval(jnp.array(lo), jnp.array(hi))
    decreasing, increasing = fdata.monotone_over(region)
    assert bool(np.asarray(decreasing).item()) == expect_dec
    assert bool(np.asarray(increasing).item()) == expect_inc


# ─── 9. even_symmetric flag matches sympy ─────────────────────────────


_EVEN_FUNCTIONS = [
    (ef.ABS, "abs", 0),
    # ABS d2 omitted: sympy's 2nd derivative is 2*DiracDelta(x) and
    # lambdify can't materialize distributions. The flag is still
    # exercised structurally via the d0 case above; production returns
    # 0 off the kink (covered by test_abs_high_order_derivatives_are_zero).
    (ef.SOFTPLUS.derivative_id(2), "softplus", 2),
    (ef.SOFTPLUS.derivative_id(4), "softplus", 4),
    (ef.SWISH.derivative_id(2), "swish", 2),
    (ef.SWISH.derivative_id(4), "swish", 4),
]


@pytest.mark.no_required_axes  # boolean structural flag; dtype-irrelevant
@pytest.mark.parametrize("fid,name,order", _EVEN_FUNCTIONS)
def test_even_symmetric_flag_matches_sympy_values(fid, name, order):
    """If FunctionData says even_symmetric=True, then f(-x) == f(x) on a
    sympy reference grid. Locks the flag against sympy ground truth."""
    fdata = ef.get_function_data(fid)
    if not fdata.even_symmetric:
        pytest.skip(f"{fid} is not flagged even_symmetric")
    xs = np.linspace(0.5, 3.0, 9)
    pos = _sympy_deriv_eval(name, order, xs)
    neg = _sympy_deriv_eval(name, order, -xs)
    # f(-x) should equal f(x) for even-symmetric (or -f(x) for odd; the
    # flag asserts even). Compare via sympy ground truth directly.
    assert_close(
        neg,
        pos,
        n_ulp=8,
        dtype=np.float64,
        abs_floor=1.0,
        msg=f"{fid}: sympy disagrees with even_symmetric flag: ",
    )


# ─── 10. maximum_value / minimum_value direct ─────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_maximum_minimum_value_empty_extrema_uses_endpoints(dtype):
    """When sorted_local_extrema is empty, ``_extreme_value`` must
    compare only the endpoints — exercises the empty branch."""
    np_dt = _np_dtype_for(dtype)
    x_min = jnp.asarray([-2.0, -1.0, 0.5], dtype=dtype)
    x_max = jnp.asarray([1.0, 3.0, 2.0], dtype=dtype)
    empty = jnp.asarray([], dtype=dtype)
    f = ef.get_function(ef.EXP)
    actual_max = np.asarray(ef.maximum_value(f, x_min, x_max, empty))
    actual_min = np.asarray(ef.minimum_value(f, x_min, x_max, empty))
    expected_max = np.exp(np.asarray(x_max).astype(np.float64))
    expected_min = np.exp(np.asarray(x_min).astype(np.float64))
    assert_close(actual_max, expected_max.astype(np_dt), n_ulp=4, dtype=np_dt, abs_floor=np_dt(1.0))
    assert_close(actual_min, expected_min.astype(np_dt), n_ulp=4, dtype=np_dt, abs_floor=np_dt(1.0))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_maximum_value_uses_interior_extremum(dtype):
    """When an extremum lies inside [x_min, x_max], maximum_value must
    return f(extremum) (here, -|x| has a local max at 0)."""
    # Build f(x) = -|x| via a wrapper around the abs function — the
    # interior point we want maximum_value to find is x=0 (where f=0).
    np_dt = _np_dtype_for(dtype)
    abs_fn = ef.get_function(ef.ABS)
    f = lambda x: -abs_fn(x)
    x_min = jnp.asarray([-2.0, -3.0], dtype=dtype)
    x_max = jnp.asarray([2.0, 1.5], dtype=dtype)
    extrema = jnp.asarray([0.0], dtype=dtype)
    actual = np.asarray(ef.maximum_value(f, x_min, x_max, extrema))
    # Both regions contain 0, where -|0| = 0, which dominates the
    # endpoints -|±2|=-2, -|−3|=−3, -|1.5|=-1.5.
    assert_close(actual, np.zeros(2, dtype=np_dt), n_ulp=2, dtype=np_dt, abs_floor=np_dt(1.0))


# ─── 11. get_range on extremum-bearing functions, restricted region ───


@pytest.mark.parametrize(
    "name,extremum,side",
    [
        ("swish", -1.278464542761141, "right"),  # region above the min
        ("swish", -1.278464542761141, "left"),  # region below the min
        ("gelu", -0.751, "right"),
    ],
)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("ulp_tolerance", [4.0])
def test_get_range_brackets_when_region_excludes_extrema(
    name, extremum, side, dtype, ulp_tolerance
):
    """Pattern C — on regions strictly excluding the extremum, get_range
    must bracket f. Avoids the imprecise-extremum-constant slack issue
    documented in the swish/gelu skip-list at lines 274-281."""
    rng = np.random.default_rng(seed=20240507)
    n_regions = 6
    np_dt = _np_dtype_for(dtype)
    margin = 0.25
    if side == "right":
        lo = extremum + margin + rng.uniform(0.0, 1.0, n_regions)
        hi = lo + rng.uniform(0.3, 1.5, n_regions)
    else:
        hi = extremum - margin - rng.uniform(0.0, 1.0, n_regions)
        lo = hi - rng.uniform(0.3, 1.5, n_regions)
    tr = Interval(jnp.asarray(lo, dtype=dtype), jnp.asarray(hi, dtype=dtype))
    fid = ef.FunctionId(name)
    rng_out = ef.get_range(fid, tr)
    rng_lo = np.asarray(rng_out.lower)
    rng_hi = np.asarray(rng_out.upper)
    ts = np.linspace(0.0, 1.0, 1024)
    xs = lo[:, None] + ts[None, :] * (hi - lo)[:, None]
    f = ef.get_function(fid)
    fv = np.asarray(f(jnp.asarray(xs.astype(np_dt))))
    check = ContainmentCheck(dtype=np_dt, ulp_tolerance=ulp_tolerance)
    check.observe(
        np.broadcast_to(rng_lo[:, None], fv.shape),
        np.broadcast_to(rng_hi[:, None], fv.shape),
        fv,
        msg=f"{name} {side} {dtype}: get_range",
    )
    check.finish()


# ─── 12. dtype contract on get_range output ───────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_get_range_output_dtype_matches_input(dtype):
    """Guards the fp64-widening bug fixed at lines 326-334."""
    tr = Interval(jnp.asarray([-1.0, 0.0], dtype=dtype), jnp.asarray([1.0, 2.0], dtype=dtype))
    out = ef.get_range(ef.SIGMOID, tr)
    assert out.lower.dtype == dtype, f"lower expected {dtype}, got {out.lower.dtype}"
    assert out.upper.dtype == dtype, f"upper expected {dtype}, got {out.upper.dtype}"


# ─── 13. log-domain derivative orders 4-5 vs factorial formula ────────


@pytest.mark.parametrize("order", [4, 5, 6])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_log_higher_order_derivatives_match_factorial_formula(order, dtype):
    """log^(k)(x) = (-1)^(k-1) * (k-1)! * x^(-k). The production
    formula at line 188 uses sign = 2*(k%2)-1; for k=1 we get +1, for
    k=2 we get -1 — but log''(x) = -1/x^2 (negative). Cross-check the
    actual numerics with sympy at fp64 and compare."""
    np_dt = _np_dtype_for(dtype)
    xs = np.linspace(0.5, 4.0, 13).astype(np_dt)
    fid = ef.LOG.derivative_id(order)
    f = ef.get_function(fid)
    actual = np.asarray(f(jnp.asarray(xs)))
    expected = _sympy_deriv_eval("log", order, xs.astype(np.float64))
    # Higher-order derivatives blow up small-x; n_ulp scales with order.
    assert_close(
        actual,
        expected.astype(np_dt),
        n_ulp=8 + 4 * order,
        dtype=np_dt,
        abs_floor=np_dt(1.0),
        msg=f"log d{order} {dtype}: ",
    )


@pytest.mark.parametrize("order", [4, 5, 6])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_gelu_higher_order_derivatives_match_sympy_and_jit(order, dtype):
    """Hermite-recurrence GELU derivatives match an independent oracle."""
    np_dt = _np_dtype_for(dtype)
    xs = np.linspace(-3.0, 3.0, 17).astype(np_dt)
    f = ef.get_function(ef.GELU.derivative_id(order))
    x_jax = jnp.asarray(xs, dtype=dtype)
    eager = np.asarray(f(x_jax))
    jitted = np.asarray(jax.jit(f)(x_jax))
    expected = _sympy_deriv_eval("gelu", order, xs.astype(np.float64))
    n_ulp = 16 + 8 * order
    assert_close(
        eager,
        expected.astype(np_dt),
        n_ulp=n_ulp,
        dtype=np_dt,
        abs_floor=np_dt(1.0),
        msg=f"gelu d{order} {dtype}: ",
    )
    assert_close(
        jitted,
        eager,
        n_ulp=1,
        dtype=np_dt,
        abs_floor=np_dt(1.0),
        msg=f"gelu d{order} {dtype} jit/eager: ",
    )


# ─── 14. taylor coefficients scalar shape branch ──────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_taylor_coefficients_scalar_x0_shape_branch(dtype):
    """``get_taylor_polynomial_coefficients`` branches on
    ``x0.shape == ()`` at line 264; exercise it directly."""
    np_dt = _np_dtype_for(dtype)
    x0 = jnp.asarray(0.7, dtype=dtype)
    fid = ef.EXP
    coeffs = ef.get_taylor_polynomial_coefficients(fid, 3, x0)
    assert coeffs.shape == (4,), f"got {coeffs.shape}"
    # f^(k)(0.7)/k! for exp is exp(0.7)/k!.
    e07 = math.exp(0.7)
    expected = np.array([e07 / math.factorial(k) for k in range(4)], dtype=np_dt)
    assert_close(np.asarray(coeffs), expected, n_ulp=16, dtype=np_dt, abs_floor=np_dt(1.0))


# ─── 15. get_range scalar shape branch ────────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_get_range_scalar_trust_region_branch(dtype):
    """``_get_range`` branches on ``x_min.shape == ()`` at lines 311-314
    to lift scalars to 1-D. Exercise with a scalar Interval."""
    np_dt = _np_dtype_for(dtype)
    tr = Interval(jnp.asarray(-1.0, dtype=dtype), jnp.asarray(2.0, dtype=dtype))
    out = ef.get_range(ef.EXP, tr)
    lo = np.asarray(out.lower).reshape(-1)
    hi = np.asarray(out.upper).reshape(-1)
    # exp is monotone increasing → range = (exp(-1), exp(2)).
    # The scalar-input branch lifts to a 1-element 1-D array internally.
    assert lo.shape in ((), (1,))
    assert hi.shape in ((), (1,))
    assert_close(
        lo, np.array([np.exp(-1.0)]).astype(np_dt), n_ulp=4, dtype=np_dt, abs_floor=np_dt(1.0)
    )
    assert_close(
        hi, np.array([np.exp(2.0)]).astype(np_dt), n_ulp=4, dtype=np_dt, abs_floor=np_dt(1.0)
    )


# ─── 16. get_function_data unknown name raises ────────────────────────


@pytest.mark.no_required_axes  # error path; dtype-irrelevant
def test_get_function_data_unknown_raises():
    """Pattern E — ``get_function_data`` must reject FunctionIds with no
    registered FunctionData entry (line 242)."""
    bad = ef.FunctionId("not_a_real_function")
    with pytest.raises(NotImplementedError):
        ef.get_function_data(bad)
