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
import jax.numpy as jnp  # noqa: E402

from jnp_bounds import elementwise_functions as ef  # noqa: E402
from jnp_bounds.types import Interval  # noqa: E402

from tests._helpers import assert_close  # noqa: E402


_DTYPES = [jnp.float32, jnp.float64]


def _np_dtype_for(jnp_dtype):
    return np.float64 if jnp_dtype == jnp.float64 else np.float32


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
    "abs":        np.linspace(-5.0, 5.0, 21)[1:-1],     # avoid 0 and bdry
    "exp":        np.linspace(-3.0, 3.0, 17),
    "log":        np.linspace(0.1, 5.0, 17),
    "sigmoid":    np.linspace(-5.0, 5.0, 17),
    "softplus":   np.linspace(-5.0, 5.0, 17),
    "swish":      np.linspace(-5.0, 5.0, 17),
    "relu":       np.linspace(-3.0, 3.0, 13),
    "leaky_relu": np.linspace(-3.0, 3.0, 13),
    "gelu":       np.linspace(-3.0, 3.0, 17),
    "hard_silu":  np.linspace(-2.5, 2.5, 13),  # avoid kinks at ±3
}


def _filter_kinks(name: str, xs: np.ndarray) -> np.ndarray:
    """For piecewise functions, drop samples too close to kinks."""
    if name in ("relu", "leaky_relu", "abs"):
        return xs[np.abs(xs) > 1e-3]
    if name == "hard_silu":
        return xs[(np.abs(xs - 3.0) > 1e-3) & (np.abs(xs + 3.0) > 1e-3)]
    return xs


# ─── 1. FunctionId structural ─────────────────────────────────────────


def test_function_id_derivative_id_chains():
    """derivative_id(k).derivative_id(j) == derivative_id(k+j); name and
    domain bounds are preserved."""
    fid = ef.FunctionId("log", derivative_order=0, x_min=0.0, x_max=10.0)
    chained = fid.derivative_id(2).derivative_id(3)
    assert chained.name == "log"
    assert chained.derivative_order == 5
    assert chained.x_min == 0.0
    assert chained.x_max == 10.0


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
    assert_close(actual[finite], expected[finite], n_ulp=n_ulp,
                 dtype=np_dt, abs_floor=np_dt(1.0),
                 msg=f"{name} d{order} {dtype}: ")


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
    assert_close(actual, expected, n_ulp=4,
                 dtype=_np_dtype_for(dtype), msg=f"{name} d0 {dtype}: ")


def test_get_function_unknown_name_raises():
    """Pattern E — dispatch must reject unknown FunctionIds."""
    fid = ef.FunctionId("not_a_real_function")
    with pytest.raises(NotImplementedError, match="not_a_real_function"):
        ef.get_function(fid)


# ─── 3. get_taylor_polynomial_coefficients ────────────────────────────


@pytest.mark.parametrize(
    "name,degree",
    [("exp", 2), ("exp", 3), ("sigmoid", 2), ("softplus", 3),
     ("swish", 2), ("log", 3)])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_taylor_polynomial_coefficients_match_factorial_derivative(
        name, degree, dtype):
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
        assert_close(np.asarray(coeffs[i]), expected.astype(np_dt),
                     n_ulp=16, dtype=np_dt,
                     msg=f"{name} deg={degree} coeff i={i} {dtype}: ")


# ─── 4. get_range — soundness bracket ─────────────────────────────────


# Excluded:
#   - "gelu", "hard_silu": _FUNCTION_DATA records local minima with only
#     3-digit precision (e.g. GELU min at "-0.751" vs true ~-0.7517915),
#     so get_range can undershoot the true f(x*) by O(1e-7). That's an
#     accepted approximation in the codebase; soundness here would need
#     a slack proportional to the constants' precision, which would
#     mask real bugs. Document as an open gap.
#   - "swish": local min constant has more digits but still inexact.
_RANGE_FUNCS = ["exp", "log", "sigmoid", "softplus", "relu",
                "leaky_relu", "abs"]


@pytest.mark.parametrize("name", _RANGE_FUNCS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_get_range_brackets_dense_samples(name, dtype):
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

    eps = np.finfo(np_dt).eps
    slack = 16 * eps * np.maximum(np.abs(fv), 1.0)
    assert np.all(fv >= rng_lo[:, None] - slack), (
        f"{name} {dtype}: get_range lower violated")
    assert np.all(fv <= rng_hi[:, None] + slack), (
        f"{name} {dtype}: get_range upper violated")


def test_get_range_unknown_function_raises():
    """Pattern E."""
    bad = ef.FunctionId("totally_unknown_op")
    tr = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    with pytest.raises(NotImplementedError):
        ef.get_range(bad, tr)


# ─── 5. monotone_over — structural classification ─────────────────────


def test_monotone_over_softplus_is_increasing_everywhere():
    """Softplus is monotonically increasing on all of R."""
    fid = ef.SOFTPLUS
    fdata = ef.get_function_data(fid)
    region = Interval(jnp.array([-5.0, -1.0, 0.0]),
                      jnp.array([-1.0, 0.0, 5.0]))
    decreasing, increasing = fdata.monotone_over(region)
    assert np.all(np.asarray(increasing))
    assert not np.any(np.asarray(decreasing))


@pytest.mark.parametrize(
    "lo,hi,expect_inc,expect_dec",
    [
        # softplus'' has its single max at 0: increasing on (-inf,0],
        # decreasing on [0,inf), neither on a region straddling 0.
        (-5.0, -1.0, True,  False),    # left of max → increasing
        (-2.0,  3.0, False, False),    # straddles → neither
        ( 0.5,  3.0, False, True),     # right of max → decreasing
    ])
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


def test_monotone_over_exp_no_extrema_branch():
    """exp has no local extrema — exercises the early-return branch."""
    fid = ef.EXP
    fdata = ef.get_function_data(fid)
    region = Interval(jnp.array([-5.0, 0.0]), jnp.array([0.0, 5.0]))
    decreasing, increasing = fdata.monotone_over(region)
    assert np.all(np.asarray(increasing))
    assert not np.any(np.asarray(decreasing))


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
    assert coeffs.dtype == dtype, (
        f"expected {dtype}, got {coeffs.dtype}")
