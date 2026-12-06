"""Validity tests for mixed_polynomials_arithmetic ops.

Test strategy:

  - **Algebraic ops with real-only inputs** (add, scalar_multiply,
    integer_power, compose_polynomials, multiply_interval_polynomials):
    structural comparison vs sympy-computed exact truth. Coefficient-
    by-coefficient equality up to ulp tolerance. This catches bugs
    where the result polynomial happens to agree with truth at sampled
    points but is structurally different (e.g., the
    `multiply_interval_polynomials` slot-assignment bug we found by
    sampling-luck — one symbolic comparison would have surfaced it
    instantly).

  - **Bounds-related ops** (eval at interval input,
    enclose_in_trust_region, eval with interval coeffs): random
    sampling. Sympy's algebra over interval coefficients isn't
    well-developed; sampling matches the bound semantics.

  - **Multivariate** (dim ∈ {1, 2, 3}) coverage throughout.

No Hypothesis — fixed-seed `np.random.default_rng` + pytest
parameterize over (dim, degree) is cleaner than strategy plumbing for
polynomial coefficients.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

# Enable x64 so fp64 dtype-axis tests can run alongside fp32. Must be set
# before any jax computation; conftest GPU pin still applies.
jax.config.update("jax_enable_x64", True)
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_coeff_len_to_degree_cache,
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from tests._helpers import assert_close

# Dtype matrix for parametrize widening. Both fp32 and fp64 must hit the
# same code paths; fp64 is just a wider dtype, not a different algorithm.
_DTYPES = [jnp.float32, jnp.float64]


def _np_dtype_for(jnp_dtype):
    """Map jnp dtype to numpy dtype for `np.finfo` and array casts."""
    if jnp_dtype == jnp.float64:
        return np.float64
    return np.float32


# ─── shared helpers ──────────────────────────────────────────────────


def _exponents(dim, degree):
    """(num_coeffs, dim) array of monomial exponent tuples."""
    return np.asarray(dim_degree_to_exponents_cache.np[(dim, degree)][0])


def _num_coeffs(dim, degree):
    return dim_degree_to_coeff_len_cache[(dim, degree)]


def _num_real_coeffs(dim, degree):
    """Number of real (deg < N) coefficient slots in a deg-N MIP."""
    if degree == 0:
        return 1
    return _num_coeffs(dim, degree - 1)


def _random_real_poly(dim, degree, rng, dtype=jnp.float32, scale=1.0):
    """Build a real-only MIP at given (dim, degree)."""
    n = _num_coeffs(dim, degree)
    real = jnp.asarray(rng.normal(size=(n, 1)).astype(np.float32) * scale, dtype)
    empty = jnp.asarray(np.empty((0, 1)), dtype)
    return MixedIntervalPolynomial(
        real_coeffs=real,
        interval_coeffs=Interval(empty, empty),
        dim=dim,
    )


def _degenerate_mixed_poly(dim, degree, rng, dtype=jnp.float32, scale=1.0):
    """MIP with real coeffs for degrees < N and *degenerate* (lo==hi)
    interval coeffs at degree N. Functionally equivalent to a real-only
    polynomial but routed through the interval-branch code path."""
    n_real = _num_real_coeffs(dim, degree)
    n_intv = _num_coeffs(dim, degree) - n_real
    real = jnp.asarray(rng.normal(size=(n_real, 1)).astype(np.float32) * scale, dtype)
    if n_intv == 0:
        empty = jnp.asarray(np.empty((0, 1)), dtype)
        return MixedIntervalPolynomial(
            real_coeffs=real, interval_coeffs=Interval(empty, empty), dim=dim
        )
    pts = rng.normal(size=(n_intv, 1)).astype(np.float32) * scale
    pts_j = jnp.asarray(pts, dtype)
    return MixedIntervalPolynomial(
        real_coeffs=real, interval_coeffs=Interval(pts_j, pts_j), dim=dim
    )


def _mip_to_sympy(mip, dim):
    """Convert fixed and degenerate interval coefficients to a SymPy expression."""
    syms = _sympy_syms(dim)
    degree = dim_coeff_len_to_degree_cache[(dim, mip.num_coeffs)]
    exps = _exponents(dim, degree)
    lo, hi = map(np.asarray, (mip.interval_coeffs.lower, mip.interval_coeffs.upper))
    np.testing.assert_array_equal(lo, hi, err_msg="SymPy equality requires point coefficients")
    coeffs = np.concatenate((np.asarray(mip.real_coeffs).ravel(), lo.ravel()))
    expr = sp.Integer(0)
    for coefficient, powers in zip(coeffs, exps, strict=True):
        monomial = sp.prod(symbol ** int(power) for symbol, power in zip(syms, powers, strict=True))
        expr += sp.nsimplify(float(coefficient), rational=False) * monomial
    return sp.expand(expr), syms


def _random_mixed_poly(dim, degree, rng, dtype=jnp.float32, scale=1.0, intv_radius=0.05):
    """Build a MIP at (dim, degree) with real coeffs for degrees < N
    and interval coeffs at degree N."""
    n_real = _num_real_coeffs(dim, degree)
    n_intv = _num_coeffs(dim, degree) - n_real
    real = jnp.asarray(rng.normal(size=(n_real, 1)).astype(np.float32) * scale, dtype)
    if n_intv == 0:
        empty = jnp.asarray(np.empty((0, 1)), dtype)
        return MixedIntervalPolynomial(
            real_coeffs=real, interval_coeffs=Interval(empty, empty), dim=dim
        )
    centers = rng.normal(size=(n_intv, 1)).astype(np.float32) * scale
    radii = rng.uniform(0.001, intv_radius, size=(n_intv, 1)).astype(np.float32)
    lo = jnp.asarray(centers - radii, dtype)
    hi = jnp.asarray(centers + radii, dtype)
    return MixedIntervalPolynomial(
        real_coeffs=real, interval_coeffs=Interval(lo, hi), dim=dim
    )


def _eval_truth_real(p, x):
    """Direct sum over monomials at fixed `x` (1-D vector). Real-only
    poly. Returns scalar truth."""
    dim = x.shape[0]
    degree = dim_coeff_len_to_degree_cache[(dim, p.num_coeffs)]
    exps = _exponents(dim, degree)
    real = np.asarray(p.real_coeffs)  # (n_real, 1)
    n_real = real.shape[0]
    truth = 0.0
    for i in range(n_real):
        m = float(np.prod(np.asarray(x) ** exps[i]))
        truth += float(real[i, 0]) * m
    return truth


def _eval_truth_at_corner(p, x, coeff_choice):
    """Evaluate poly at fixed `x`, using `coeff_choice` ∈ {'lower',
    'upper', 'midpoint'} for the interval coefficients. Returns
    scalar truth."""
    dim = x.shape[0]
    degree = dim_coeff_len_to_degree_cache[(dim, p.num_coeffs)]
    exps = _exponents(dim, degree)
    real = np.asarray(p.real_coeffs)
    n_real = real.shape[0]
    n_intv = p.num_interval_coeffs
    truth = 0.0
    for i in range(n_real):
        m = float(np.prod(np.asarray(x) ** exps[i]))
        truth += float(real[i, 0]) * m
    if n_intv > 0:
        lo, hi = map(np.asarray, ia.endpoints(p.interval_coeffs))
        for i in range(n_intv):
            m = float(np.prod(np.asarray(x) ** exps[n_real + i]))
            if coeff_choice == "lower":
                c = float(lo[i, 0])
            elif coeff_choice == "upper":
                c = float(hi[i, 0])
            else:  # midpoint
                c = 0.5 * (float(lo[i, 0]) + float(hi[i, 0]))
            truth += c * m
    return truth


def _sample_box(low, high, n, rng, dim):
    """n samples uniformly in box [low, high]^dim, shape (n, dim)."""
    return rng.uniform(low, high, (n, dim)).astype(np.float32)


def _eval_bounds_at(p, samples, dtype=jnp.float32):
    """Evaluate independent sample points in one batched JAX dispatch."""
    result = jax.vmap(lambda x: ipoly.eval(p, x))(jnp.asarray(samples, dtype=dtype))
    if ia.is_interval(result):
        return tuple(np.asarray(x).reshape(len(samples), -1)[:, 0] for x in ia.endpoints(result))
    values = np.asarray(result).reshape(len(samples), -1)[:, 0]
    return values, values


# ─── sympy ground-truth helpers ──────────────────────────────────────


def _sympy_syms(dim):
    """Return a tuple of sympy symbols (x0, x1, ..., x{dim-1})."""
    return sp.symbols(f"_x0:{dim}", real=True)


def _sympy_coeff_at(expr, syms, exponents):
    """Coefficient of monomial x_0^e_0 * x_1^e_1 * ... in `expr`."""
    poly = sp.Poly(sp.expand(expr), *syms)
    try:
        c = poly.coeff_monomial(tuple(int(e) for e in exponents))
    except sp.PolynomialError, KeyError:
        c = sp.Integer(0)
    return float(c)


def _assert_mip_equals_sympy(
    mip, expected_expr, dim, expected_degree, n_ulp=8, msg="", dtype=jnp.float32
):
    """Coefficient-by-coefficient equality between a MIP result and a
    sympy ground-truth expression.

    Handles both real-only result (interval slots empty) and the split
    layout where some output slots land in interval_coeffs as
    degenerate point intervals (relevant for ops like
    multiply_interval_polynomials).

    `dtype` selects which `eps` to use for ulp scaling. fp64 inputs get
    a smaller absolute tolerance — same ulp budget, smaller ulp.
    """
    syms = _sympy_syms(dim)
    expected_expr = sp.expand(expected_expr)
    exps = np.asarray(dim_degree_to_exponents_cache.np[(dim, expected_degree)][0])
    expected = np.array(
        [_sympy_coeff_at(expected_expr, syms, row) for row in exps], dtype=np.float64
    )

    n_real = mip.num_real_coeffs
    n_intv = mip.num_interval_coeffs
    if n_real + n_intv != len(expected):
        raise AssertionError(
            f"{msg}MIP has {n_real}+{n_intv} = {n_real + n_intv} coeffs "
            f"but expected polynomial has {len(expected)} monomials "
            f"(dim={dim}, degree={expected_degree})"
        )

    actual_real = np.asarray(mip.real_coeffs).flatten().astype(np.float64)
    eps = np.finfo(_np_dtype_for(dtype)).eps
    real_tol = n_ulp * eps * np.maximum(np.abs(expected[:n_real]), 1.0)
    diff_real = np.abs(actual_real - expected[:n_real])
    bad_real = diff_real > real_tol
    if np.any(bad_real):
        idx = int(np.argmax(diff_real - real_tol))
        raise AssertionError(
            f"{msg}real-coeff mismatch at slot {idx} (monomial "
            f"exponents {tuple(exps[idx].tolist())}):\n"
            f"  actual   = {actual_real[idx]!r}\n"
            f"  expected = {expected[idx]!r}\n"
            f"  diff = {float(diff_real[idx]):.3e}, "
            f"tol = {float(real_tol[idx]):.3e}"
        )

    if n_intv > 0:
        actual_lo = np.asarray(mip.interval_coeffs.lower).flatten().astype(np.float64)
        actual_hi = np.asarray(mip.interval_coeffs.upper).flatten().astype(np.float64)
        intv_expected = expected[n_real:]
        intv_tol = n_ulp * eps * np.maximum(np.abs(intv_expected), 1.0)
        # Interval slot must contain the expected value; for real-only
        # ops the interval is degenerate (lower == upper == expected).
        below = (intv_expected - actual_hi) > intv_tol
        above = (actual_lo - intv_expected) > intv_tol
        bad_intv = below | above
        if np.any(bad_intv):
            idx = int(np.argmax(np.maximum(intv_expected - actual_hi, actual_lo - intv_expected)))
            raise AssertionError(
                f"{msg}interval slot {idx} doesn't contain expected "
                f"(monomial exponents "
                f"{tuple(exps[n_real + idx].tolist())}):\n"
                f"  actual   = [{actual_lo[idx]!r}, {actual_hi[idx]!r}]\n"
                f"  expected = {intv_expected[idx]!r}\n"
                f"  tol = {float(intv_tol[idx]):.3e}"
            )


# ─── 1. eval validity (multivariate, with interval coeffs) ───────────


def _assert_bracket(bound_lo, bound_hi, truth, n_ulp, msg=""):
    """Direct float bracket assertion with ulp-scaled tolerance."""
    eps = np.finfo(np.float32).eps
    tol = n_ulp * eps * max(abs(float(truth)), 1.0)
    if not (bound_lo - tol <= truth <= bound_hi + tol):
        raise AssertionError(
            f"{msg}truth {truth:.6e} not in [{bound_lo:.6e}, {bound_hi:.6e}] "
            f"(tol={tol:.3e}, n_ulp={n_ulp})"
        )


@pytest.mark.parametrize(
    "dim,degree,n_samples",
    [
        (1, 1, 50),
        (1, 2, 50),
        (1, 3, 50),
        (2, 1, 50),
        (2, 2, 50),
        (3, 1, 50),
        (3, 2, 50),
    ],
)
def test_eval_real_only_validity(dim, degree, n_samples):
    """For a real-only MIP, eval(p, x) at each sampled x must enclose
    the sympy-computed exact polynomial value at x. eval uses
    interval-arithmetic accumulation internally — the result is an
    Interval bracketing the (real) truth, not equal to it."""
    rng = np.random.default_rng(dim * 100 + degree)
    p = _random_real_poly(dim, degree, rng)
    expr, syms = _mip_to_sympy(p, dim)
    samples = _sample_box(-0.5, 0.5, n_samples, rng, dim)
    bound_los, bound_his = _eval_bounds_at(p, samples)
    n_ulp = _num_real_coeffs(dim, degree) * 4 + 4
    for x, bound_lo, bound_hi in zip(samples, bound_los, bound_his, strict=True):
        # Sympy exact ground truth at this sample
        truth = float(expr.subs({s: float(xi) for s, xi in zip(syms, x)}))
        _assert_bracket(bound_lo, bound_hi, truth, n_ulp, msg=f"dim={dim}, degree={degree}: ")


@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 2),
        (3, 2),
    ],
)
def test_eval_interval_coeffs_brackets_corners(dim, degree):
    """For a MIP with interval coeffs at degree N, eval(p, x) at fixed x
    must enclose the value at every corner choice of interval coefs.
    Test 3 corners: lower, upper, midpoint."""
    rng = np.random.default_rng(dim * 1000 + degree)
    p = _random_mixed_poly(dim, degree, rng, intv_radius=0.1)
    samples = _sample_box(-0.3, 0.3, 30, rng, dim)
    bound_los, bound_his = _eval_bounds_at(p, samples)
    for x, bound_lo, bound_hi in zip(samples, bound_los, bound_his, strict=True):
        for choice in ("lower", "upper", "midpoint"):
            truth = _eval_truth_at_corner(p, x, choice)
            n_ulp = _num_coeffs(dim, degree) * 2 + 4
            tol = n_ulp * np.finfo(np.float32).eps * max(abs(truth), 1.0)
            assert bound_lo - tol <= truth <= bound_hi + tol, (
                f"dim={dim}, degree={degree}, choice={choice}: "
                f"truth={truth} not in [{bound_lo}, {bound_hi}]"
            )


# ─── 2. add — structural (sympy) ─────────────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 2),
        (2, 3),
        (3, 2),
    ],
)
def test_add_real_only_structural(dim, degree, dtype):
    """For real-only inputs: add(pa, pb) must produce a polynomial
    whose coefficients exactly match sympy's `expand(pa + pb)` per
    monomial slot, modulo ulp."""
    rng = np.random.default_rng(dim * 7 + degree)
    pa = _random_real_poly(dim, degree, rng, dtype=dtype)
    pb = _random_real_poly(dim, degree, rng, dtype=dtype)
    pr = ipoly.add(pa, pb)
    expr_a, _ = _mip_to_sympy(pa, dim)
    expr_b, _ = _mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a + expr_b)
    _assert_mip_equals_sympy(
        pr,
        expected,
        dim,
        expected_degree=degree,
        n_ulp=4,
        dtype=dtype,
        msg=f"add[dim={dim}, degree={degree}, dtype={dtype}]: ",
    )


# ─── 3. scalar_multiply — structural (sympy) ─────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree,scalar,kind,seed",
    [
        # Fixed coefficients.
        (1, 1, 2.5, "real", 264),
        (1, 2, 2.5, "real", 265),
        (1, 2, -2.5, "real", 265),
        (1, 3, 1.5, "real", 166),
        (2, 2, 3.0, "real", 328),
        (2, 3, -2.0, "real", 229),
        (3, 2, -1.5, "real", 191),
        # Degenerate interval polynomial.
        (1, 1, 2.5, "interval_poly", 356),
        (1, 2, 2.5, "interval_poly", 379),
        (1, 2, -2.5, "interval_poly", 379),
        (1, 3, 1.5, "interval_poly", 302),
        (2, 2, 3.0, "interval_poly", 512),
        (3, 2, -1.5, "interval_poly", 445),
        # Degenerate interval scalar.
        (1, 1, 2.5, "interval_scalar", 370),
        (1, 2, 2.5, "interval_scalar", 401),
        (1, 2, -2.5, "interval_scalar", 401),
        (1, 3, 1.5, "interval_scalar", 332),
        (2, 2, 3.0, "interval_scalar", 540),
        (3, 2, -1.5, "interval_scalar", 479),
        # Both operands carry degenerate intervals.
        (1, 1, 2.0, "interval_both", 322),
        (1, 2, 2.0, "interval_both", 335),
        (1, 2, -2.0, "interval_both", 335),
        (1, 3, 1.5, "interval_both", 298),
        (2, 2, 1.5, "interval_both", 394),
        (3, 2, 1.5, "interval_both", 503),
    ],
)
def test_scalar_multiply_structural(dim, degree, scalar, kind, seed, dtype):
    """Independent SymPy coefficients across fixed/degenerate interval paths."""
    rng = np.random.default_rng(seed)
    factory = (
        _degenerate_mixed_poly if kind in ("interval_poly", "interval_both") else _random_real_poly
    )
    p = factory(dim, degree, rng, scale=1.0 if kind == "real" else 0.5, dtype=dtype)
    value = jnp.asarray(scalar, dtype)
    factor = Interval(value, value) if kind in ("interval_scalar", "interval_both") else value
    result = ipoly.scalar_multiply(p, factor)
    expr, _ = _mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(
        result,
        expected,
        dim,
        expected_degree=degree,
        n_ulp=4,
        dtype=dtype,
        msg=f"scalar_multiply[{kind}, dim={dim}, degree={degree}, scalar={scalar}, dtype={dtype}]: ",
    )


# ─── 4. integer_power — structural (sympy) ───────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("centered", [False, True])
@pytest.mark.parametrize(
    "dim,degree,power,kind,seed",
    [
        # Fixed coefficients.
        (1, 1, 2, "real", 119),
        (1, 1, 3, "real", 120),
        (1, 2, 2, "real", 219),
        (1, 2, 3, "real", 220),
        (1, 3, 2, "real", 319),
        (2, 1, 2, "real", 136),
        (2, 1, 3, "real", 137),
        (2, 2, 2, "real", 236),
        (3, 1, 2, "real", 153),
        # Degenerate interval polynomial.
        (1, 1, 2, "interval_poly", 140),
        (1, 2, 2, "interval_poly", 181),
        (1, 3, 2, "interval_poly", 222),
        (2, 1, 2, "interval_poly", 237),
        (3, 1, 2, "interval_poly", 334),
    ],
)
def test_integer_power_structural(dim, degree, power, kind, seed, dtype, centered):
    """Independent SymPy coefficients across fixed/degenerate interval paths."""
    rng = np.random.default_rng(seed)
    factory = (
        _degenerate_mixed_poly if kind in ("interval_poly", "interval_both") else _random_real_poly
    )
    p = factory(dim, degree, rng, scale=0.3, dtype=dtype)
    if centered:
        p = MixedIntervalPolynomial(p.real_coeffs.at[0].set(0), p.interval_coeffs, dim=dim)
    result = ipoly.integer_power(p, power=power, centered=centered)
    expr, _ = _mip_to_sympy(p, dim)
    expected = sp.expand(expr**power)
    result_degree = degree * power
    n_ulp = (_num_coeffs(dim, min(result_degree, 3)) + 2) * (4 if kind == "real" else 8)
    _assert_mip_equals_sympy(
        result,
        expected,
        dim,
        expected_degree=result_degree,
        n_ulp=n_ulp,
        dtype=dtype,
        msg=f"integer_power[{kind}, dim={dim}, degree={degree}, power={power}, dtype={dtype}]: ",
    )


# ─── 5. compose_polynomials — structural (sympy) ─────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim_inner,outer_deg,inner_deg,kind,seed",
    [
        # Fixed coefficients.
        (1, 2, 1, "real", 38),
        (1, 3, 2, "real", 46),
        (2, 2, 1, "real", 61),
        (3, 2, 1, "real", 84),
        (3, 2, 2, "real", 85),
        # Degenerate interval outer polynomial.
        (1, 2, 1, "interval_outer", 116),
        (1, 3, 2, "interval_outer", 124),
        (2, 2, 1, "interval_outer", 217),
        # Degenerate interval inner polynomial.
        (1, 2, 1, "interval_inner", 126),
        (1, 3, 2, "interval_inner", 138),
        (2, 2, 1, "interval_inner", 229),
        # Both operands carry degenerate intervals.
        (1, 2, 1, "interval_both", 178),
        (1, 3, 2, "interval_both", 202),
        (2, 2, 1, "interval_both", 309),
    ],
)
def test_compose_structural(dim_inner, outer_deg, inner_deg, kind, seed, dtype):
    """Independent SymPy coefficients across fixed/degenerate interval paths."""
    rng = np.random.default_rng(seed)
    outer_factory = (
        _degenerate_mixed_poly if kind in ("interval_outer", "interval_both") else _random_real_poly
    )
    inner_factory = (
        _degenerate_mixed_poly if kind in ("interval_inner", "interval_both") else _random_real_poly
    )
    outer = outer_factory(1, outer_deg, rng, scale=0.5, dtype=dtype)
    inner = inner_factory(dim_inner, inner_deg, rng, scale=0.3, dtype=dtype)
    result = ipoly.compose_polynomials(outer, inner)
    outer_expr, outer_syms = _mip_to_sympy(outer, 1)
    inner_expr, inner_syms = _mip_to_sympy(inner, dim_inner)
    inner_zerod = inner_expr - inner_expr.subs(dict.fromkeys(inner_syms, 0))
    expected = sp.expand(outer_expr.subs(outer_syms[0], inner_zerod))
    result_degree = outer_deg * inner_deg
    n_ulp = (result_degree + 5) * (4 if kind == "real" else 8)
    _assert_mip_equals_sympy(
        result,
        expected,
        dim_inner,
        expected_degree=result_degree,
        n_ulp=n_ulp,
        dtype=dtype,
        msg=f"compose[{kind}, dim={dim_inner}, outer={outer_deg}, inner={inner_deg}, dtype={dtype}]: ",
    )


def test_compose_rejects_non_univariate_outer():
    """Equal coefficient counts do not make a multivariate outer polynomial univariate."""
    empty = jnp.empty((0, 1), jnp.float32)
    outer = MixedIntervalPolynomial(
        jnp.asarray([[10.0], [20.0], [30.0]], jnp.float32), Interval(empty, empty), dim=2
    )
    inner = MixedIntervalPolynomial(
        jnp.asarray([[0.0], [2.0]], jnp.float32), Interval(empty, empty), dim=1
    )
    with pytest.raises(ValueError, match="univariate"):
        ipoly.compose_polynomials(outer, inner)


@pytest.mark.parametrize(
    "operation",
    ["add", "add_real_coeffs_only", "multiply_interval_polynomials", "arbitrary_bilinear"],
)
@pytest.mark.parametrize("constant", [False, True])
def test_binary_operations_reject_different_dimensions(operation, constant):
    """Matching buffers, including constants, cannot mix polynomial domains."""
    real = jnp.ones((1 if constant else 3, 1), jnp.float32)
    empty = jnp.empty((0, 1), jnp.float32)
    a, b = (MixedIntervalPolynomial(real, Interval(empty, empty), dim=dim) for dim in (1, 2))
    call = getattr(ipoly, operation)
    if operation == "arbitrary_bilinear":
        call = lambda a, b: ipoly.arbitrary_bilinear(a, b, ia.multiply, output_data_shape=(1,))
    for run in (call, jax.jit(call)):
        with pytest.raises(ValueError, match="dimensions must match"):
            run(a, b)


@pytest.mark.parametrize(
    "operation",
    ["eval", "range_over_box", "enclose_in_trust_region", "restrict_to_line", "coefficient"],
)
def test_polynomial_coordinates_match_stored_dimension(operation):
    empty = jnp.empty((0,), jnp.float32)
    poly = MixedIntervalPolynomial(jnp.ones(3, jnp.float32), Interval(empty, empty), dim=1)
    wrong = jnp.ones(2, jnp.float32)
    args = {
        "eval": (wrong,),
        "range_over_box": (-wrong, wrong),
        "enclose_in_trust_region": (Interval(-wrong, wrong), 1),
        "restrict_to_line": (wrong,),
        "coefficient": ((1, 0),),
    }[operation]
    with pytest.raises(ValueError, match="dimension"):
        getattr(ipoly, operation)(poly, *args)


# ─── 6. enclose_in_trust_region validity ─────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,full_degree,max_degree",
    [
        (1, 3, 2),
        (1, 4, 2),
        (2, 3, 2),
        (3, 3, 2),
    ],
)
def test_enclose_in_trust_region_validity(dim, full_degree, max_degree, dtype):
    """enclose_in_trust_region(p, tr, max_degree) must enclose p over
    the entire trust region, even after truncation."""
    rng = np.random.default_rng(dim * 31 + full_degree * 5 + max_degree)
    p = _random_real_poly(dim, full_degree, rng, scale=0.5, dtype=dtype)
    radius = 0.1
    tr = Interval(jnp.full((dim,), -radius, dtype=dtype), jnp.full((dim,), radius, dtype=dtype))
    pr = ipoly.enclose_in_trust_region(p, tr, max_degree=max_degree)
    samples = _sample_box(-radius, radius, 50, rng, dim)
    bound_los, bound_his = _eval_bounds_at(pr, samples, dtype=dtype)
    for x, bound_lo, bound_hi in zip(samples, bound_los, bound_his, strict=True):
        truth = _eval_truth_real(p, x)
        n_ulp = _num_coeffs(dim, full_degree) * 4 + 8
        tol = n_ulp * np.finfo(_np_dtype_for(dtype)).eps * max(abs(truth), 1.0)
        assert bound_lo - tol <= truth <= bound_hi + tol, (
            f"dim={dim}, full_deg={full_degree}, max_deg={max_degree}, "
            f"dtype={dtype}: "
            f"truncated bound doesn't enclose truth at x={x}"
        )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,full_degree",
    [
        (1, 2),
        (1, 3),
        (2, 2),
        (3, 2),
    ],
)
def test_enclose_in_trust_region_max_degree_zero(dim, full_degree, dtype):
    """`enclose_in_trust_region(p, tr, max_degree=0)` boundary branch
    (production lines 386-394): result is a degree-0 MIP whose single
    interval coefficient is `eval(p, tr)`. Verify (i) the layout
    (no real_coeffs, exactly one interval coeff) and (ii) the interval
    encloses the truth `p(x)` cell-wise across the trust region.

    Pattern C: bracket-sample. The output interval coeff IS the
    enclosure; it must contain `p(x)` for every x in the trust region."""
    rng = np.random.default_rng(dim * 17 + full_degree * 3 + 1)
    p = _random_real_poly(dim, full_degree, rng, scale=0.5, dtype=dtype)
    radius = 0.1
    tr = Interval(jnp.full((dim,), -radius, dtype=dtype), jnp.full((dim,), radius, dtype=dtype))
    pr = ipoly.enclose_in_trust_region(p, tr, max_degree=0)

    # Layout: zero real coeffs, exactly one interval coeff.
    assert pr.num_real_coeffs == 0, (
        f"max_degree=0 should have no real coeffs; got {pr.num_real_coeffs}"
    )
    assert pr.num_interval_coeffs == 1, (
        f"max_degree=0 should have exactly one interval coeff; got {pr.num_interval_coeffs}"
    )
    assert pr.dtype == dtype, f"dtype not preserved: got {pr.dtype}, expected {dtype}"

    # A narrowing cast must preserve containment of the pre-cast interval.
    raw = ipoly.eval(p, tr)
    assert isinstance(raw, Interval)
    assert np.all(np.asarray(pr.interval_coeffs.lower[0]) <= np.asarray(raw.lower))
    assert np.all(np.asarray(pr.interval_coeffs.upper[0]) >= np.asarray(raw.upper))

    # Soundness bracket: the single interval coeff must enclose p(x)
    # for all x in trust region. n_ulp scaled by accumulation depth
    # (degree multiplications + summation across all coeffs).
    lo = float(np.asarray(pr.interval_coeffs.lower).flatten()[0])
    hi = float(np.asarray(pr.interval_coeffs.upper).flatten()[0])
    samples = _sample_box(-radius, radius, 256, rng, dim)
    n_ulp = _num_coeffs(dim, full_degree) * 4 + 8
    eps = np.finfo(_np_dtype_for(dtype)).eps
    for x in samples:
        truth = _eval_truth_real(p, x)
        tol = n_ulp * eps * max(abs(truth), 1.0)
        assert lo - tol <= truth <= hi + tol, (
            f"dim={dim}, full_deg={full_degree}, dtype={dtype}: "
            f"interval [{lo:.6e}, {hi:.6e}] doesn't enclose truth "
            f"{truth:.6e} at x={x}"
        )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree,max_degree",
    [
        # input degree strictly below max_degree → early-return is-poly branch.
        (1, 1, 2),
        (1, 2, 3),
        (2, 1, 2),
        (3, 2, 3),
        # equal degree (boundary of `<=` predicate) — also early returns.
        (1, 2, 2),
        (2, 2, 2),
        # degree=3 axis coverage (still satisfies orig_degree <= max_degree).
        (2, 3, 3),
    ],
)
def test_enclose_in_trust_region_no_op_when_below_max_degree(
    dim,
    degree,
    max_degree,
    dtype,
):
    """Production lines 395-396: `if orig_degree <= max_degree: return poly`.
    No truncation needed, so the function returns its input unchanged.
    Verify by comparing real_coeffs and interval_coeffs to the input MIP
    structurally (sympy comparison would also work but identity-of-
    coefficients is the precise contract — the production literally
    `return poly`s)."""
    rng = np.random.default_rng(dim * 19 + degree * 5 + max_degree)
    p = _random_real_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    radius = 0.1
    tr = Interval(jnp.full((dim,), -radius, dtype=dtype), jnp.full((dim,), radius, dtype=dtype))
    pr = ipoly.enclose_in_trust_region(p, tr, max_degree=max_degree)

    # Exact pass-through: real coeffs and interval coeffs must equal input.
    assert pr.num_real_coeffs == p.num_real_coeffs
    assert pr.num_interval_coeffs == p.num_interval_coeffs
    assert pr.dtype == dtype
    assert_close(
        pr.real_coeffs,
        np.asarray(p.real_coeffs),
        n_ulp=0,
        abs_floor=np.finfo(_np_dtype_for(dtype)).tiny,
    )
    if p.num_interval_coeffs > 0:
        assert_close(
            pr.interval_coeffs.lower,
            np.asarray(p.interval_coeffs.lower),
            n_ulp=0,
            abs_floor=np.finfo(_np_dtype_for(dtype)).tiny,
        )
        assert_close(
            pr.interval_coeffs.upper,
            np.asarray(p.interval_coeffs.upper),
            n_ulp=0,
            abs_floor=np.finfo(_np_dtype_for(dtype)).tiny,
        )


# Polynomial multiplication coefficient routing.


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (3, 1),
    ],
)
def test_multiply_interval_polynomials_real_only_structural(
    dim,
    degree,
    dtype,
):
    """Product coefficients match SymPy's expansion in every monomial slot."""
    rng = np.random.default_rng(dim * 41 + degree)
    pa = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pb = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pr = ipoly.multiply_interval_polynomials(pa, pb)
    expr_a, _ = _mip_to_sympy(pa, dim)
    expr_b, _ = _mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a * expr_b)
    n_ulp = _num_coeffs(dim, degree * 2) * 4 + 8
    _assert_mip_equals_sympy(
        pr,
        expected,
        dim,
        expected_degree=degree * 2,
        n_ulp=n_ulp,
        dtype=dtype,
        msg=f"multiply[dim={dim}, degree={degree}, dtype={dtype}]: ",
    )


def test_multiply_interval_polynomials_broadcasts_empty_blocks():
    """A constant times a data-shaped polynomial keeps the broadcast data shape,
    also in coefficient blocks that are empty (Warp checks them at the FFI)."""
    empty = jnp.zeros((0,), jnp.float32)
    constant = MixedIntervalPolynomial(
        real_coeffs=jnp.asarray([2.0], jnp.float32), interval_coeffs=Interval(empty, empty), dim=1
    )
    data = jnp.zeros((0, 4, 3), jnp.float32)
    field = MixedIntervalPolynomial(
        real_coeffs=jnp.ones((2, 4, 3), jnp.float32), interval_coeffs=Interval(data, data), dim=1
    )
    for a, b in ((constant, field), (field, constant)):
        product = ipoly.multiply_interval_polynomials(a, b)
        assert product.real_coeffs.shape[1:] == (4, 3)
        assert product.interval_coeffs.shape[1:] == (4, 3)


def test_multiply_interval_polynomials_routes_coefficients_to_product_slots():
    """Regression for pair-to-output-slot routing in polynomial products."""
    real_a = jnp.asarray([[1.0], [2.0]], jnp.float32)
    real_b = jnp.asarray([[3.0], [-1.0]], jnp.float32)
    empty = jnp.asarray(np.empty((0, 1)), jnp.float32)
    pa = MixedIntervalPolynomial(
        real_coeffs=real_a, interval_coeffs=Interval(empty, empty), dim=1
    )
    pb = MixedIntervalPolynomial(
        real_coeffs=real_b, interval_coeffs=Interval(empty, empty), dim=1
    )

    product = ipoly.multiply_interval_polynomials(pa, pb)
    assert_close(
        np.asarray(product.real_coeffs).reshape(-1),
        np.asarray([3.0, 5.0, -2.0], dtype=np.float32),
        n_ulp=1,
        dtype=np.float32,
    )
    assert product.num_interval_coeffs == 0
    value = ipoly.eval(product, jnp.asarray([0.5], dtype=jnp.float32))
    exact = np.asarray([5.0], dtype=np.float32)
    np.testing.assert_array_equal(np.asarray(value).reshape(-1), exact)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree_a,degree_b",
    [(1, 1, 2), (1, 2, 1), (2, 1, 2), (2, 2, 1)],
)
def test_arbitrary_bilinear_unequal_degree_all_real_interval_splits(dim, degree_a, degree_b, dtype):
    """Exhaust every real/interval split for unequal-degree operands."""
    from jnp_bounds import interval_arithmetic

    np_dtype = _np_dtype_for(dtype)
    num_a = _num_coeffs(dim, degree_a)
    num_b = _num_coeffs(dim, degree_b)
    num_result = _num_coeffs(dim, degree_a + degree_b)
    coeffs_a = np.arange(1, num_a + 1, dtype=np_dtype)
    coeffs_a[1::2] *= -1
    coeffs_b = np.arange(2, num_b + 2, dtype=np_dtype)
    coeffs_b[::2] *= -1

    exponents_a = np.asarray(dim_degree_to_exponents_cache.np[(dim, degree_a)][0])
    exponents_b = np.asarray(dim_degree_to_exponents_cache.np[(dim, degree_b)][0])
    result_exponents = np.asarray(dim_degree_to_exponents_cache.np[(dim, degree_a + degree_b)][0])
    result_slot = {
        tuple(exponent.tolist()): index for index, exponent in enumerate(result_exponents)
    }
    expected = np.zeros(num_result, dtype=np_dtype)
    for index_a, coeff_a in enumerate(coeffs_a):
        for index_b, coeff_b in enumerate(coeffs_b):
            exponent = tuple((exponents_a[index_a] + exponents_b[index_b]).tolist())
            expected[result_slot[exponent]] += coeff_a * coeff_b

    def make_poly(coeffs, num_real):
        values = jnp.asarray(coeffs[:, None], dtype=dtype)
        return MixedIntervalPolynomial(
            real_coeffs=values[:num_real],
            interval_coeffs=Interval(values[num_real:], values[num_real:]),
            dim=dim,
        )

    for num_real_a in range(num_a + 1):
        for num_real_b in range(num_b + 1):
            product = ipoly.arbitrary_bilinear(
                make_poly(coeffs_a, num_real_a),
                make_poly(coeffs_b, num_real_b),
                bilinear_form=interval_arithmetic.multiply,
                output_data_shape=(1,),
            )
            if num_real_a == num_a and num_real_b == num_b:
                expected_num_real = num_result
            elif num_real_a == num_a:
                expected_num_real = num_real_b
            elif num_real_b == num_b:
                expected_num_real = num_real_a
            else:
                expected_num_real = min(num_real_a, num_real_b)
            case = (
                f"dim={dim}, degrees=({degree_a},{degree_b}), "
                f"real_splits=({num_real_a}/{num_a},{num_real_b}/{num_b})"
            )
            assert product.num_real_coeffs == expected_num_real, case
            assert product.num_coeffs == num_result and product.data_shape == (1,), case
            assert_close(
                np.asarray(product.real_coeffs).reshape(-1),
                expected[:expected_num_real],
                n_ulp=1,
                dtype=np_dtype,
                msg=f"{case}: fixed coefficients: ",
            )
            # Directed arithmetic can widen point inputs. Interval slots must
            # contain the exact integer convolution, without any tolerance.
            lower, upper = (
                np.asarray(x).reshape(-1) for x in ia.endpoints(product.interval_coeffs)
            )
            assert np.all(lower <= expected[expected_num_real:]), case
            assert np.all(expected[expected_num_real:] <= upper), case


# ─── 9. add_real_coeffs_only (real fast-path) ────────────────────────


@pytest.mark.parametrize(
    "dim,degree_a,degree_b",
    [
        (1, 2, 2),
        (1, 3, 2),
        (1, 2, 3),
        (2, 2, 2),
        (2, 1, 2),
        (3, 2, 1),
    ],
)
def test_add_real_coeffs_only_structural(dim, degree_a, degree_b):
    """add_real_coeffs_only(pa, pb): real-only fast path.

    Equal-degree branch: elementwise add. Different-degree branch:
    lower-degree coeffs land in higher-degree's first slots. Result
    equals sympy's `expand(pa + pb)` per monomial."""
    rng = np.random.default_rng(dim * 11 + degree_a * 5 + degree_b)
    pa = _random_real_poly(dim, degree_a, rng)
    pb = _random_real_poly(dim, degree_b, rng)
    pr = ipoly.add_real_coeffs_only(pa, pb)
    expr_a, _ = _mip_to_sympy(pa, dim)
    expr_b, _ = _mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a + expr_b)
    expected_degree = max(degree_a, degree_b)
    _assert_mip_equals_sympy(
        pr,
        expected,
        dim,
        expected_degree=expected_degree,
        n_ulp=4,
        msg=f"add_real_coeffs_only[dim={dim}, deg_a={degree_a}, deg_b={degree_b}]: ",
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_point_add_preserves_coefficient_major_tail(dtype, dim):
    """Bias only updates c0; other coefficient planes are forwarded untouched."""
    shape = (5, 7)
    real = jnp.arange((dim + 1) * 35, dtype=dtype).reshape(dim + 1, *shape) / 8
    real = real.at[1, 0, 0].set(dtype(-0.0))
    lower = jnp.full((dim * (dim + 1) // 2, *shape), -0.5, dtype)
    upper = lower + dtype(0.25)
    poly = MixedIntervalPolynomial(real, Interval(lower, upper), dim=dim)
    bias = jnp.arange(7, dtype=dtype)[None] / 4
    empty = jnp.empty((0, 7), dtype)
    point = MixedIntervalPolynomial(bias, Interval(empty, empty), dim=dim)

    def add(p, b):
        return ipoly.add.__wrapped__(p, b)

    for lhs, rhs in ((poly, point), (point, poly)):
        result = jax.jit(add)(lhs, rhs)
        np.testing.assert_array_equal(result.real_coeffs[0], real[0] + bias[0])
        np.testing.assert_array_equal(result.real_coeffs[1:], real[1:])
        np.testing.assert_array_equal(np.signbit(result.real_coeffs[1:]), np.signbit(real[1:]))
        np.testing.assert_array_equal(result.interval_coeffs.lower, lower)
        np.testing.assert_array_equal(result.interval_coeffs.upper, upper)
        program = jax.make_jaxpr(add)(lhs, rhs).jaxpr
        assert not any(eq.primitive.name.startswith("scatter") for eq in program.eqns)


def test_add_real_coeffs_only_returns_empty_interval_block():
    """Output's interval_coeffs slot must be empty — fast path is
    real-only by contract."""
    rng = np.random.default_rng(7)
    pa = _random_real_poly(2, 2, rng)
    pb = _random_real_poly(2, 2, rng)
    pr = ipoly.add_real_coeffs_only(pa, pb)
    assert pr.num_interval_coeffs == 0


# ─── 10. scalar_multiply_nonzero_coeffs ──────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree,non_zero_degree,scalar,kind,seed",
    [
        # Fixed coefficients.
        (1, 1, 0, 2.0, "real", 226),
        (1, 3, 0, 2.5, "real", 290),
        (1, 3, 1, -2.5, "real", 293),
        (1, 2, 0, 3.0, "real", 333),
        (2, 2, 0, -1.5, "real", 202),
        (2, 2, 1, 2.0, "real", 255),
        (3, 2, 0, -1.0, "real", 171),
        # Degenerate interval polynomial.
        (1, 1, 0, 2.5, "interval_poly", 380),
        (1, 2, 0, 2.5, "interval_poly", 397),
        (1, 2, 1, -1.5, "interval_poly", 302),
        (1, 3, 0, 2.0, "interval_poly", 364),
        (2, 2, 0, 3.0, "interval_poly", 560),
        (3, 2, 0, 3.0, "interval_poly", 673),
        # Degenerate interval scalar.
        (1, 1, 0, 2.5, "interval_scalar", 396),
        (1, 2, 0, 2.5, "interval_scalar", 415),
        (1, 2, 1, -1.5, "interval_scalar", 322),
        (1, 3, 0, 2.0, "interval_scalar", 384),
        (2, 2, 0, 3.0, "interval_scalar", 592),
        (3, 2, 0, 3.0, "interval_scalar", 719),
        # Both operands carry degenerate intervals.
        (1, 1, 0, 2.5, "interval_both", 410),
        (1, 2, 0, 2.5, "interval_both", 433),
        (1, 2, 1, -1.5, "interval_both", 340),
        (1, 3, 0, 2.0, "interval_both", 406),
        (2, 2, 0, 3.0, "interval_both", 620),
        (3, 2, 0, 3.0, "interval_both", 757),
    ],
)
def test_scalar_multiply_nonzero_coeffs_structural(
    dim, degree, non_zero_degree, scalar, kind, seed, dtype
):
    """Independent SymPy coefficients across fixed/degenerate interval paths."""
    rng = np.random.default_rng(seed)
    factory = (
        _degenerate_mixed_poly if kind in ("interval_poly", "interval_both") else _random_real_poly
    )
    p = factory(dim, degree, rng, scale=0.5, dtype=dtype)
    real = np.asarray(p.real_coeffs).copy()
    real[_exponents(dim, degree)[: p.num_real_coeffs].sum(axis=1) <= non_zero_degree] = 0
    p = MixedIntervalPolynomial(jnp.asarray(real, dtype), p.interval_coeffs, dim=dim)
    value = jnp.asarray(scalar, dtype)
    factor = Interval(value, value) if kind in ("interval_scalar", "interval_both") else value
    result = ipoly.scalar_multiply_nonzero_coeffs(p, factor, non_zero_degree=non_zero_degree)
    expr, _ = _mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(
        result,
        expected,
        dim,
        expected_degree=degree,
        n_ulp=4,
        dtype=dtype,
        msg=f"scalar_multiply_nonzero_coeffs[{kind}, dim={dim}, degree={degree}, scalar={scalar}, dtype={dtype}]: ",
    )


def test_scalar_multiply_nonzero_coeffs_negative_falls_through():
    """non_zero_degree<0 must dispatch to plain `scalar_multiply` —
    every coeff multiplied, including the constant term."""
    rng = np.random.default_rng(101)
    p = _random_real_poly(1, 2, rng)  # all coeffs nonzero
    pr_optim = ipoly.scalar_multiply_nonzero_coeffs(
        p, jnp.asarray(2.0, jnp.float32), non_zero_degree=-1
    )
    pr_plain = ipoly.scalar_multiply(p, jnp.asarray(2.0, jnp.float32))
    assert_close(pr_optim.real_coeffs, np.asarray(pr_plain.real_coeffs), n_ulp=1)


def test_scalar_multiply_nonzero_coeffs_above_degree_raises():
    """non_zero_degree > polynomial degree is a caller error."""
    rng = np.random.default_rng(202)
    p = _random_real_poly(1, 2, rng)
    with pytest.raises(ValueError, match="non_zero_degree"):
        ipoly.scalar_multiply_nonzero_coeffs(p, jnp.asarray(2.0, jnp.float32), non_zero_degree=5)


def test_scalar_multiply_nonzero_coeffs_skips_low_degree():
    """Coeffs below `non_zero_degree` must NOT be touched. Set them to
    a sentinel value and confirm they pass through unchanged (function
    assumes-zero, but does not enforce — should not multiply them)."""
    n = _num_coeffs(1, 2)  # = 3
    real = np.array([[7.0], [9.0], [11.0]], np.float32)  # constant=7, x=9, x²=11
    empty = jnp.asarray(np.empty((0, 1)), jnp.float32)
    p = MixedIntervalPolynomial(
        real_coeffs=jnp.asarray(real, jnp.float32),
        interval_coeffs=Interval(empty, empty),
        dim=1,
    )
    # non_zero_degree=0 means coeff at total_deg=0 (constant) is "assumed
    # zero" → skipped. Constant must remain 7.0; x and x² must scale by 3.
    pr = ipoly.scalar_multiply_nonzero_coeffs(p, jnp.asarray(3.0, jnp.float32), non_zero_degree=0)
    actual = np.asarray(pr.real_coeffs).flatten()
    assert_close(actual, np.array([7.0, 27.0, 33.0], np.float32), n_ulp=1)


# ─── 11. arbitrary_bilinear (mixed-poly variant) ─────────────────────


@pytest.mark.parametrize(
    "dim,deg_a,deg_b",
    [
        (1, 1, 1),
        (2, 2, 2),
        (3, 1, 1),
    ],
)
def test_arbitrary_bilinear_result_degree_is_sum(dim, deg_a, deg_b):
    """Result coefficient count matches the sum of the operand degrees."""
    rng = np.random.default_rng(dim * 17 + deg_a * 5 + deg_b)
    pa = _random_real_poly(dim, deg_a, rng)
    pb = _random_real_poly(dim, deg_b, rng)
    pr = ipoly.arbitrary_bilinear(pa, pb, lambda x, y: x * y, output_data_shape=pa.data_shape)
    assert pr.num_coeffs == _num_coeffs(dim, deg_a + deg_b)


def test_arbitrary_bilinear_dtype_preserved():
    """Result dtype matches input poly dtype."""
    rng = np.random.default_rng(909)
    pa = _random_real_poly(1, 2, rng, dtype=jnp.float32)
    pb = _random_real_poly(1, 2, rng, dtype=jnp.float32)
    pr = ipoly.arbitrary_bilinear(pa, pb, lambda x, y: x * y, output_data_shape=pa.data_shape)
    assert pr.real_coeffs.dtype == jnp.float32
    assert pr.interval_coeffs.lower.dtype == jnp.float32


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (3, 1),
    ],
)
def test_arbitrary_bilinear_real_only_structural(dim, degree, dtype):
    """Fixed inputs yield fixed product coefficients matching independent SymPy algebra."""
    rng = np.random.default_rng(dim * 53 + degree * 11)
    pa = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pb = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pr = ipoly.arbitrary_bilinear(
        pa, pb, bilinear_form=lambda x, y: x * y, output_data_shape=pa.data_shape
    )
    expr_a, _ = _mip_to_sympy(pa, dim)
    expr_b, _ = _mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a * expr_b)
    n_ulp = _num_coeffs(dim, degree * 2) * 4 + 8
    _assert_mip_equals_sympy(
        pr,
        expected,
        dim,
        expected_degree=degree * 2,
        n_ulp=n_ulp,
        dtype=dtype,
        msg=f"arbitrary_bilinear[dim={dim}, degree={degree}, dtype={dtype}]: ",
    )


# ─── 12. interval-branch structural (degenerate intervals) ──────────
#
# Strategy: feed degenerate (lo == hi) interval coefficients through
# ops that have separate real-vs-interval code paths. The interval
# branch must produce results structurally equal to the pure-real
# computation, modulo the MIP layout split between real_coeffs and
# (still-degenerate) interval_coeffs slots.


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 2),
        (3, 2),
    ],
)
def test_add_with_degenerate_interval_coeffs_structural(dim, degree, dtype):
    """add(pa, pb) where both inputs carry degenerate interval coeffs.
    Routes through the interval-branch (line 80+); result must equal
    sympy's `expand(pa + pb)` per monomial slot."""
    rng = np.random.default_rng(dim * 71 + degree * 13)
    pa = _degenerate_mixed_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    pb = _degenerate_mixed_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    pr = ipoly.add(pa, pb)
    expr_a, _ = _mip_to_sympy(pa, dim)
    expr_b, _ = _mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a + expr_b)
    _assert_mip_equals_sympy(
        pr,
        expected,
        dim,
        expected_degree=degree,
        n_ulp=4,
        dtype=dtype,
        msg=f"add[degen-intv, dim={dim}, degree={degree}, dtype={dtype}]: ",
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,deg_a,deg_b",
    [
        (1, 3, 2),
        (1, 2, 3),
        (2, 3, 2),
        (3, 3, 2),
    ],
)
def test_add_with_degenerate_interval_coeffs_unequal_degree_structural(
    dim,
    deg_a,
    deg_b,
    dtype,
):
    """Different-degree add routes interval coefficients to the interval block.

    Lower-degree coefficients sum into the higher-degree polynomial's first
    slots and the remaining higher-degree slots pass through unchanged.
    """
    rng = np.random.default_rng(dim * 79 + deg_a * 17 + deg_b)
    pa = _degenerate_mixed_poly(dim, deg_a, rng, scale=0.5, dtype=dtype)
    pb = _degenerate_mixed_poly(dim, deg_b, rng, scale=0.5, dtype=dtype)
    pr = ipoly.add(pa, pb)
    expr_a, _ = _mip_to_sympy(pa, dim)
    expr_b, _ = _mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a + expr_b)
    expected_degree = max(deg_a, deg_b)
    _assert_mip_equals_sympy(
        pr,
        expected,
        dim,
        expected_degree=expected_degree,
        n_ulp=4,
        dtype=dtype,
        msg=f"add[degen-intv, dim={dim}, deg_a={deg_a}, deg_b={deg_b}, dtype={dtype}]: ",
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree_a,degree_b",
    [(1, 1, 2), (1, 2, 1), (2, 1, 2), (2, 2, 1), (1, 2, 2), (2, 1, 1)],
)
def test_add_exhaustive_real_interval_splits(dim, degree_a, degree_b, dtype):
    """Broadcast scalar/vector coefficients for every split against an endpoint oracle."""
    np_dtype = _np_dtype_for(dtype)
    num_a = _num_coeffs(dim, degree_a)
    num_b = _num_coeffs(dim, degree_b)
    num_out = max(num_a, num_b)
    center_a = np.linspace(-1.25, 0.75, num_a, dtype=np_dtype)
    center_b = np.linspace(0.875, -0.625, num_b, dtype=np_dtype)
    width_a = np.linspace(0.125, 0.375, num_a, dtype=np_dtype)
    width_b = np.linspace(0.25, 0.5, num_b, dtype=np_dtype)
    center_b = np.stack((center_b, center_b + 0.25), axis=-1)
    width_b = np.stack((width_b, width_b / 2), axis=-1)

    def make_poly(center, width, num_real):
        real = jnp.asarray(center[:num_real], dtype=dtype)
        lower = jnp.asarray((center - width)[num_real:], dtype=dtype)
        upper = jnp.asarray((center + width)[num_real:], dtype=dtype)
        return MixedIntervalPolynomial(
            real_coeffs=real,
            interval_coeffs=Interval(lower, upper),
            dim=dim,
        )

    def padded_bounds(center, width, num_real):
        lower = center.copy()
        upper = center.copy()
        lower[num_real:] -= width[num_real:]
        upper[num_real:] += width[num_real:]
        padding = ((0, num_out - center.shape[0]),) + ((0, 0),) * (center.ndim - 1)
        return np.pad(lower, padding), np.pad(upper, padding)

    for num_real_a in range(num_a + 1):
        for num_real_b in range(num_b + 1):
            poly_a = make_poly(center_a, width_a, num_real_a)
            poly_b = make_poly(center_b, width_b, num_real_b)
            result = ipoly.add(poly_a, poly_b)

            if degree_a > degree_b:
                higher_num_real, lower_num_real = num_real_a, num_real_b
                lower_is_all_real = num_real_b == num_b
            else:
                higher_num_real, lower_num_real = num_real_b, num_real_a
                lower_is_all_real = num_real_a == num_a
            expected_num_real = (
                higher_num_real
                if lower_is_all_real and degree_a != degree_b
                else min(higher_num_real, lower_num_real)
            )

            a_lower, a_upper = padded_bounds(center_a, width_a, num_real_a)
            b_lower, b_upper = padded_bounds(center_b, width_b, num_real_b)
            expected_lower = a_lower[:, None] + b_lower
            expected_upper = a_upper[:, None] + b_upper
            case = (
                f"dim={dim}, degrees=({degree_a},{degree_b}), "
                f"real_splits=({num_real_a}/{num_a},{num_real_b}/{num_b})"
            )
            assert result.num_real_coeffs == expected_num_real, case
            assert_close(
                np.asarray(result.real_coeffs),
                expected_lower[:expected_num_real],
                n_ulp=1,
                dtype=np_dtype,
                msg=f"{case}: real: ",
            )
            assert_close(
                np.asarray(result.interval_coeffs.lower),
                expected_lower[expected_num_real:],
                n_ulp=1,
                dtype=np_dtype,
                msg=f"{case}: lower: ",
            )
            assert_close(
                np.asarray(result.interval_coeffs.upper),
                expected_upper[expected_num_real:],
                n_ulp=1,
                dtype=np_dtype,
                msg=f"{case}: upper: ",
            )


# ─── 14. pytree round-trip (interval coeffs + basis tag) ─────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 2),
        (3, 2),
    ],
)
def test_pytree_roundtrip_interval_coeffs(dim, degree, dtype):
    """Pytree flatten/unflatten preserves real coeffs, interval coeffs,
    AND the basis tag for a MIP with degree-N interval coeffs."""
    import jax

    rng = np.random.default_rng(dim * 53 + degree)
    p = _random_mixed_poly(dim, degree, rng, intv_radius=0.05, dtype=dtype)
    flat, treedef = jax.tree_util.tree_flatten(p)
    p2 = jax.tree_util.tree_unflatten(treedef, flat)
    assert p2.basis == p.basis
    assert p2.dim == p.dim == dim and p2.degree == degree
    assert len(flat) == 3
    np_dtype = _np_dtype_for(dtype)
    assert_close(
        p2.real_coeffs,
        np.asarray(p.real_coeffs),
        n_ulp=0,
        dtype=dtype,
        abs_floor=np.finfo(np_dtype).tiny,
    )
    assert_close(
        p2.interval_coeffs.lower,
        np.asarray(p.interval_coeffs.lower),
        n_ulp=0,
        dtype=dtype,
        abs_floor=np.finfo(np_dtype).tiny,
    )
    assert_close(
        p2.interval_coeffs.upper,
        np.asarray(p.interval_coeffs.upper),
        n_ulp=0,
        dtype=dtype,
        abs_floor=np.finfo(np_dtype).tiny,
    )


# ─── 15. coverage gap plugs (audit-driven) ──────────────────────────


def _arbitrary_split_mip(dim, degree, n_real_override, rng, dtype=jnp.float32, scale=0.5):
    """MIP at (dim, degree) with caller-chosen real/intv split.

    Useful for hitting the equal-degree, unequal-(num_real, num_intv)
    branch of `add` (prod lines 85-94), which `_degenerate_mixed_poly`
    cannot exercise (it picks the canonical split based on degree)."""
    n_total = _num_coeffs(dim, degree)
    if not (0 <= n_real_override <= n_total):
        raise ValueError(f"n_real_override {n_real_override} not in [0, {n_total}]")
    n_intv = n_total - n_real_override
    vals = rng.normal(size=(n_total, 1)).astype(np.float32) * scale
    real = jnp.asarray(vals[:n_real_override], dtype)
    if n_intv == 0:
        empty = jnp.asarray(np.empty((0, 1)), dtype)
        intv = Interval(empty, empty)
    else:
        intv_vals = jnp.asarray(vals[n_real_override:], dtype)
        intv = Interval(intv_vals, intv_vals)
    return MixedIntervalPolynomial(real_coeffs=real, interval_coeffs=intv, dim=dim)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree,n_real_a,n_real_b",
    [
        # Equal-degree, but asymmetric real/intv split → routes through
        # prod lines 85-94. Both _a > _b and _b > _a branches.
        (1, 1, 1, 0),  # dim=1 deg=1 has 2 coeffs; degree=1 axis coverage
        (1, 1, 0, 1),
        (1, 2, 2, 0),  # dim=1 deg=2 has 3 coeffs; pa has 2 real, pb has 0 real
        (1, 2, 0, 2),  # mirror
        (1, 3, 3, 1),  # degree=3 axis coverage
        (1, 3, 1, 3),
        (2, 2, 3, 1),  # dim=2 deg=2 has 6 coeffs (3 deg<2 + 3 deg=2)
        (2, 2, 1, 3),
        (3, 2, 4, 1),  # dim=3 deg=2 has 10 coeffs
    ],
)
def test_add_equal_degree_asymmetric_split_structural(
    dim,
    degree,
    n_real_a,
    n_real_b,
    dtype,
):
    """add(pa, pb) with degree_a == degree_b but num_real_coeffs differ.
    Production lines 85-94: the side with extra real coeffs has them
    re-flowed into the interval block before the interval-arithmetic
    add. Result must equal sympy's `expand(pa + pb)` per monomial."""
    rng = np.random.default_rng(dim * 211 + degree * 41 + n_real_a * 7 + n_real_b)
    pa = _arbitrary_split_mip(dim, degree, n_real_a, rng, dtype=dtype, scale=0.5)
    pb = _arbitrary_split_mip(dim, degree, n_real_b, rng, dtype=dtype, scale=0.5)
    pr = ipoly.add(pa, pb)
    expr_a, _ = _mip_to_sympy(pa, dim)
    expr_b, _ = _mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a + expr_b)
    _assert_mip_equals_sympy(
        pr,
        expected,
        dim,
        expected_degree=degree,
        n_ulp=8,
        dtype=dtype,
        msg=f"add[asymmetric-split, dim={dim}, deg={degree}, "
        f"n_real_a={n_real_a}, n_real_b={n_real_b}, dtype={dtype}]: ",
    )


@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 2),
        (3, 2),
    ],
)
def test_eval_with_interval_input_brackets_corners(dim, degree):
    """`eval(p, x)` with x an Interval (not a real array). Production
    line 25-36: every monomial term routes through interval power +
    interval prod + interval multiply/add, regardless of coeff type.
    The output interval must enclose p(x*) for every x* in the input
    interval box (sampled). Pattern C: bracket-sample.

    Real-only p ensures sympy ground truth is exact; the interval x
    forces every internal op to use interval semantics."""
    rng = np.random.default_rng(dim * 311 + degree)
    p = _random_real_poly(dim, degree, rng, scale=0.5)
    expr, syms = _mip_to_sympy(p, dim)
    # Input interval box in [-0.3, 0.2]^dim.
    lo = jnp.asarray(np.full(dim, -0.3), jnp.float32)
    hi = jnp.asarray(np.full(dim, 0.2), jnp.float32)
    x_intv = Interval(lo, hi)
    out = ipoly.eval(p, x_intv)
    out_lo = float(np.asarray(out.lower).flatten()[0])
    out_hi = float(np.asarray(out.upper).flatten()[0])
    samples = _sample_box(-0.3, 0.2, 256, rng, dim)
    n_ulp = _num_coeffs(dim, degree) * 8 + 16
    eps = np.finfo(np.float32).eps
    for x in samples:
        truth = float(expr.subs({s: float(xi) for s, xi in zip(syms, x)}))
        tol = n_ulp * eps * max(abs(truth), 1.0)
        assert out_lo - tol <= truth <= out_hi + tol, (
            f"dim={dim}, degree={degree}: eval-with-interval-x "
            f"[{out_lo:.6e}, {out_hi:.6e}] doesn't enclose truth "
            f"{truth:.6e} at x={x}"
        )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,full_degree,max_degree,num_real,representation",
    [
        (dim, full, kept, None, Interval)
        for dim, full, kept in [(1, 3, 1), (1, 3, 2), (2, 2, 1), (2, 3, 1), (3, 2, 1), (3, 3, 1)]
    ]
    + [
        (1, 3, 2, n, representation)
        for n in range(4)
        for representation in (Interval, MidpointRadius)
    ],
)
def test_enclose_in_trust_region_with_interval_coeffs_validity(
    dim,
    full_degree,
    max_degree,
    num_real,
    representation,
    dtype,
):
    """Reduction keeps lower-degree interval slots and encloses the stored polynomial."""
    rng = np.random.default_rng(dim * 401 + full_degree * 17 + max_degree)
    if num_real is None:
        p = _degenerate_mixed_poly(dim, full_degree, rng, scale=0.5, dtype=dtype)
        low, high = -0.1, 0.1
        samples = _sample_box(low, high, 64, rng, dim)
    else:
        # Short fixed prefixes previously let a negative tail slice overwrite
        # the linear coefficient and return the wrong polynomial degree.
        coeffs = jnp.arange(1, 5, dtype=dtype)[:, None]
        p = MixedIntervalPolynomial(
            coeffs[:num_real], ia.from_point(coeffs[num_real:], like=representation), dim=dim
        )
        low, high = 0.0, 0.25
        samples = np.linspace(low, high, 9)[:, None]
    tr = ia.from_endpoints(
        jnp.full((dim,), low, dtype), jnp.full((dim,), high, dtype), like=representation
    )
    pr = ipoly.enclose_in_trust_region(p, tr, max_degree=max_degree)
    assert pr.degree == max_degree
    if num_real is not None:
        assert pr.num_real_coeffs == min(num_real, 2)
        for endpoint in ia.endpoints(pr.interval_coeffs):
            retained = jnp.concatenate((pr.real_coeffs, endpoint))[:2]
            np.testing.assert_array_equal(retained, coeffs[:2])
    bound_los, bound_his = _eval_bounds_at(pr, samples, dtype=dtype)
    n_ulp = _num_coeffs(dim, full_degree) * 8 + 16
    eps = np.finfo(_np_dtype_for(dtype)).eps
    for x, bound_lo, bound_hi in zip(samples, bound_los, bound_his, strict=True):
        truth = _eval_truth_at_corner(p, x, "midpoint")
        # Dyadic regression inputs require exact containment; retain the
        # original accumulation tolerance for the randomized cases.
        tol = 0 if num_real is not None else n_ulp * eps * max(abs(truth), 1.0)
        assert bound_lo - tol <= truth <= bound_hi + tol, (
            f"dim={dim}, full_deg={full_degree}, max_deg={max_degree}, dtype={dtype}: "
            f"enclosure [{bound_lo:.6e}, {bound_hi:.6e}] misses truth {truth:.6e} at x={x}"
        )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (3, 1),
    ],
)
def test_arbitrary_bilinear_asymmetric_intv_structural(dim, degree, dtype):
    """`arbitrary_bilinear(pa, pb, interval_arithmetic.multiply)` with
    pa real-only and pb carrying degenerate interval coeffs.

    Production lines 280-283 (`elif poly_a.num_interval_coeffs == 0:`)
    select a different `min_num_real_coeffs` than the symmetric case
    — exercise this branch and confirm structural equality with sympy.

    Uses interval_arithmetic.multiply as the bilinear form so it
    dispatches uniformly across real/Interval operand types."""
    from jnp_bounds import interval_arithmetic

    rng = np.random.default_rng(dim * 233 + degree * 13)
    pa = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pb = _degenerate_mixed_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pr = ipoly.arbitrary_bilinear(
        pa, pb, bilinear_form=interval_arithmetic.multiply, output_data_shape=pa.data_shape
    )
    expr_a, _ = _mip_to_sympy(pa, dim)
    expr_b, _ = _mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a * expr_b)
    n_ulp = _num_coeffs(dim, degree * 2) * 8 + 16
    _assert_mip_equals_sympy(
        pr,
        expected,
        dim,
        expected_degree=degree * 2,
        n_ulp=n_ulp,
        dtype=dtype,
        msg=f"arbitrary_bilinear[asym-intv, dim={dim}, degree={degree}, dtype={dtype}]: ",
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree,shape_extra",
    [
        # Non-singleton output_data_shape: each coeff carries a vector.
        # This exercises the `output_data_shape` parameter (prod line 264)
        # and the stack/zero-allocation lines 318/328/332/348.
        (1, 2, (3,)),
        (1, 3, (2,)),  # degree=3 axis coverage
        (2, 1, (4,)),
        (3, 1, (2,)),  # dim=3 axis coverage
    ],
)
def test_arbitrary_bilinear_nontrivial_output_shape_structural(
    dim,
    degree,
    shape_extra,
    dtype,
):
    """Per-output-cell sympy comparison: each cell of the (multi-
    component) coefficient tensor must equal the corresponding scalar
    polynomial product per monomial slot."""
    rng = np.random.default_rng(dim * 257 + degree * 19 + shape_extra[0])
    n = _num_coeffs(dim, degree)
    a_vals = rng.normal(size=(n, *shape_extra)).astype(np.float32) * 0.4
    b_vals = rng.normal(size=(n, *shape_extra)).astype(np.float32) * 0.4
    empty = jnp.asarray(np.empty((0, *shape_extra)), dtype)
    pa = MixedIntervalPolynomial(
        real_coeffs=jnp.asarray(a_vals, dtype),
        interval_coeffs=Interval(empty, empty),
        dim=dim,
    )
    pb = MixedIntervalPolynomial(
        real_coeffs=jnp.asarray(b_vals, dtype),
        interval_coeffs=Interval(empty, empty),
        dim=dim,
    )
    pr = ipoly.arbitrary_bilinear(pa, pb, lambda x, y: x * y, output_data_shape=shape_extra)
    # Per-cell sympy comparison: pick first cell, fold its scalar
    # coefficients into single-shape (n, 1) MIPs, compare structurally.
    for cell in range(shape_extra[0]):
        a_cell = a_vals[:, cell : cell + 1]
        b_cell = b_vals[:, cell : cell + 1]
        pa_cell = MixedIntervalPolynomial(
            real_coeffs=jnp.asarray(a_cell, dtype),
            interval_coeffs=Interval(
                jnp.asarray(np.empty((0, 1)), dtype),
                jnp.asarray(np.empty((0, 1)), dtype),
            ),
            dim=dim,
        )
        pb_cell = MixedIntervalPolynomial(
            real_coeffs=jnp.asarray(b_cell, dtype),
            interval_coeffs=Interval(
                jnp.asarray(np.empty((0, 1)), dtype),
                jnp.asarray(np.empty((0, 1)), dtype),
            ),
            dim=dim,
        )
        expr_a, _ = _mip_to_sympy(pa_cell, dim)
        expr_b, _ = _mip_to_sympy(pb_cell, dim)
        expected = sp.expand(expr_a * expr_b)
        # Slice this cell out of pr to compare. The MIP layout is
        # leading-coeff-axis then data_shape; cell sits at axis-1
        # position `cell`.
        real_cell = np.asarray(pr.real_coeffs)[:, cell : cell + 1]
        intv_lo_cell = np.asarray(pr.interval_coeffs.lower)[:, cell : cell + 1]
        intv_hi_cell = np.asarray(pr.interval_coeffs.upper)[:, cell : cell + 1]
        pr_cell = MixedIntervalPolynomial(
            real_coeffs=jnp.asarray(real_cell, dtype),
            interval_coeffs=Interval(
                jnp.asarray(intv_lo_cell, dtype), jnp.asarray(intv_hi_cell, dtype)
            ),
            dim=dim,
        )
        n_ulp = _num_coeffs(dim, degree * 2) * 8 + 16
        _assert_mip_equals_sympy(
            pr_cell,
            expected,
            dim,
            expected_degree=degree * 2,
            n_ulp=n_ulp,
            dtype=dtype,
            msg=f"arbitrary_bilinear[shape={shape_extra}, "
            f"cell={cell}, dim={dim}, degree={degree}, "
            f"dtype={dtype}]: ",
        )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "dim,degree,power",
    [
        # power=0 → result is constant 1. power=1 → identity.
        (1, 1, 0),
        (1, 2, 0),
        (2, 2, 0),
        (1, 1, 1),
        (1, 3, 1),
        (2, 2, 1),
        (3, 2, 0),
        (3, 2, 1),  # dim=3 axis coverage
    ],
)
def test_integer_power_edge_powers_structural(dim, degree, power, dtype):
    """Edge powers: power=0 (result is constant 1) and power=1 (result
    equals input). Structural sympy comparison."""
    rng = np.random.default_rng(dim * 281 + degree * 11 + power)
    p = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pr = ipoly.integer_power(p, power=power)
    expr, _ = _mip_to_sympy(p, dim)
    expected = sp.expand(expr**power)
    result_degree = degree * power
    n_ulp = _num_coeffs(dim, max(result_degree, 1)) * 4 + 4
    _assert_mip_equals_sympy(
        pr,
        expected,
        dim,
        expected_degree=result_degree,
        n_ulp=n_ulp,
        dtype=dtype,
        msg=f"integer_power[edge, dim={dim}, deg={degree}, k={power}, dtype={dtype}]: ",
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation_name", ["endpoints", "midpoint_radius"])
def test_line_restriction_and_polynomial_derivative(dim, degree, dtype, representation_name):
    """Check exact dyadic hulls, independently of evaluation order and rounding."""
    from fractions import Fraction

    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.types import MidpointRadius
    from tests._containment import ContainmentCheck

    representation = Interval if representation_name == "endpoints" else MidpointRadius
    exponents = [tuple(e) for e in _exponents(dim, degree)]
    fixed = sum(sum(e) < degree for e in exponents)
    lo = jnp.arange(1, len(exponents) + 1, dtype=dtype) / 8
    hi = lo + jnp.asarray(0.125, dtype)
    poly = MixedIntervalPolynomial(
        lo[:fixed], ia.from_endpoints(lo[fixed:], hi[fixed:], like=representation), dim=dim
    )
    direction = jnp.array([1.0, -0.5, 0.25][:dim], dtype)
    line = jax.jit(ipoly.restrict_to_line)(poly, direction)
    assert poly.dim == dim and line.dim == 1
    assert type(line.interval_coeffs) is representation and line.dtype == dtype
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    for t in [-0.5, 0.0, 0.5]:
        truth_lo = Fraction(0)
        truth_hi = Fraction(0)
        for i, exponent in enumerate(exponents):
            monomial = Fraction(1)
            for axis, power in enumerate(exponent):
                monomial *= Fraction(float(direction[axis]) * t) ** int(power)
            l = Fraction(float(lo[i])) * monomial
            h = Fraction(float(hi[i] if i >= fixed else lo[i])) * monomial
            truth_lo += min(l, h)
            truth_hi += max(l, h)
        for result in (ipoly.eval(poly, direction * t), ipoly.eval(line, jnp.array([t], dtype))):
            low, high = (np.asarray(x) for x in ia.endpoints(result))
            check.observe(
                np.repeat(low, 2), np.repeat(high, 2), np.array([float(truth_lo), float(truth_hi)])
            )
    for axis in range(dim):
        derivative = jax.jit(lambda p: ipoly.differentiate(p, axis=axis))(poly)
        assert derivative.dim == dim
        for beta in [tuple(e) for e in _exponents(dim, degree - 1)]:
            alpha = tuple(v + int(i == axis) for i, v in enumerate(beta))
            expected = ia.endpoints(
                ia.multiply(ipoly.coefficient(poly, alpha), jnp.asarray(alpha[axis], dtype))
            )
            actual = ia.endpoints(ipoly.coefficient(derivative, beta))
            for x, y in zip(actual, expected):
                np.testing.assert_array_equal(x, y)

    check.finish()


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("representation_name", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("interval_top", [False, True])
def test_line_restriction_columns(dtype, representation_name, paired, interval_top):
    """Shared/paired directions preserve independent exact dyadic coefficient hulls."""
    from fractions import Fraction

    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.types import MidpointRadius

    representation = Interval if representation_name == "endpoints" else MidpointRadius
    exponents = [tuple(e) for e in _exponents(3, 2)]
    fixed = 4 if interval_top else len(exponents)
    lo = (np.arange(20).reshape(10, 2) - 9) / 8
    hi = lo.copy()
    hi[fixed:] += 1 / 8
    poly = MixedIntervalPolynomial(
        jnp.asarray(lo[:fixed], dtype),
        ia.from_endpoints(
            jnp.asarray(lo[fixed:], dtype), jnp.asarray(hi[fixed:], dtype), like=representation
        ),
        dim=3,
    )
    direction = (
        np.array([[1.0, -0.25], [-0.5, 0.0], [0.0, 1.0]]) if paired else np.array([1.0, -0.5, 0.0])
    )
    line = jax.jit(ipoly.restrict_to_line)(poly, jnp.asarray(direction, dtype))
    assert poly.dim == 3 and line.dim == 1
    assert type(line.interval_coeffs) is representation
    assert line.data_shape == (2,) and line.dtype == dtype
    for order in range(3):
        lower, upper = map(np.asarray, ia.endpoints(ipoly.coefficient(line, (order,))))
        for column in range(2):
            expected_lo = expected_hi = Fraction(0)
            for i, exponent in enumerate(exponents):
                if sum(exponent) != order:
                    continue
                scale = Fraction(1)
                for axis, power in enumerate(exponent):
                    value = direction[axis, column] if paired else direction[axis]
                    scale *= Fraction(float(value)) ** int(power)
                ends = [Fraction(float(c[i, column])) * scale for c in (lo, hi)]
                expected_lo += min(ends)
                expected_hi += max(ends)
            assert float(lower[column]) <= float(expected_lo)
            assert float(upper[column]) >= float(expected_hi)


def test_polynomial_derivative_is_not_a_function_derivative_bound():
    from jnp_bounds import interval_arithmetic as ia

    # x^3 in [-1,1]*x^2, but 3*x^2 is not in [-2,2] at x=1.
    region = Interval(jnp.array([-1.0], jnp.float32), jnp.array([1.0], jnp.float32))
    p = MixedIntervalPolynomial(jnp.zeros(2, jnp.float32), region, dim=1)
    dp = ipoly.differentiate(p, axis=0)
    _, high = ia.endpoints(ipoly.range_over_box(dp, region))
    assert high == 2 and high < 3
    const = MixedIntervalPolynomial(jnp.array([2.0]), Interval(jnp.empty(0), jnp.empty(0)), dim=1)
    assert ipoly.coefficient(ipoly.differentiate(const, axis=0), (0,)) == 0
    with pytest.raises(ValueError):
        ipoly.coefficient(p, (3,))
    with pytest.raises(ValueError):
        ipoly.differentiate(p, axis=1)
    unsupported = MixedIntervalPolynomial(jnp.zeros(1), Interval(jnp.zeros(2), jnp.ones(2)), dim=1)
    with pytest.raises(NotImplementedError):
        ipoly.restrict_to_line(unsupported, jnp.ones(1))


@pytest.mark.no_required_axes
def test_degree_zero_reduction_preserves_native_radius():
    midpoint = jnp.array([1.0], jnp.float32)
    radius = jnp.array([2**-26], jnp.float32)
    poly = MixedIntervalPolynomial(midpoint[:0], MidpointRadius(midpoint, radius), dim=1)
    box = MidpointRadius(jnp.array([0], jnp.float32), jnp.array([0.5], jnp.float32))
    result = ipoly.enclose_in_trust_region(poly, box, 0).interval_coeffs[0]
    expected = ipoly.eval(poly, box)
    assert isinstance(result, MidpointRadius)
    assert 0 < expected.radius < jnp.spacing(expected.midpoint)
    jax.tree.map(np.testing.assert_array_equal, result, expected)


@pytest.mark.no_required_axes
@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
@pytest.mark.parametrize("batched", [False, True])
def test_range_over_box_uses_coefficient_representation(representation, batched):
    low_slope = jnp.array([1.0, -2.0], jnp.float32)
    high_slope = jnp.array([2.0, -1.0], jnp.float32)
    top = ia.from_endpoints(low_slope[None], high_slope[None], like=representation)
    c = jnp.array([1.0, 0.0], jnp.float32)
    poly = MixedIntervalPolynomial(c[None], top, dim=1)
    lo = jnp.array([[-1.0], [2.0]], jnp.float32)
    hi = jnp.array([[0.0], [3.0]], jnp.float32)
    if not batched:
        lo, hi = lo[0], hi[0]
    region = ia.from_endpoints(lo, hi, like=representation)
    actual = ipoly.range_over_box(poly, region, batched=batched)
    assert isinstance(actual, representation)
    lower, upper = ia.endpoints(actual)
    assert lower.shape == ((2, 2) if batched else (2,))
    for x in (lo, hi):
        for slope in (low_slope, high_slope):
            value = c + x * slope
            assert jnp.all(lower <= value) and jnp.all(value <= upper)
