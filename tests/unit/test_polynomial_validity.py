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
import os
import sys
import numpy as np
import pytest
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax
import jax.numpy as jnp
# Enable x64 so fp64 dtype-axis tests can run alongside fp32. Must be set
# before any jax computation; conftest GPU pin still applies.
jax.config.update("jax_enable_x64", True)
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_exponents_cache,
    dim_degree_to_coeff_len_cache,
)

from tests._helpers import assert_brackets, assert_close, assert_dtype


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
    return MixedIntervalPolynomial.create(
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
    real = jnp.asarray(
        rng.normal(size=(n_real, 1)).astype(np.float32) * scale, dtype)
    if n_intv == 0:
        empty = jnp.asarray(np.empty((0, 1)), dtype)
        return MixedIntervalPolynomial.create(
            real_coeffs=real, interval_coeffs=Interval(empty, empty), dim=dim)
    pts = rng.normal(size=(n_intv, 1)).astype(np.float32) * scale
    pts_j = jnp.asarray(pts, dtype)
    return MixedIntervalPolynomial.create(
        real_coeffs=real, interval_coeffs=Interval(pts_j, pts_j), dim=dim)


def _full_mip_to_sympy(mip, dim):
    """Convert any MIP (real + degenerate intervals) into a sympy
    expression by treating each interval coeff's midpoint as its scalar
    value. Caller responsible for ensuring intervals are degenerate
    (lo == hi) when exact equality is required."""
    syms = _sympy_syms(dim)
    degree = dim_degree_to_coeff_len_cache.inverse_get(mip.num_coeffs, dim) \
        if hasattr(dim_degree_to_coeff_len_cache, 'inverse_get') else None
    from jnp_bounds.utils.dim_degree_coefficients import \
        dim_coeff_len_to_degree_cache
    degree = dim_coeff_len_to_degree_cache[(dim, mip.num_coeffs)]
    exps = np.asarray(dim_degree_to_exponents_cache.np[(dim, degree)][0])
    real = np.asarray(mip.real_coeffs).flatten()
    n_real = mip.num_real_coeffs
    expr = sp.Integer(0)
    for i in range(n_real):
        m = sp.Integer(1)
        for d, e in enumerate(exps[i]):
            if int(e) > 0:
                m *= syms[d]**int(e)
        expr += sp.nsimplify(float(real[i]), rational=False) * m
    if mip.num_interval_coeffs > 0:
        lo = np.asarray(mip.interval_coeffs.lower).flatten()
        hi = np.asarray(mip.interval_coeffs.upper).flatten()
        for i in range(mip.num_interval_coeffs):
            mid = 0.5 * (float(lo[i]) + float(hi[i]))
            m = sp.Integer(1)
            for d, e in enumerate(exps[n_real + i]):
                if int(e) > 0:
                    m *= syms[d]**int(e)
            expr += sp.nsimplify(mid, rational=False) * m
    return sp.expand(expr), syms


def _random_mixed_poly(dim, degree, rng, dtype=jnp.float32,
                       scale=1.0, intv_radius=0.05):
    """Build a MIP at (dim, degree) with real coeffs for degrees < N
    and interval coeffs at degree N."""
    n_real = _num_real_coeffs(dim, degree)
    n_intv = _num_coeffs(dim, degree) - n_real
    real = jnp.asarray(
        rng.normal(size=(n_real, 1)).astype(np.float32) * scale, dtype)
    if n_intv == 0:
        empty = jnp.asarray(np.empty((0, 1)), dtype)
        return MixedIntervalPolynomial.create(
            real_coeffs=real, interval_coeffs=Interval(empty, empty), dim=dim)
    centers = rng.normal(size=(n_intv, 1)).astype(np.float32) * scale
    radii = rng.uniform(0.001, intv_radius, size=(n_intv, 1)).astype(np.float32)
    lo = jnp.asarray(centers - radii, dtype)
    hi = jnp.asarray(centers + radii, dtype)
    return MixedIntervalPolynomial.create(
        real_coeffs=real, interval_coeffs=Interval(lo, hi), dim=dim)


def _eval_truth_real(p, x):
    """Direct sum over monomials at fixed `x` (1-D vector). Real-only
    poly. Returns scalar truth."""
    dim = x.shape[0]
    degree = dim_degree_to_coeff_len_cache.inverse_get(p.num_coeffs, dim) \
        if hasattr(dim_degree_to_coeff_len_cache, 'inverse_get') else None
    # Compute degree directly via cache:
    from jnp_bounds.utils.dim_degree_coefficients import \
        dim_coeff_len_to_degree_cache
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
    from jnp_bounds.utils.dim_degree_coefficients import \
        dim_coeff_len_to_degree_cache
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
        lo = np.asarray(p.interval_coeffs.lower)
        hi = np.asarray(p.interval_coeffs.upper)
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


def _eval_bound_at(p, x_jnp):
    """Eval ipoly result at x. Handles both Interval and array returns."""
    r = ipoly.eval(p, x_jnp)
    if isinstance(r, Interval):
        return float(np.asarray(r.lower).flatten()[0]), \
               float(np.asarray(r.upper).flatten()[0])
    arr = float(np.asarray(r).flatten()[0])
    return arr, arr


# ─── sympy ground-truth helpers ──────────────────────────────────────


def _sympy_syms(dim):
    """Return a tuple of sympy symbols (x0, x1, ..., x{dim-1})."""
    return sp.symbols(f"_x0:{dim}", real=True)


def _real_mip_to_sympy(mip, dim):
    """Convert a real-only MIP into a sympy expression. Returns
    (expr, syms). Caller must ensure mip.num_interval_coeffs == 0."""
    if mip.num_interval_coeffs != 0:
        raise ValueError("Use _mixed_mip_to_sympy_for_corner for MIPs "
                         "with interval coefficients.")
    syms = _sympy_syms(dim)
    degree = dim_degree_to_coeff_len_cache[(dim, mip.num_coeffs)]
    exps = np.asarray(dim_degree_to_exponents_cache.np[(dim, degree)][0])
    coeffs = np.asarray(mip.real_coeffs).flatten()
    expr = sp.Integer(0)
    for c, row in zip(coeffs, exps):
        m = sp.Integer(1)
        for d, e in enumerate(row):
            if int(e) > 0:
                m *= syms[d]**int(e)
        expr += sp.nsimplify(float(c), rational=False) * m
    return sp.expand(expr), syms


def _sympy_coeff_at(expr, syms, exponents):
    """Coefficient of monomial x_0^e_0 * x_1^e_1 * ... in `expr`."""
    poly = sp.Poly(sp.expand(expr), *syms)
    try:
        c = poly.coeff_monomial(tuple(int(e) for e in exponents))
    except (sp.PolynomialError, KeyError):
        c = sp.Integer(0)
    return float(c)


def _assert_mip_equals_sympy(mip, expected_expr, dim, expected_degree,
                             n_ulp=8, msg="", dtype=jnp.float32):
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
    expected = np.array([_sympy_coeff_at(expected_expr, syms, row)
                         for row in exps], dtype=np.float64)

    n_real = mip.num_real_coeffs
    n_intv = mip.num_interval_coeffs
    if n_real + n_intv != len(expected):
        raise AssertionError(
            f"{msg}MIP has {n_real}+{n_intv} = {n_real + n_intv} coeffs "
            f"but expected polynomial has {len(expected)} monomials "
            f"(dim={dim}, degree={expected_degree})")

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
            f"tol = {float(real_tol[idx]):.3e}")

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
            idx = int(np.argmax(np.maximum(intv_expected - actual_hi,
                                           actual_lo - intv_expected)))
            raise AssertionError(
                f"{msg}interval slot {idx} doesn't contain expected "
                f"(monomial exponents "
                f"{tuple(exps[n_real + idx].tolist())}):\n"
                f"  actual   = [{actual_lo[idx]!r}, {actual_hi[idx]!r}]\n"
                f"  expected = {intv_expected[idx]!r}\n"
                f"  tol = {float(intv_tol[idx]):.3e}")


# ─── 1. eval validity (multivariate, with interval coeffs) ───────────


def _assert_bracket(bound_lo, bound_hi, truth, n_ulp, msg=""):
    """Direct float bracket assertion with ulp-scaled tolerance."""
    eps = np.finfo(np.float32).eps
    tol = n_ulp * eps * max(abs(float(truth)), 1.0)
    if not (bound_lo - tol <= truth <= bound_hi + tol):
        raise AssertionError(
            f"{msg}truth {truth:.6e} not in [{bound_lo:.6e}, {bound_hi:.6e}] "
            f"(tol={tol:.3e}, n_ulp={n_ulp})")


@pytest.mark.parametrize("dim,degree,n_samples", [
    (1, 1, 50), (1, 2, 50), (1, 3, 50),
    (2, 1, 50), (2, 2, 50),
    (3, 1, 50), (3, 2, 50),
])
def test_eval_real_only_validity(dim, degree, n_samples):
    """For a real-only MIP, eval(p, x) at each sampled x must enclose
    the sympy-computed exact polynomial value at x. eval uses
    interval-arithmetic accumulation internally — the result is an
    Interval bracketing the (real) truth, not equal to it."""
    rng = np.random.default_rng(dim * 100 + degree)
    p = _random_real_poly(dim, degree, rng)
    expr, syms = _real_mip_to_sympy(p, dim)
    samples = _sample_box(-0.5, 0.5, n_samples, rng, dim)
    n_ulp = _num_real_coeffs(dim, degree) * 4 + 4
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(p, jnp.asarray(x))
        # Sympy exact ground truth at this sample
        truth = float(expr.subs({s: float(xi)
                                 for s, xi in zip(syms, x)}))
        _assert_bracket(bound_lo, bound_hi, truth, n_ulp,
                        msg=f"dim={dim}, degree={degree}: ")


@pytest.mark.parametrize("dim,degree", [
    (1, 2), (1, 3),
    (2, 2),
    (3, 2),
])
def test_eval_interval_coeffs_brackets_corners(dim, degree):
    """For a MIP with interval coeffs at degree N, eval(p, x) at fixed x
    must enclose the value at every corner choice of interval coefs.
    Test 3 corners: lower, upper, midpoint."""
    rng = np.random.default_rng(dim * 1000 + degree)
    p = _random_mixed_poly(dim, degree, rng, intv_radius=0.1)
    samples = _sample_box(-0.3, 0.3, 30, rng, dim)
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(p, jnp.asarray(x))
        for choice in ("lower", "upper", "midpoint"):
            truth = _eval_truth_at_corner(p, x, choice)
            n_ulp = _num_coeffs(dim, degree) * 2 + 4
            tol = n_ulp * np.finfo(np.float32).eps * max(abs(truth), 1.0)
            assert bound_lo - tol <= truth <= bound_hi + tol, (
                f"dim={dim}, degree={degree}, choice={choice}: "
                f"truth={truth} not in [{bound_lo}, {bound_hi}]")


# ─── 2. add — structural (sympy) ─────────────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree", [
    (1, 1), (1, 2), (1, 3),
    (2, 2), (2, 3),
    (3, 2),
])
def test_add_real_only_structural(dim, degree, dtype):
    """For real-only inputs: add(pa, pb) must produce a polynomial
    whose coefficients exactly match sympy's `expand(pa + pb)` per
    monomial slot, modulo ulp."""
    rng = np.random.default_rng(dim * 7 + degree)
    pa = _random_real_poly(dim, degree, rng, dtype=dtype)
    pb = _random_real_poly(dim, degree, rng, dtype=dtype)
    pr = ipoly.add(pa, pb, dim=dim)
    expr_a, _ = _real_mip_to_sympy(pa, dim)
    expr_b, _ = _real_mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a + expr_b)
    _assert_mip_equals_sympy(pr, expected, dim, expected_degree=degree,
                             n_ulp=4, dtype=dtype,
                             msg=f"add[dim={dim}, degree={degree}, "
                                 f"dtype={dtype}]: ")


# ─── 3. scalar_multiply — structural (sympy) ─────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,scalar", [
    (1, 2,  2.5),
    (1, 2, -2.5),
    (1, 3,  1.5),
    (2, 2,  3.0),
    (2, 3, -2.0),
    (3, 2, -1.5),
])
def test_scalar_multiply_real_only_structural(dim, degree, scalar, dtype):
    """scalar_multiply(p, s) must produce coefficients exactly matching
    `s * p_i` per monomial slot (sign-flip semantics for negative s
    swap interval lower/upper, but for real-only inputs the result is
    real-only and the comparison is direct)."""
    rng = np.random.default_rng(dim * 13 + degree + int(abs(scalar) * 100))
    p = _random_real_poly(dim, degree, rng, dtype=dtype)
    pr = ipoly.scalar_multiply(p, jnp.asarray(scalar, dtype=dtype))
    expr, _ = _real_mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(pr, expected, dim, expected_degree=degree,
                             n_ulp=4, dtype=dtype,
                             msg=f"scalar_multiply[dim={dim}, "
                                 f"degree={degree}, s={scalar}, "
                                 f"dtype={dtype}]: ")


# ─── 4. integer_power — structural (sympy) ───────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,power", [
    (1, 1, 2), (1, 1, 3),
    (1, 2, 2), (1, 2, 3),
    (2, 1, 2), (2, 1, 3),
    (2, 2, 2),
    (3, 1, 2),
])
def test_integer_power_real_only_structural(dim, degree, power, dtype):
    """integer_power(p, k) must produce coefficients matching sympy's
    `expand(p**k)` per monomial slot of the result polynomial."""
    rng = np.random.default_rng(dim * 17 + degree * 100 + power)
    p = _random_real_poly(dim, degree, rng, scale=0.3, dtype=dtype)
    pr = ipoly.integer_power(p, power=power, dim=dim)
    expr, _ = _real_mip_to_sympy(p, dim)
    expected = sp.expand(expr**power)
    result_degree = degree * power
    # integer_power's multinomial expansion accumulates one mult per
    # multi-index term — bound n_ulp generously.
    n_ulp = _num_coeffs(dim, min(result_degree, 3)) * 4 + 8
    _assert_mip_equals_sympy(pr, expected, dim, expected_degree=result_degree,
                             n_ulp=n_ulp, dtype=dtype,
                             msg=f"integer_power[dim={dim}, "
                                 f"degree={degree}, k={power}, "
                                 f"dtype={dtype}]: ")


# ─── 5. compose_polynomials — structural (sympy) ─────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim_inner,outer_deg,inner_deg", [
    (1, 2, 1),
    (1, 3, 2),
    (2, 2, 1),
    (3, 2, 1),
    (3, 2, 2),
])
def test_compose_real_real_structural(dim_inner, outer_deg, inner_deg, dtype):
    """compose(outer, inner) for real-only inputs. compose_polynomials
    zeroes the inner polynomial's constant term per the Taylor
    convention (autobounds.pdf §2.3.2 eq. 2.19); ground truth is
    `outer.subs(x, inner_zerod)`."""
    rng = np.random.default_rng(dim_inner * 23 + outer_deg * 7 + inner_deg)
    outer = _random_real_poly(1, outer_deg, rng, scale=0.5, dtype=dtype)
    inner = _random_real_poly(dim_inner, inner_deg, rng, scale=0.3, dtype=dtype)
    pr = ipoly.compose_polynomials(outer, inner, dim_inner=dim_inner)

    # Sympy ground truth: outer(inner_zerod), where inner_zerod has
    # the constant coefficient replaced by 0.
    outer_expr, outer_syms = _real_mip_to_sympy(outer, 1)
    inner_expr, inner_syms = _real_mip_to_sympy(inner, dim_inner)
    inner_zerod_expr = inner_expr - inner_expr.subs(
        {s: 0 for s in inner_syms})
    expected = sp.expand(outer_expr.subs(outer_syms[0], inner_zerod_expr))

    result_degree = outer_deg * inner_deg
    n_ulp = (outer_deg * inner_deg + 5) * 4
    _assert_mip_equals_sympy(pr, expected, dim_inner,
                             expected_degree=result_degree, n_ulp=n_ulp,
                             dtype=dtype,
                             msg=f"compose[dim_inner={dim_inner}, "
                                 f"outer_deg={outer_deg}, "
                                 f"inner_deg={inner_deg}, "
                                 f"dtype={dtype}]: ")


def test_compose_non_univariate_outer_silent_misinterpretation_pin():
    """Regression-flip gate for the dead-code guard at
    `src/jnp_bounds/mixed_polynomials_arithmetic.py:471-474`.

    The guard reads:

        try:
            dim_coeff_len_to_degree_cache[(1, outer_poly.num_coeffs)]
        except KeyError:
            raise ValueError("The outer polynomial must be univariate.")

    `dim_coeff_len_to_degree_cache` is a `LazyCache` whose factory
    (`utils/dim_degree_coefficients.py:dim_coeff_len_to_degree`) returns a
    degree for *any* positive `coeff_len` under `dim=1`, so the lookup
    never raises `KeyError`. The guard is dead code — the function
    silently accepts an outer polynomial of any `dim` and reinterprets
    its coefficient buffer as a univariate polynomial of degree
    `coeff_len - 1`, producing mathematically nonsense output.

    Concrete probe: a `dim=2, degree=1` outer polynomial has 3 coeffs
    `[c0, c1, c2]` denoting `c0 + c1*y + c2*x`. Composing it with an
    inner of `dim_inner=1` is mathematically undefined (the outer has 2
    free variables; the inner provides only 1). Production silently
    treats `[c0, c1, c2]` as a *univariate* deg-2 outer
    `c0 + c1*t + c2*t^2` and returns the corresponding composition.

    Here we use:
      - outer: dim=2, deg=1, real coeffs [10, 20, 30]
      - inner: dim=1, deg=1, real coeffs [0, 2.0]   (i.e. f(x) = 2x)

    A correct implementation would raise `ValueError("The outer
    polynomial must be univariate.")`. Production instead returns a
    deg-2 univariate poly with coeffs equal to the composition of
    `10 + 20t + 30t^2` with `t = 2x`, which is
    `10 + 40x + 120x^2` → real_coeffs = [10, 40, 120].

    This test pins that buggy value so a future fix that adds the real
    `if outer_poly.dim != 1: raise ValueError(...)` guard will flip
    this test from passing to failing, forcing the next maintainer to
    delete this test (or, before fixing the guard, replace it with
    `pytest.raises(ValueError, match="univariate")`).

    Same pattern as `test_multiply_interval_polynomials_known_bad_case_documents_bug`
    at line ~705 of this file.
    """
    real_outer = jnp.asarray([[10.0], [20.0], [30.0]], jnp.float32)
    real_inner = jnp.asarray([[0.0], [2.0]], jnp.float32)
    empty = jnp.asarray(np.empty((0, 1)), jnp.float32)

    # dim=2, degree=1 outer (3 coeffs in graded-lex: const, y, x).
    outer_dim2 = MixedIntervalPolynomial.create(
        real_coeffs=real_outer,
        interval_coeffs=Interval(empty, empty),
        dim=2,
    )
    inner = MixedIntervalPolynomial.create(
        real_coeffs=real_inner,
        interval_coeffs=Interval(empty, empty),
        dim=1,
    )

    # Production accepts this without raising — the guard is dead.
    pr = ipoly.compose_polynomials(outer_dim2, inner, dim_inner=1)

    # Production reinterprets [10, 20, 30] as univariate deg-2,
    # composes with inner=2x (constant zeroed; here it already is),
    # producing 10 + 40x + 120x^2. Pin the exact buggy values.
    real_out = np.asarray(pr.real_coeffs).flatten()
    assert pr.num_coeffs == 3, (
        f"compose silent-misinterp regression: expected num_coeffs=3 "
        f"(the buggy reinterpretation of dim=2 deg=1 as univariate "
        f"deg=2), got {pr.num_coeffs}. If the guard was fixed, this "
        f"test should now read `with pytest.raises(ValueError, "
        f"match='univariate'): ...` — flip it.")
    assert pr.num_real_coeffs == 3, (
        f"compose silent-misinterp regression: expected 3 real coeffs, "
        f"got {pr.num_real_coeffs}.")
    expected_buggy = np.float32([10.0, 40.0, 120.0])
    assert_close(real_out, expected_buggy, n_ulp=4,
                 msg="compose silent-misinterpretation pin: buggy "
                     "univariate-reinterpretation output drifted from "
                     "the documented values [10, 40, 120]. Production "
                     "guard at mixed_polynomials_arithmetic.py:471-474 "
                     "is dead code (LazyCache never KeyErrors); if the "
                     "real guard `if outer_poly.dim != 1: raise "
                     "ValueError(...)` was added, replace this test "
                     "with a pytest.raises(ValueError, match='univariate').")


# ─── 6. enclose_in_trust_region validity ─────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,full_degree,max_degree", [
    (1, 3, 2),
    (1, 4, 2),
    (2, 3, 2),
    (3, 3, 2),
])
def test_enclose_in_trust_region_validity(dim, full_degree, max_degree, dtype):
    """enclose_in_trust_region(p, tr, max_degree) must enclose p over
    the entire trust region, even after truncation."""
    rng = np.random.default_rng(dim * 31 + full_degree * 5 + max_degree)
    p = _random_real_poly(dim, full_degree, rng, scale=0.5, dtype=dtype)
    radius = 0.1
    tr = Interval(jnp.full((dim,), -radius, dtype=dtype),
                  jnp.full((dim,),  radius, dtype=dtype))
    pr = ipoly.enclose_in_trust_region(p, tr, max_degree=max_degree)
    samples = _sample_box(-radius, radius, 50, rng, dim)
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(pr, jnp.asarray(x, dtype=dtype))
        truth = _eval_truth_real(p, x)
        n_ulp = _num_coeffs(dim, full_degree) * 4 + 8
        tol = n_ulp * np.finfo(_np_dtype_for(dtype)).eps * max(abs(truth), 1.0)
        assert bound_lo - tol <= truth <= bound_hi + tol, (
            f"dim={dim}, full_deg={full_degree}, max_deg={max_degree}, "
            f"dtype={dtype}: "
            f"truncated bound doesn't enclose truth at x={x}")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,full_degree", [
    (1, 2), (1, 3), (2, 2), (3, 2),
])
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
    tr = Interval(jnp.full((dim,), -radius, dtype=dtype),
                  jnp.full((dim,),  radius, dtype=dtype))
    pr = ipoly.enclose_in_trust_region(p, tr, max_degree=0)

    # Layout: zero real coeffs, exactly one interval coeff.
    assert pr.num_real_coeffs == 0, (
        f"max_degree=0 should have no real coeffs; got {pr.num_real_coeffs}")
    assert pr.num_interval_coeffs == 1, (
        f"max_degree=0 should have exactly one interval coeff; "
        f"got {pr.num_interval_coeffs}")
    assert pr.dtype == dtype, (
        f"dtype not preserved: got {pr.dtype}, expected {dtype}")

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
            f"{truth:.6e} at x={x}")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,max_degree", [
    # input degree strictly below max_degree → early-return is-poly branch.
    (1, 1, 2),
    (1, 2, 3),
    (2, 1, 2),
    (3, 2, 3),
    # equal degree (boundary of `<=` predicate) — also early returns.
    (1, 2, 2),
    (2, 2, 2),
])
def test_enclose_in_trust_region_no_op_when_below_max_degree(
    dim, degree, max_degree, dtype,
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
    tr = Interval(jnp.full((dim,), -radius, dtype=dtype),
                  jnp.full((dim,),  radius, dtype=dtype))
    pr = ipoly.enclose_in_trust_region(p, tr, max_degree=max_degree)

    # Exact pass-through: real coeffs and interval coeffs must equal input.
    assert pr.num_real_coeffs == p.num_real_coeffs
    assert pr.num_interval_coeffs == p.num_interval_coeffs
    assert pr.dtype == dtype
    assert_close(pr.real_coeffs, np.asarray(p.real_coeffs), n_ulp=0,
                 abs_floor=np.finfo(_np_dtype_for(dtype)).tiny)
    if p.num_interval_coeffs > 0:
        assert_close(
            pr.interval_coeffs.lower,
            np.asarray(p.interval_coeffs.lower), n_ulp=0,
            abs_floor=np.finfo(_np_dtype_for(dtype)).tiny)
        assert_close(
            pr.interval_coeffs.upper,
            np.asarray(p.interval_coeffs.upper), n_ulp=0,
            abs_floor=np.finfo(_np_dtype_for(dtype)).tiny)


# ─── 7. multiply_interval_polynomials validity (xfail — known bug) ───
#
# `mixed_polynomials_arithmetic.arbitrary_bilinear` has a real
# slot-assignment bug at line ~308:
#
#   for i in range(poly_a.num_coeffs):
#       for j in range(poly_b.num_coeffs):
#           flat = i * poly_b.num_coeffs + j
#           if flat < min_num_real_coeffs:                   # WRONG
#               real_slot_contribs[inverse_indices_real[flat]].append(val)
#           else:
#               intv_slot_contribs[...].append(val)
#
# The criterion `flat < min_num_real_coeffs` mis-routes pair (1, 0)
# (and similar) to interval slots when they should go to real slots.
# Whether a pair's contribution is real-vs-interval depends on the
# RESULT-slot index `inverse_indices_tuple[flat]`, not on `flat` itself.
#
# Concrete failure: `(1 + 2x) * (3 - x)` should give `3 + 5x - 2x²`
# (eval at x=0.5 → 5). Function returns `3 - x + 4x²` (eval at x=0.5
# → 3.5). At x=1.0 both polynomials happen to give 6 — a coincidence
# that masked the bug under casual smoke testing.
#
# Fix: change to `if int(inverse_indices_tuple[flat]) < min_num_real_coeffs`
# and rework how `inverse_indices_real`/`_intv` are indexed (split was
# already correct for elements in tuple-order; assignment per-pair
# needs to match).
#
# Tests below are marked `xfail`. When the bug is fixed, the marker
# should be removed so they become regression guards.


@pytest.mark.xfail(
    reason="multiply_interval_polynomials slot-assignment bug "
           "(arbitrary_bilinear line ~308 misuses `flat` index); "
           "remove xfail once fixed. Bug reproduces at both fp32 "
           "and fp64 — same algorithmic gap regardless of dtype.",
    strict=True,
    raises=AssertionError,
)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree", [
    (1, 1), (1, 2), (2, 1),
])
def test_multiply_interval_polynomials_real_only_structural_xfail(
    dim, degree, dtype,
):
    """Once the slot-assignment bug is fixed, this should hold: the
    result polynomial's coefficients exactly match sympy's
    `expand(pa * pb)` per monomial slot. Currently fails because the
    function routes some pair-products into the wrong result slots."""
    rng = np.random.default_rng(dim * 41 + degree)
    pa = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pb = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pr = ipoly.multiply_interval_polynomials(pa, pb, dim=dim)
    expr_a, _ = _real_mip_to_sympy(pa, dim)
    expr_b, _ = _real_mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a * expr_b)
    n_ulp = _num_coeffs(dim, degree * 2) * 4 + 8
    _assert_mip_equals_sympy(pr, expected, dim,
                             expected_degree=degree * 2, n_ulp=n_ulp,
                             dtype=dtype,
                             msg=f"multiply[dim={dim}, degree={degree}, "
                                 f"dtype={dtype}]: ")


def test_multiply_interval_polynomials_known_bad_case_documents_bug():
    """Document the specific (1+2x) * (3-x) at x=0.5 case that exposes
    the slot-assignment bug. This test PASSES against the buggy
    behavior — it locks in the documented bug so a future fix that
    silently changes the result will be noticed.

    When the bug is fixed:
      - `_assert_bracket(3.5, 3.5, 5.0, ...)` will fail (correctly).
      - This test should be deleted; the xfail validity test above will
        flip to passing.
    """
    real_a = jnp.asarray([[1.0], [2.0]], jnp.float32)
    real_b = jnp.asarray([[3.0], [-1.0]], jnp.float32)
    empty = jnp.asarray(np.empty((0, 1)), jnp.float32)
    pa = MixedIntervalPolynomial.create(
        real_coeffs=real_a, interval_coeffs=Interval(empty, empty), dim=1)
    pb = MixedIntervalPolynomial.create(
        real_coeffs=real_b, interval_coeffs=Interval(empty, empty), dim=1)
    pr = ipoly.multiply_interval_polynomials(pa, pb, dim=1)
    val = ipoly.eval(pr, jnp.asarray([0.5]))
    val_arr = val.lower if isinstance(val, Interval) else val
    # Buggy current value: 3.5. True product would be 5.0.
    buggy_value = float(np.asarray(val_arr).flatten()[0])
    assert abs(buggy_value - 3.5) < 1e-5, (
        f"multiply_interval_polynomials bug regression: expected 3.5 "
        f"(buggy), got {buggy_value}. If you see 5.0, the bug was "
        f"fixed — delete this test, remove the @xfail above.")


# ─── 8. pytree round-trip (interval coeffs + basis tag) ──────────────


# ─── 9. add_real_coeffs_only (real fast-path) ────────────────────────


@pytest.mark.parametrize("dim,degree_a,degree_b", [
    (1, 2, 2),
    (1, 3, 2),
    (1, 2, 3),
    (2, 2, 2),
    (2, 1, 2),
    (3, 2, 1),
])
def test_add_real_coeffs_only_structural(dim, degree_a, degree_b):
    """add_real_coeffs_only(pa, pb): real-only fast path.

    Equal-degree branch: elementwise add. Different-degree branch:
    lower-degree coeffs land in higher-degree's first slots. Result
    equals sympy's `expand(pa + pb)` per monomial."""
    rng = np.random.default_rng(dim * 11 + degree_a * 5 + degree_b)
    pa = _random_real_poly(dim, degree_a, rng)
    pb = _random_real_poly(dim, degree_b, rng)
    pr = ipoly.add_real_coeffs_only(pa, pb, dim=dim)
    expr_a, _ = _real_mip_to_sympy(pa, dim)
    expr_b, _ = _real_mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a + expr_b)
    expected_degree = max(degree_a, degree_b)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=expected_degree,
        n_ulp=4,
        msg=f"add_real_coeffs_only[dim={dim}, "
            f"deg_a={degree_a}, deg_b={degree_b}]: ")


def test_add_real_coeffs_only_returns_empty_interval_block():
    """Output's interval_coeffs slot must be empty — fast path is
    real-only by contract."""
    rng = np.random.default_rng(7)
    pa = _random_real_poly(2, 2, rng)
    pb = _random_real_poly(2, 2, rng)
    pr = ipoly.add_real_coeffs_only(pa, pb, dim=2)
    assert pr.num_interval_coeffs == 0


# ─── 10. scalar_multiply_nonzero_coeffs ──────────────────────────────


def _zero_low_degree_real_poly(dim, degree, non_zero_degree, rng,
                               dtype=jnp.float32, scale=0.5):
    """Real-only MIP whose coeffs at total_degree <= non_zero_degree are
    zero and remaining coeffs are random. Matches the precondition of
    `scalar_multiply_nonzero_coeffs`."""
    n = _num_coeffs(dim, degree)
    real = rng.normal(size=(n, 1)).astype(np.float32) * scale
    exps = _exponents(dim, degree)
    total_deg = exps.sum(axis=1)
    real[total_deg <= non_zero_degree, :] = 0.0
    empty = jnp.asarray(np.empty((0, 1)), dtype)
    return MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray(real, dtype),
        interval_coeffs=Interval(empty, empty),
        dim=dim,
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,non_zero_degree,scalar", [
    (1, 3, 0,  2.5),
    (1, 3, 1, -2.5),
    (1, 2, 0,  3.0),
    (2, 2, 0, -1.5),
    (2, 2, 1,  2.0),
    (3, 2, 0, -1.0),
])
def test_scalar_multiply_nonzero_coeffs_real_scalar_structural(
    dim, degree, non_zero_degree, scalar, dtype,
):
    """With low-degree coeffs zero (precondition), the optimised path
    must yield the same poly as `s * p` symbolically."""
    rng = np.random.default_rng(
        dim * 19 + degree * 7 + non_zero_degree * 3 + int(abs(scalar) * 100))
    p = _zero_low_degree_real_poly(dim, degree, non_zero_degree, rng,
                                   dtype=dtype)
    pr = ipoly.scalar_multiply_nonzero_coeffs(
        p, jnp.asarray(scalar, dtype=dtype),
        non_zero_degree=non_zero_degree, dim=dim)
    expr, _ = _real_mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=degree, n_ulp=4, dtype=dtype,
        msg=f"scalar_multiply_nonzero_coeffs[dim={dim}, "
            f"degree={degree}, nz={non_zero_degree}, s={scalar}, "
            f"dtype={dtype}]: ")


def test_scalar_multiply_nonzero_coeffs_negative_falls_through():
    """non_zero_degree<0 must dispatch to plain `scalar_multiply` —
    every coeff multiplied, including the constant term."""
    rng = np.random.default_rng(101)
    p = _random_real_poly(1, 2, rng)  # all coeffs nonzero
    pr_optim = ipoly.scalar_multiply_nonzero_coeffs(
        p, jnp.asarray(2.0, jnp.float32), non_zero_degree=-1, dim=1)
    pr_plain = ipoly.scalar_multiply(p, jnp.asarray(2.0, jnp.float32))
    assert_close(pr_optim.real_coeffs,
                 np.asarray(pr_plain.real_coeffs), n_ulp=1)


def test_scalar_multiply_nonzero_coeffs_above_degree_raises():
    """non_zero_degree > polynomial degree is a caller error."""
    rng = np.random.default_rng(202)
    p = _random_real_poly(1, 2, rng)
    with pytest.raises(ValueError, match="non_zero_degree"):
        ipoly.scalar_multiply_nonzero_coeffs(
            p, jnp.asarray(2.0, jnp.float32),
            non_zero_degree=5, dim=1)


def test_scalar_multiply_nonzero_coeffs_skips_low_degree():
    """Coeffs below `non_zero_degree` must NOT be touched. Set them to
    a sentinel value and confirm they pass through unchanged (function
    assumes-zero, but does not enforce — should not multiply them)."""
    n = _num_coeffs(1, 2)  # = 3
    real = np.array([[7.0], [9.0], [11.0]], np.float32)  # constant=7, x=9, x²=11
    empty = jnp.asarray(np.empty((0, 1)), jnp.float32)
    p = MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray(real, jnp.float32),
        interval_coeffs=Interval(empty, empty),
        dim=1,
    )
    # non_zero_degree=0 means coeff at total_deg=0 (constant) is "assumed
    # zero" → skipped. Constant must remain 7.0; x and x² must scale by 3.
    pr = ipoly.scalar_multiply_nonzero_coeffs(
        p, jnp.asarray(3.0, jnp.float32), non_zero_degree=0, dim=1)
    actual = np.asarray(pr.real_coeffs).flatten()
    assert_close(actual, np.array([7.0, 27.0, 33.0], np.float32), n_ulp=1)


# ─── 11. arbitrary_bilinear (mixed-poly variant) ─────────────────────


@pytest.mark.parametrize("dim,deg_a,deg_b", [
    (1, 1, 1),
    (2, 2, 2),
    (3, 1, 1),
])
def test_arbitrary_bilinear_result_degree_is_sum(dim, deg_a, deg_b):
    """Routing-independent shape contract: result degree = deg_a + deg_b,
    so num_coeffs equals the monomial-count for that combined degree.
    This holds even under the slot-assignment bug for equal-degree
    inputs (different-degree inputs additionally trigger an IndexError
    in the buggy split, covered by the structural xfail)."""
    rng = np.random.default_rng(dim * 17 + deg_a * 5 + deg_b)
    pa = _random_real_poly(dim, deg_a, rng)
    pb = _random_real_poly(dim, deg_b, rng)
    pr = ipoly.arbitrary_bilinear(
        pa, pb, lambda x, y: x * y,
        output_data_shape=pa.data_shape, dim=dim,
    )
    assert pr.num_coeffs == _num_coeffs(dim, deg_a + deg_b)


def test_arbitrary_bilinear_dtype_preserved():
    """Result dtype matches input poly dtype."""
    rng = np.random.default_rng(909)
    pa = _random_real_poly(1, 2, rng, dtype=jnp.float32)
    pb = _random_real_poly(1, 2, rng, dtype=jnp.float32)
    pr = ipoly.arbitrary_bilinear(
        pa, pb, lambda x, y: x * y,
        output_data_shape=pa.data_shape, dim=1,
    )
    assert pr.real_coeffs.dtype == jnp.float32
    assert pr.interval_coeffs.lower.dtype == jnp.float32


@pytest.mark.xfail(
    reason="arbitrary_bilinear shares the slot-assignment bug "
           "(line ~308 misuses `flat` index); same root cause as "
           "multiply_interval_polynomials. Remove xfail with that fix. "
           "Bug reproduces at both fp32 and fp64.",
    strict=True,
    raises=AssertionError,
)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree", [
    (1, 1), (1, 2), (2, 1),
])
def test_arbitrary_bilinear_real_only_structural_xfail(dim, degree, dtype):
    """Once slot-assignment is fixed: real-only inputs to
    `arbitrary_bilinear(*, multiply)` must yield a real-only result whose
    coefficients exactly match `pa * pb` per monomial slot."""
    rng = np.random.default_rng(dim * 53 + degree * 11)
    pa = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pb = _random_real_poly(dim, degree, rng, scale=0.4, dtype=dtype)
    pr = ipoly.arbitrary_bilinear(
        pa, pb,
        bilinear_form=lambda x, y: x * y,
        output_data_shape=pa.data_shape,
        dim=dim,
    )
    expr_a, _ = _real_mip_to_sympy(pa, dim)
    expr_b, _ = _real_mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a * expr_b)
    n_ulp = _num_coeffs(dim, degree * 2) * 4 + 8
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=degree * 2,
        n_ulp=n_ulp, dtype=dtype,
        msg=f"arbitrary_bilinear[dim={dim}, degree={degree}, "
            f"dtype={dtype}]: ")


# ─── 12. interval-branch structural (degenerate intervals) ──────────
#
# Strategy: feed degenerate (lo == hi) interval coefficients through
# ops that have separate real-vs-interval code paths. The interval
# branch must produce results structurally equal to the pure-real
# computation, modulo the MIP layout split between real_coeffs and
# (still-degenerate) interval_coeffs slots.


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree", [
    (1, 2), (1, 3), (2, 2), (3, 2),
])
def test_add_with_degenerate_interval_coeffs_structural(dim, degree, dtype):
    """add(pa, pb) where both inputs carry degenerate interval coeffs.
    Routes through the interval-branch (line 80+); result must equal
    sympy's `expand(pa + pb)` per monomial slot."""
    rng = np.random.default_rng(dim * 71 + degree * 13)
    pa = _degenerate_mixed_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    pb = _degenerate_mixed_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    pr = ipoly.add(pa, pb, dim=dim)
    expr_a, _ = _full_mip_to_sympy(pa, dim)
    expr_b, _ = _full_mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a + expr_b)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=degree, n_ulp=4, dtype=dtype,
        msg=f"add[degen-intv, dim={dim}, degree={degree}, "
            f"dtype={dtype}]: ")


@pytest.mark.xfail(
    reason="add[diff-degree] bug: when lower-degree poly has interval "
           "coeffs, the loop at line ~128 tries to .at[].add() an "
           "Interval into a real-array slot. min_num_real_coeffs "
           "pre-shrink at line 102-106 doesn't account for the actual "
           "start of lower's interval block. Remove xfail when fixed. "
           "Bug reproduces at both fp32 and fp64.",
    strict=True,
    raises=TypeError,
)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,deg_a,deg_b", [
    (1, 3, 2),
    (1, 2, 3),
    (2, 3, 2),
])
def test_add_with_degenerate_interval_coeffs_unequal_degree_structural_xfail(
    dim, deg_a, deg_b, dtype,
):
    """Different-degree branch (line 96+) of add. Lower-degree poly's
    coeffs must sum into higher-degree's first slots; remaining slots
    pass through. Both inputs carry degenerate interval coeffs.

    Currently fails with `TypeError: Value 'Interval(...)' with dtype
    object is not a valid JAX array type` because the lower poly's
    interval slot is fed into the real-coeff add path."""
    rng = np.random.default_rng(dim * 79 + deg_a * 17 + deg_b)
    pa = _degenerate_mixed_poly(dim, deg_a, rng, scale=0.5, dtype=dtype)
    pb = _degenerate_mixed_poly(dim, deg_b, rng, scale=0.5, dtype=dtype)
    pr = ipoly.add(pa, pb, dim=dim)
    expr_a, _ = _full_mip_to_sympy(pa, dim)
    expr_b, _ = _full_mip_to_sympy(pb, dim)
    expected = sp.expand(expr_a + expr_b)
    expected_degree = max(deg_a, deg_b)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=expected_degree, n_ulp=4,
        dtype=dtype,
        msg=f"add[degen-intv, dim={dim}, "
            f"deg_a={deg_a}, deg_b={deg_b}, dtype={dtype}]: ")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,scalar", [
    (1, 2,  2.5),
    (1, 2, -2.5),
    (2, 2,  3.0),
    (3, 2, -1.5),
])
def test_scalar_multiply_with_degenerate_interval_coeffs_structural(
    dim, degree, scalar, dtype,
):
    """scalar_multiply on a poly carrying degenerate interval coeffs.
    Routes the interval block through `interval_arithmetic.multiply`
    (line 150). Negative scalars exercise endpoint-swap; degenerate
    intervals make the swap structurally trivial (lo==hi)."""
    rng = np.random.default_rng(
        dim * 83 + degree * 23 + int(abs(scalar) * 100))
    p = _degenerate_mixed_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    pr = ipoly.scalar_multiply(p, jnp.asarray(scalar, dtype))
    expr, _ = _full_mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=degree, n_ulp=4, dtype=dtype,
        msg=f"scalar_multiply[degen-intv, dim={dim}, "
            f"degree={degree}, s={scalar}, dtype={dtype}]: ")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,scalar", [
    (1, 2,  2.5),
    (1, 2, -2.5),
    (2, 2,  3.0),
])
def test_scalar_multiply_with_degenerate_interval_scalar_structural(
    dim, degree, scalar, dtype,
):
    """Real-only poly × degenerate Interval scalar. Routes through the
    `else` branch (line 152): real coeffs reflow into the interval
    block, then are multiplied. Result should match `s * p`
    structurally."""
    rng = np.random.default_rng(dim * 89 + degree * 31 + int(abs(scalar) * 100))
    p = _random_real_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    s_arr = jnp.asarray(scalar, dtype)
    s_intv = Interval(s_arr, s_arr)
    pr = ipoly.scalar_multiply(p, s_intv)
    expr, _ = _real_mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=degree, n_ulp=4, dtype=dtype,
        msg=f"scalar_multiply[degen-intv-scalar, dim={dim}, "
            f"degree={degree}, s={scalar}, dtype={dtype}]: ")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,power", [
    (1, 1, 2),
    (1, 2, 2),
    (2, 1, 2),
])
def test_integer_power_with_degenerate_interval_coeffs_structural(
    dim, degree, power, dtype,
):
    """integer_power(p, k) with p having degenerate interval coeffs.
    Routes through the interval-poly branches inside `integer_power`
    (and its bilinear chain). Result must equal `p**k` structurally."""
    rng = np.random.default_rng(dim * 97 + degree * 41 + power)
    p = _degenerate_mixed_poly(dim, degree, rng, scale=0.3, dtype=dtype)
    pr = ipoly.integer_power(p, power=power, dim=dim)
    expr, _ = _full_mip_to_sympy(p, dim)
    expected = sp.expand(expr**power)
    result_degree = degree * power
    n_ulp = _num_coeffs(dim, min(result_degree, 3)) * 8 + 16
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=result_degree, n_ulp=n_ulp,
        dtype=dtype,
        msg=f"integer_power[degen-intv, dim={dim}, "
            f"degree={degree}, k={power}, dtype={dtype}]: ")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim_inner,outer_deg,inner_deg", [
    (1, 2, 1),
    (1, 3, 2),
    (2, 2, 1),
])
def test_compose_with_degenerate_interval_outer_structural(
    dim_inner, outer_deg, inner_deg, dtype,
):
    """compose(outer, inner) where outer carries degenerate interval
    coeffs and inner is real-only. Tests outer's interval-branch
    routing inside compose_polynomials."""
    rng = np.random.default_rng(dim_inner * 101 + outer_deg * 7 + inner_deg)
    outer = _degenerate_mixed_poly(1, outer_deg, rng, scale=0.5, dtype=dtype)
    inner = _random_real_poly(dim_inner, inner_deg, rng, scale=0.3, dtype=dtype)
    pr = ipoly.compose_polynomials(outer, inner, dim_inner=dim_inner)
    outer_expr, outer_syms = _full_mip_to_sympy(outer, 1)
    inner_expr, inner_syms = _real_mip_to_sympy(inner, dim_inner)
    inner_zerod_expr = inner_expr - inner_expr.subs(
        {s: 0 for s in inner_syms})
    expected = sp.expand(outer_expr.subs(outer_syms[0], inner_zerod_expr))
    result_degree = outer_deg * inner_deg
    n_ulp = (outer_deg * inner_deg + 5) * 8
    _assert_mip_equals_sympy(
        pr, expected, dim_inner, expected_degree=result_degree, n_ulp=n_ulp,
        dtype=dtype,
        msg=f"compose[degen-outer-intv, dim_inner={dim_inner}, "
            f"outer_deg={outer_deg}, inner_deg={inner_deg}, "
            f"dtype={dtype}]: ")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim_inner,outer_deg,inner_deg", [
    (1, 2, 1),
    (1, 3, 2),
    (2, 2, 1),
])
def test_compose_with_degenerate_interval_inner_structural(
    dim_inner, outer_deg, inner_deg, dtype,
):
    """compose(outer, inner) where inner carries degenerate interval
    coeffs and outer is real-only. Tests inner's interval-branch
    routing through compose_polynomials and its bilinear inner path."""
    rng = np.random.default_rng(dim_inner * 103 + outer_deg * 11 + inner_deg)
    outer = _random_real_poly(1, outer_deg, rng, scale=0.5, dtype=dtype)
    inner = _degenerate_mixed_poly(dim_inner, inner_deg, rng, scale=0.3, dtype=dtype)
    pr = ipoly.compose_polynomials(outer, inner, dim_inner=dim_inner)
    outer_expr, outer_syms = _real_mip_to_sympy(outer, 1)
    inner_expr, inner_syms = _full_mip_to_sympy(inner, dim_inner)
    inner_zerod_expr = inner_expr - inner_expr.subs(
        {s: 0 for s in inner_syms})
    expected = sp.expand(outer_expr.subs(outer_syms[0], inner_zerod_expr))
    result_degree = outer_deg * inner_deg
    n_ulp = (outer_deg * inner_deg + 5) * 8
    _assert_mip_equals_sympy(
        pr, expected, dim_inner, expected_degree=result_degree, n_ulp=n_ulp,
        dtype=dtype,
        msg=f"compose[degen-inner-intv, dim_inner={dim_inner}, "
            f"outer_deg={outer_deg}, inner_deg={inner_deg}, "
            f"dtype={dtype}]: ")


# ─── 13. fully-mixed paths (intv × intv) ─────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,scalar", [
    (1, 2,  2.0),
    (1, 2, -2.0),
    (2, 2,  1.5),
])
def test_scalar_multiply_intv_scalar_intv_poly_structural(
    dim, degree, scalar, dtype,
):
    """Both inputs interval-bearing: degenerate-Interval scalar applied
    to a poly with degenerate-interval coeffs. Routes through the
    Interval-branch of `scalar_multiply` (line 152-155) where real
    coeffs reflow into the interval block, then `multiply` runs over
    the combined interval array."""
    rng = np.random.default_rng(dim * 109 + degree * 13 + int(abs(scalar) * 100))
    p = _degenerate_mixed_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    s_arr = jnp.asarray(scalar, dtype)
    s_intv = Interval(s_arr, s_arr)
    pr = ipoly.scalar_multiply(p, s_intv)
    expr, _ = _full_mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=degree, n_ulp=4, dtype=dtype,
        msg=f"scalar_multiply[intv×intv, dim={dim}, "
            f"degree={degree}, s={scalar}, dtype={dtype}]: ")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,non_zero_degree,scalar", [
    (1, 2, 0,  2.5),
    (1, 2, 1, -1.5),
    (2, 2, 0,  3.0),
])
def test_scalar_multiply_nonzero_coeffs_intv_poly_structural(
    dim, degree, non_zero_degree, scalar, dtype,
):
    """scalar_multiply_nonzero_coeffs with degenerate-intv poly + real
    scalar. Exercises the `else` branch at line 190 (n_zero_intv == 0,
    intv-coeffs all multiplied via interval_arithmetic.multiply)."""
    rng = np.random.default_rng(
        dim * 113 + degree * 17 + non_zero_degree * 5 + int(abs(scalar) * 100))
    p = _degenerate_mixed_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    # Zero out the real low-degree slots per precondition.
    exps = _exponents(dim, degree)
    n_real = p.num_real_coeffs
    real_total_deg = exps[:n_real].sum(axis=1)
    real_arr = np.asarray(p.real_coeffs).copy()
    real_arr[real_total_deg <= non_zero_degree, :] = 0.0
    p = MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray(real_arr, dtype),
        interval_coeffs=p.interval_coeffs,
        dim=dim,
    )
    pr = ipoly.scalar_multiply_nonzero_coeffs(
        p, jnp.asarray(scalar, dtype),
        non_zero_degree=non_zero_degree, dim=dim)
    expr, _ = _full_mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=degree, n_ulp=4, dtype=dtype,
        msg=f"scalar_multiply_nonzero_coeffs[intv-poly, dim={dim}, "
            f"degree={degree}, nz={non_zero_degree}, s={scalar}, "
            f"dtype={dtype}]: ")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,non_zero_degree,scalar", [
    (1, 2, 0,  2.5),
    (1, 2, 1, -1.5),
    (2, 2, 0,  3.0),
])
def test_scalar_multiply_nonzero_coeffs_intv_scalar_structural(
    dim, degree, non_zero_degree, scalar, dtype,
):
    """scalar_multiply_nonzero_coeffs with real poly + degenerate-Interval
    scalar. Exercises the Interval-scalar branch (line 191+): real
    coeffs reflow into intv-block, then multiplied."""
    rng = np.random.default_rng(
        dim * 127 + degree * 19 + non_zero_degree * 7 + int(abs(scalar) * 100))
    p = _zero_low_degree_real_poly(dim, degree, non_zero_degree, rng,
                                   dtype=dtype)
    s_arr = jnp.asarray(scalar, dtype)
    s_intv = Interval(s_arr, s_arr)
    pr = ipoly.scalar_multiply_nonzero_coeffs(
        p, s_intv, non_zero_degree=non_zero_degree, dim=dim)
    expr, _ = _real_mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=degree, n_ulp=4, dtype=dtype,
        msg=f"scalar_multiply_nonzero_coeffs[intv-scalar, dim={dim}, "
            f"degree={degree}, nz={non_zero_degree}, s={scalar}, "
            f"dtype={dtype}]: ")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim,degree,non_zero_degree,scalar", [
    (1, 2, 0,  2.5),
    (1, 2, 1, -1.5),
    (2, 2, 0,  3.0),
])
def test_scalar_multiply_nonzero_coeffs_intv_scalar_intv_poly_structural(
    dim, degree, non_zero_degree, scalar, dtype,
):
    """Fully-mixed: degenerate-Interval scalar × poly with degenerate
    interval coeffs. Routes through `scalar_multiply_nonzero_coeffs`'s
    Interval-scalar branch (line 191+) where lower-degree coeffs that
    are NOT skipped are reflowed into the interval block alongside the
    existing interval slots, then multiplied by the scalar."""
    rng = np.random.default_rng(
        dim * 137 + degree * 23 + non_zero_degree * 7 + int(abs(scalar) * 100))
    p = _degenerate_mixed_poly(dim, degree, rng, scale=0.5, dtype=dtype)
    # Zero out the real low-degree slots per precondition.
    exps = _exponents(dim, degree)
    n_real = p.num_real_coeffs
    real_total_deg = exps[:n_real].sum(axis=1)
    real_arr = np.asarray(p.real_coeffs).copy()
    real_arr[real_total_deg <= non_zero_degree, :] = 0.0
    p = MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray(real_arr, dtype),
        interval_coeffs=p.interval_coeffs,
        dim=dim,
    )
    s_arr = jnp.asarray(scalar, dtype)
    s_intv = Interval(s_arr, s_arr)
    pr = ipoly.scalar_multiply_nonzero_coeffs(
        p, s_intv, non_zero_degree=non_zero_degree, dim=dim)
    expr, _ = _full_mip_to_sympy(p, dim)
    expected = sp.expand(sp.nsimplify(scalar, rational=False) * expr)
    _assert_mip_equals_sympy(
        pr, expected, dim, expected_degree=degree, n_ulp=4, dtype=dtype,
        msg=f"scalar_multiply_nonzero_coeffs[intv-scalar×intv-poly, "
            f"dim={dim}, degree={degree}, "
            f"nz={non_zero_degree}, s={scalar}, dtype={dtype}]: ")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim_inner,outer_deg,inner_deg", [
    (1, 2, 1),
    (1, 3, 2),
    (2, 2, 1),
])
def test_compose_intv_outer_intv_inner_structural(
    dim_inner, outer_deg, inner_deg, dtype,
):
    """compose(outer, inner): both polys carry degenerate interval
    coeffs. Exercises the fully-mixed compose path."""
    rng = np.random.default_rng(
        dim_inner * 131 + outer_deg * 23 + inner_deg)
    outer = _degenerate_mixed_poly(1, outer_deg, rng, scale=0.5, dtype=dtype)
    inner = _degenerate_mixed_poly(dim_inner, inner_deg, rng, scale=0.3, dtype=dtype)
    pr = ipoly.compose_polynomials(outer, inner, dim_inner=dim_inner)
    outer_expr, outer_syms = _full_mip_to_sympy(outer, 1)
    inner_expr, inner_syms = _full_mip_to_sympy(inner, dim_inner)
    inner_zerod_expr = inner_expr - inner_expr.subs(
        {s: 0 for s in inner_syms})
    expected = sp.expand(outer_expr.subs(outer_syms[0], inner_zerod_expr))
    result_degree = outer_deg * inner_deg
    n_ulp = (outer_deg * inner_deg + 5) * 8
    _assert_mip_equals_sympy(
        pr, expected, dim_inner, expected_degree=result_degree, n_ulp=n_ulp,
        dtype=dtype,
        msg=f"compose[intv-outer×intv-inner, dim_inner={dim_inner}, "
            f"outer_deg={outer_deg}, inner_deg={inner_deg}, "
            f"dtype={dtype}]: ")


# ─── 14. pytree round-trip (interval coeffs + basis tag) ─────────────


@pytest.mark.parametrize("dim,degree", [
    (1, 2), (2, 2), (3, 2),
])
def test_pytree_roundtrip_interval_coeffs(dim, degree):
    """Pytree flatten/unflatten preserves real coeffs, interval coeffs,
    AND the basis tag for a MIP with degree-N interval coeffs."""
    import jax
    rng = np.random.default_rng(dim * 53 + degree)
    p = _random_mixed_poly(dim, degree, rng, intv_radius=0.05)
    flat, treedef = jax.tree_util.tree_flatten(p)
    p2 = jax.tree_util.tree_unflatten(treedef, flat)
    assert p2.basis == p.basis
    assert_close(p2.real_coeffs, np.asarray(p.real_coeffs), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)
    assert_close(p2.interval_coeffs.lower,
                 np.asarray(p.interval_coeffs.lower), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)
    assert_close(p2.interval_coeffs.upper,
                 np.asarray(p.interval_coeffs.upper), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)
