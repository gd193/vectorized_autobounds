"""Validity tests for mixed_polynomials_arithmetic ops.

Existing test_mixed_polynomial.py covers construction + a few specific
cases at dim=1. This file extends to:

  - multivariate (dim ∈ {1, 2, 3}) coverage
  - random-sampling validity for each op
  - polynomials with interval coefficients (not just real-only)

Validity pattern: build polynomial(s) with random coefficients, sample
N points x ∈ trust_region, assert the enclosure brackets the truth at
each sample. Per-element ulp-scaled tolerance via assert_brackets.

No Hypothesis — fixed-seed `np.random.default_rng` + pytest
parameterize over (dim, degree) is cleaner than strategy plumbing for
polynomial coefficients.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax.numpy as jnp
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_exponents_cache,
    dim_degree_to_coeff_len_cache,
)

from tests._helpers import assert_brackets, assert_close, assert_dtype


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
    the direct monomial sum at x. eval uses interval-arithmetic
    accumulation internally, so the result is an Interval bracketing
    the (real) truth, not equal to it."""
    rng = np.random.default_rng(dim * 100 + degree)
    p = _random_real_poly(dim, degree, rng)
    samples = _sample_box(-0.5, 0.5, n_samples, rng, dim)
    n_ulp = _num_real_coeffs(dim, degree) * 4 + 4
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(p, jnp.asarray(x))
        truth = _eval_truth_real(p, x)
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


# ─── 2. add validity ──────────────────────────────────────────────────


@pytest.mark.parametrize("dim,degree", [
    (1, 1), (1, 2), (2, 2), (3, 2),
])
def test_add_validity(dim, degree):
    """∀ x: add(pa, pb)(x) brackets pa(x) + pb(x) at midpoint corner."""
    rng = np.random.default_rng(dim * 7 + degree)
    pa = _random_mixed_poly(dim, degree, rng, intv_radius=0.05)
    pb = _random_mixed_poly(dim, degree, rng, intv_radius=0.05)
    pr = ipoly.add(pa, pb, dim=dim)
    samples = _sample_box(-0.3, 0.3, 30, rng, dim)
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(pr, jnp.asarray(x))
        truth = _eval_truth_at_corner(pa, x, "midpoint") + \
                _eval_truth_at_corner(pb, x, "midpoint")
        # add: 2× the eval depth
        n_ulp = (_num_coeffs(dim, degree) * 2 + 4) * 2
        tol = n_ulp * np.finfo(np.float32).eps * max(abs(truth), 1.0)
        assert bound_lo - tol <= truth <= bound_hi + tol, (
            f"dim={dim}, degree={degree}: midpoint truth not bracketed")


# ─── 3. scalar_multiply validity ─────────────────────────────────────


@pytest.mark.parametrize("dim,degree,scalar", [
    (1, 2,  2.5),
    (1, 2, -2.5),
    (2, 2,  3.0),
    (3, 2, -1.5),
])
def test_scalar_multiply_validity(dim, degree, scalar):
    """scalar_multiply(p, s)(x) brackets s * p(x) at midpoint corner."""
    rng = np.random.default_rng(dim * 13 + degree + int(abs(scalar) * 100))
    p = _random_mixed_poly(dim, degree, rng, intv_radius=0.05)
    pr = ipoly.scalar_multiply(p, jnp.asarray(scalar, dtype=jnp.float32))
    samples = _sample_box(-0.3, 0.3, 30, rng, dim)
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(pr, jnp.asarray(x))
        truth = scalar * _eval_truth_at_corner(p, x, "midpoint")
        n_ulp = _num_coeffs(dim, degree) * 2 + 4
        tol = n_ulp * np.finfo(np.float32).eps * max(abs(truth), 1.0)
        assert bound_lo - tol <= truth <= bound_hi + tol, (
            f"dim={dim}, degree={degree}, s={scalar}: scaled truth not bracketed")


# ─── 4. integer_power validity ───────────────────────────────────────


@pytest.mark.parametrize("dim,degree,power", [
    (1, 1, 2), (1, 1, 3),
    (1, 2, 2),
    (2, 1, 2),
])
def test_integer_power_validity(dim, degree, power):
    """integer_power(p, k)(x) brackets p(x)^k at midpoint corner."""
    rng = np.random.default_rng(dim * 17 + degree * 100 + power)
    p = _random_real_poly(dim, degree, rng, scale=0.3)
    pr = ipoly.integer_power(p, power=power, dim=dim)
    samples = _sample_box(-0.3, 0.3, 30, rng, dim)
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(pr, jnp.asarray(x))
        truth = _eval_truth_real(p, x) ** power
        # integer_power expansion + eval depth
        result_degree = degree * power
        n_ulp = _num_coeffs(dim, min(result_degree, 3)) * 2 + 8
        tol = n_ulp * np.finfo(np.float32).eps * max(abs(truth), 1.0)
        assert bound_lo - tol <= truth <= bound_hi + tol, (
            f"dim={dim}, degree={degree}, power={power}: "
            f"truth={truth} not in [{bound_lo}, {bound_hi}]")


# ─── 5. compose_polynomials validity ─────────────────────────────────


@pytest.mark.parametrize("dim_inner,outer_deg,inner_deg", [
    (1, 2, 1),
    (1, 3, 2),
    (2, 2, 1),
    (3, 2, 1),
    (3, 2, 2),
])
def test_compose_real_real_validity(dim_inner, outer_deg, inner_deg):
    """Real-only outer ∘ real-only inner: compose(outer, inner)(x)
    brackets outer(inner_zerod(x)) where inner_zerod has constant=0.

    compose_polynomials zeroes inner's constant term per the Taylor
    convention (autobounds.pdf §2.3.2 eq. 2.19); truth must match."""
    rng = np.random.default_rng(dim_inner * 23 + outer_deg * 7 + inner_deg)
    outer = _random_real_poly(1, outer_deg, rng, scale=0.5)
    inner = _random_real_poly(dim_inner, inner_deg, rng, scale=0.3)
    pr = ipoly.compose_polynomials(outer, inner, dim_inner=dim_inner)

    # Build inner_zerod: same as inner but real_coeffs[0] = 0
    inner_zerod_real = np.asarray(inner.real_coeffs).copy()
    inner_zerod_real[0] = 0.0
    inner_zerod = MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray(inner_zerod_real),
        interval_coeffs=inner.interval_coeffs,
        dim=dim_inner,
    )

    samples = _sample_box(-0.2, 0.2, 30, rng, dim_inner)
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(pr, jnp.asarray(x))
        inner_value = _eval_truth_real(inner_zerod, x)
        truth = _eval_truth_real(outer, np.array([inner_value]))
        # Compose ~ outer_deg * inner_deg products + accumulation
        n_ulp = (outer_deg * inner_deg + 5) * 4
        tol = n_ulp * np.finfo(np.float32).eps * max(abs(truth), 1.0)
        assert bound_lo - tol <= truth <= bound_hi + tol, (
            f"dim_inner={dim_inner}, outer_deg={outer_deg}, "
            f"inner_deg={inner_deg}: truth={truth} not in "
            f"[{bound_lo}, {bound_hi}]")


# ─── 6. enclose_in_trust_region validity ─────────────────────────────


@pytest.mark.parametrize("dim,full_degree,max_degree", [
    (1, 3, 2),
    (1, 4, 2),
    (2, 3, 2),
    (3, 3, 2),
])
def test_enclose_in_trust_region_validity(dim, full_degree, max_degree):
    """enclose_in_trust_region(p, tr, max_degree) must enclose p over
    the entire trust region, even after truncation."""
    rng = np.random.default_rng(dim * 31 + full_degree * 5 + max_degree)
    p = _random_real_poly(dim, full_degree, rng, scale=0.5)
    radius = 0.1
    tr = Interval(jnp.full((dim,), -radius, dtype=jnp.float32),
                  jnp.full((dim,),  radius, dtype=jnp.float32))
    pr = ipoly.enclose_in_trust_region(p, tr, max_degree=max_degree)
    samples = _sample_box(-radius, radius, 50, rng, dim)
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(pr, jnp.asarray(x))
        truth = _eval_truth_real(p, x)
        n_ulp = _num_coeffs(dim, full_degree) * 4 + 8
        tol = n_ulp * np.finfo(np.float32).eps * max(abs(truth), 1.0)
        assert bound_lo - tol <= truth <= bound_hi + tol, (
            f"dim={dim}, full_deg={full_degree}, max_deg={max_degree}: "
            f"truncated bound doesn't enclose truth at x={x}")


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
           "remove xfail once fixed",
    strict=True,
)
@pytest.mark.parametrize("dim,degree", [
    (1, 1), (1, 2), (2, 1),
])
def test_multiply_interval_polynomials_validity_xfail(dim, degree):
    """Once the slot-assignment bug is fixed, this validity contract
    should hold: ∀ x ∈ trust_region, multiply(pa, pb)(x) brackets
    pa(x) * pb(x) for real-only inputs. Currently fails because the
    function returns a polynomial whose coefficients land in the wrong
    monomial slots."""
    rng = np.random.default_rng(dim * 41 + degree)
    pa = _random_real_poly(dim, degree, rng, scale=0.4)
    pb = _random_real_poly(dim, degree, rng, scale=0.4)
    pr = ipoly.multiply_interval_polynomials(pa, pb, dim=dim)
    samples = _sample_box(-0.2, 0.2, 30, rng, dim)
    for x in samples:
        bound_lo, bound_hi = _eval_bound_at(pr, jnp.asarray(x))
        truth = _eval_truth_real(pa, x) * _eval_truth_real(pb, x)
        n_ulp = _num_coeffs(dim, min(degree * 2, 3)) * 4 + 8
        _assert_bracket(bound_lo, bound_hi, truth, n_ulp,
                        msg=f"dim={dim}, degree={degree}: ")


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
