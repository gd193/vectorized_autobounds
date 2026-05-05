"""Unit tests for jnp_bounds.mixed_polynomials_arithmetic.

Each polynomial op is checked against either an explicit closed form
(for univariate cases) or against numerical sampling — given a polynomial
representation, evaluate at random points and compare to a reference
direct numpy/jnp evaluation.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import jax.numpy as jnp
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval, MixedIntervalPolynomial


# ─── helpers ─────────────────────────────────────────────────────────


def _arr(x, dtype=jnp.float32):
    return jnp.asarray(x, dtype=dtype)


def _close(a, b, atol=None):
    """Dtype-aware closeness — tolerance scales with magnitude × ulp of
    the worse-dtype operand. Fixed atol still works if explicitly passed."""
    a_np = np.asarray(a)
    b_np = np.asarray(b)
    if atol is None:
        eps = max(np.finfo(a_np.dtype).eps if np.issubdtype(a_np.dtype, np.floating) else 0,
                  np.finfo(b_np.dtype).eps if np.issubdtype(b_np.dtype, np.floating) else 0)
        scale = max(np.max(np.abs(a_np)), np.max(np.abs(b_np)), 1.0)
        atol = max(eps * scale * 8, np.finfo(np.float32).tiny)
    return np.allclose(a_np, b_np, atol=atol)


def _make_real_poly_1d(coeffs, dtype=jnp.float32):
    """Build MIP with all-real coeffs of shape (k, 1) over dim=1, monomial.
    coeffs is in increasing degree: [c0, c1, c2, ...]"""
    k = len(coeffs)
    real = _arr([[c] for c in coeffs], dtype)
    empty = _arr(np.empty((0, 1)), dtype)
    return MixedIntervalPolynomial.create(
        real_coeffs=real,
        interval_coeffs=Interval(empty, empty),
        dim=1
    )


def _make_quad_with_interval_remainder_1d(c0, c1, lo, hi, dtype=jnp.float32):
    """deg=2 MIP over dim=1, monomial: real=[c0, c1], interval=[[lo, hi]]."""
    real = _arr([[c0], [c1]], dtype)
    intv = Interval(_arr([[lo]], dtype), _arr([[hi]], dtype))
    return MixedIntervalPolynomial.create(
        real_coeffs=real, interval_coeffs=intv, dim=1)


# ─── construction / pytree round-trip ────────────────────────────────


def test_create_default_basis_is_monomial():
    p = _make_real_poly_1d([1.0, 2.0, 3.0])
    assert p.basis == "monomial"


def test_create_returns_correct_num_coeffs():
    """Smoke: real + interval shapes propagate to num_real / num_interval / num_coeffs."""
    real = _arr([[1.0], [2.0]])
    empty = _arr(np.empty((0, 1)))
    p = MixedIntervalPolynomial.create(
        real_coeffs=real, interval_coeffs=Interval(empty, empty), dim=1)
    assert p.num_coeffs == 2
    assert p.num_real_coeffs == 2
    assert p.num_interval_coeffs == 0


def test_pytree_roundtrip_preserves_basis():
    import jax
    p = _make_real_poly_1d([1.0, 2.0])
    flat, treedef = jax.tree_util.tree_flatten(p)
    p2 = jax.tree_util.tree_unflatten(treedef, flat)
    assert p2.basis == p.basis
    assert _close(p2.real_coeffs, p.real_coeffs)


# ─── eval ────────────────────────────────────────────────────────────


def test_eval_real_only_univariate():
    """p(x) = 1 + 2x + 3x² evaluated at x=2 should be 1 + 4 + 12 = 17."""
    p = _make_real_poly_1d([1.0, 2.0, 3.0])
    r = ipoly.eval(p, _arr([2.0]))
    # Eval may return Interval (when poly has interval coeffs) or array.
    val = r.lower if isinstance(r, Interval) else r
    assert _close(val, [17.0])


def test_eval_mixed_real_and_interval_brackets_truth():
    """p(x) = c0 + c1*x + [lo, hi]*x²
    At x=2: bracket = c0 + 2*c1 + 4*[lo, hi] = [c0 + 2*c1 + 4*lo,
    c0 + 2*c1 + 4*hi]."""
    p = _make_quad_with_interval_remainder_1d(1.0, 2.0, -1.0, 3.0)
    r = ipoly.eval(p, _arr([2.0]))
    expected_lo = 1.0 + 2.0 * 2.0 + 4.0 * -1.0
    expected_hi = 1.0 + 2.0 * 2.0 + 4.0 * 3.0
    assert isinstance(r, Interval)
    assert _close(r.lower, [expected_lo])
    assert _close(r.upper, [expected_hi])


# ─── add ─────────────────────────────────────────────────────────────


def test_add_two_real_polys_same_degree():
    a = _make_real_poly_1d([1.0, 2.0, 3.0])
    b = _make_real_poly_1d([4.0, 5.0, 6.0])
    r = ipoly.add(a, b, dim=1)
    # Coefficient-wise sum
    assert _close(r.real_coeffs, [[5.0], [7.0], [9.0]])


def test_add_two_real_polys_different_degree():
    a = _make_real_poly_1d([1.0, 2.0, 3.0])  # deg=2
    b = _make_real_poly_1d([10.0, 20.0])     # deg=1
    r = ipoly.add(a, b, dim=1)
    # Lower-deg poly's coeffs add into the higher-deg poly's first slots.
    assert _close(r.real_coeffs, [[11.0], [22.0], [3.0]])


def test_add_with_interval_coefficient_brackets_truth():
    a = _make_quad_with_interval_remainder_1d(1.0, 2.0, -1.0, 1.0)
    b = _make_quad_with_interval_remainder_1d(0.5, 0.5, -0.5, 0.5)
    r = ipoly.add(a, b, dim=1)
    # Real coeffs: sum
    assert _close(r.real_coeffs, [[1.5], [2.5]])
    # Interval coeffs: intervals add → [-1.5, 1.5]
    assert _close(r.interval_coeffs.lower, [[-1.5]])
    assert _close(r.interval_coeffs.upper, [[1.5]])


# ─── scalar_multiply ─────────────────────────────────────────────────


def test_scalar_multiply_positive():
    p = _make_quad_with_interval_remainder_1d(1.0, 2.0, -1.0, 3.0)
    r = ipoly.scalar_multiply(p, _arr(2.0))
    # All coeffs * 2; positive scalar preserves interval orientation.
    assert _close(r.real_coeffs, [[2.0], [4.0]])
    assert _close(r.interval_coeffs.lower, [[-2.0]])
    assert _close(r.interval_coeffs.upper, [[6.0]])


def test_scalar_multiply_negative_swaps_interval():
    p = _make_quad_with_interval_remainder_1d(1.0, 2.0, -1.0, 3.0)
    r = ipoly.scalar_multiply(p, _arr(-2.0))
    assert _close(r.real_coeffs, [[-2.0], [-4.0]])
    # interval [-1, 3] * -2 = [-6, 2]
    assert _close(r.interval_coeffs.lower, [[-6.0]])
    assert _close(r.interval_coeffs.upper, [[2.0]])


# ─── integer_power ───────────────────────────────────────────────────


def test_integer_power_by_zero_returns_constant_one():
    p = _make_real_poly_1d([1.0, 2.0])
    r = ipoly.integer_power(p, power=0, dim=1)
    # p^0 = 1 (constant). The result should encode constant 1.
    val = ipoly.eval(r, _arr([0.0]))
    val_arr = val.lower if isinstance(val, Interval) else val
    assert _close(val_arr, [1.0])


def test_integer_power_squared_real_poly():
    """(1 + 2x)^2 = 1 + 4x + 4x². Evaluate to confirm."""
    p = _make_real_poly_1d([1.0, 2.0])
    r = ipoly.integer_power(p, power=2, dim=1)
    # Sample: (1 + 2*0.5)^2 = 4
    val = ipoly.eval(r, _arr([0.5]))
    val_arr = val.lower if isinstance(val, Interval) else val
    assert _close(val_arr, [4.0])
    # Sample: (1 + 2*1)^2 = 9
    val = ipoly.eval(r, _arr([1.0]))
    val_arr = val.lower if isinstance(val, Interval) else val
    assert _close(val_arr, [9.0])


def test_integer_power_dtype_pinned():
    """fp32 input produces fp32 output, even under x64=True (the
    `new_coeff = jnp.array(1.0)` leak class)."""
    p = _make_real_poly_1d([1.0, 2.0], dtype=jnp.float32)
    r = ipoly.integer_power(p, power=2, dim=1)
    assert r.real_coeffs.dtype == jnp.float32


# ─── enclose_in_trust_region ─────────────────────────────────────────


def test_enclose_in_trust_region_truncates_to_max_degree():
    """A real cubic poly truncated to max_degree=2 should have its
    degree-3 contribution absorbed into the interval-coeff slot."""
    # p(x) = 1 + 2x + 3x² + 4x³  on trust region [-0.1, 0.1]
    real = _arr([[1.0], [2.0], [3.0], [4.0]])
    empty = _arr(np.empty((0, 1)))
    p = MixedIntervalPolynomial.create(
        real_coeffs=real,
        interval_coeffs=Interval(empty, empty),
        dim=1
    )
    tr = Interval(_arr([-0.1]), _arr([0.1]))
    r = ipoly.enclose_in_trust_region(p, tr, max_degree=2)
    # Result should be a deg=2 poly
    assert r.num_coeffs == 3  # (1, 1) deg=2 = 3 coefficients
    # Validity check: sample x in trust region, evaluate full poly vs
    # truncated bound.
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.uniform(-0.1, 0.1)
        # Original full poly at x
        truth = 1.0 + 2.0*x + 3.0*x**2 + 4.0*x**3
        # Truncated bound at x
        bound = ipoly.eval(r, _arr([x]))
        bound_lo = float(np.asarray(bound.lower).flatten()[0])
        bound_hi = float(np.asarray(bound.upper).flatten()[0])
        assert bound_lo - 1e-5 <= truth <= bound_hi + 1e-5, (
            f"x={x}: truth={truth}, bound=[{bound_lo}, {bound_hi}]")


# ─── compose_polynomials (validity sampling) ─────────────────────────


def test_compose_polynomials_real_real_brackets_truth():
    """compose_polynomials zeros out the inner polynomial's constant term
    before composing — the constant is treated as already-extracted (the
    Taylor-enclosure convention). So the effective inner is:
        inner_zerod(x) = 0 + 0.5*x = 0.5*x
    composed with outer(y) = 1 + 2y + 3y²:
        outer(inner_zerod(x)) = 1 + 2*(0.5x) + 3*(0.5x)²
                              = 1 + x + 0.75x²
    """
    outer = _make_real_poly_1d([1.0, 2.0, 3.0])
    inner = _make_real_poly_1d([0.5, 0.5])  # constant 0.5 will be zeroed
    r = ipoly.compose_polynomials(outer, inner, dim_inner=1)

    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.uniform(-1.0, 1.0)
        truth = 1.0 + x + 0.75 * x**2  # outer(0.5x), per zero-constant rule
        bound = ipoly.eval(r, _arr([x]))
        if isinstance(bound, Interval):
            lo = float(np.asarray(bound.lower).flatten()[0])
            hi = float(np.asarray(bound.upper).flatten()[0])
        else:
            lo = hi = float(np.asarray(bound).flatten()[0])
        assert lo - 1e-4 <= truth <= hi + 1e-4, (
            f"x={x}: truth={truth}, bound=[{lo}, {hi}]")


def test_compose_polynomials_dtype_preserved():
    outer = _make_real_poly_1d([1.0, 2.0, 3.0], dtype=jnp.float32)
    inner = _make_real_poly_1d([0.5, 0.5], dtype=jnp.float32)
    r = ipoly.compose_polynomials(outer, inner, dim_inner=1)
    assert r.real_coeffs.dtype == jnp.float32
    if r.num_interval_coeffs > 0:
        assert r.interval_coeffs.lower.dtype == jnp.float32


# ─── multiply_interval_polynomials ───────────────────────────────────


def test_multiply_interval_polynomials_smoke():
    """multiply_interval_polynomials runs and returns a higher-degree poly.

    Note: this op has surprising semantics (the result encodes the
    product structure but with Taylor-enclosure handling of the
    constant-vs-interval split that doesn't match a naive (a*b)
    polynomial expansion). Treat it as a smoke check until the contract
    is documented; semantic verification belongs in an integration test
    against a reference compose-style implementation.
    """
    a = _make_real_poly_1d([1.0, 2.0])
    b = _make_real_poly_1d([3.0, -1.0])
    r = ipoly.multiply_interval_polynomials(a, b, dim=1)
    # Smoke: ran, returned a poly with a shape consistent with degree-2
    # output (univariate deg=2 has 3 coeffs).
    assert r.num_coeffs == 3
    # Smoke: dtype preserved
    assert r.real_coeffs.dtype == jnp.float32
