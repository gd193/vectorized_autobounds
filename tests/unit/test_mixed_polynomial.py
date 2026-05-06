"""Unit tests for jnp_bounds.mixed_polynomials_arithmetic.

Tolerance discipline (see tests/_helpers.py):
  - eval over a degree-D polynomial with K coeffs → n_ulp = K (worst case
    accumulation: K mults + K-1 adds).
  - add: coefficient-wise, 1 add per element → n_ulp=1.
  - integer_power(p, n): poly multiplication accumulates, depth ~n × deg(p).
  - compose / scalar_multiply: depth grows with poly degree.
  - Bracket validity (lower ≤ truth ≤ upper) → n_ulp=2 (1 for the
    construction, 1 for the eval).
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

from tests._helpers import assert_close, assert_brackets, assert_dtype


# ─── helpers ─────────────────────────────────────────────────────────


def _arr(x, dtype=jnp.float32):
    return jnp.asarray(x, dtype=dtype)


def _make_real_poly_1d(coeffs, dtype=jnp.float32):
    """MIP with all-real coeffs over dim=1, monomial. coeffs in
    increasing degree."""
    real = _arr([[c] for c in coeffs], dtype)
    empty = _arr(np.empty((0, 1)), dtype)
    return MixedIntervalPolynomial.create(
        real_coeffs=real,
        interval_coeffs=Interval(empty, empty),
        dim=1
    )


def _make_quad_with_interval_remainder_1d(c0, c1, lo, hi, dtype=jnp.float32):
    """deg=2 MIP over dim=1: real=[c0, c1], interval=[[lo, hi]]."""
    real = _arr([[c0], [c1]], dtype)
    intv = Interval(_arr([[lo]], dtype), _arr([[hi]], dtype))
    return MixedIntervalPolynomial.create(
        real_coeffs=real, interval_coeffs=intv, dim=1)


# ─── construction / pytree round-trip ────────────────────────────────


def test_create_default_basis_is_monomial():
    p = _make_real_poly_1d([1.0, 2.0, 3.0])
    assert p.basis == "monomial"


def test_create_returns_correct_num_coeffs():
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
    assert_close(p2.real_coeffs, np.asarray(p.real_coeffs), n_ulp=0,
                 abs_floor=np.finfo(np.float32).tiny)


# ─── eval ────────────────────────────────────────────────────────────


def test_eval_real_only_univariate():
    """p(x) = 1 + 2x + 3x² at x=2: 1 + 4 + 12 = 17.

    Eval: K=3 coeffs × (power + mult + accumulate). Power x² involves 1
    mult, then mul by coeff (1 mult), then accumulate (1 add). Total ops
    per coeff ~3, plus accumulation across 3 coeffs = ~K ulps. n_ulp=3."""
    p = _make_real_poly_1d([1.0, 2.0, 3.0])
    r = ipoly.eval(p, _arr([2.0]))
    val = r.lower if isinstance(r, Interval) else r
    assert_close(val, np.float32([17.0]), n_ulp=3)


def test_eval_mixed_real_and_interval_brackets_truth():
    """p(x) = 1 + 2x + [-1, 3]x² at x=2:
    truth_lo = 1 + 4 + 4×-1 = 1; truth_hi = 1 + 4 + 4×3 = 17."""
    p = _make_quad_with_interval_remainder_1d(1.0, 2.0, -1.0, 3.0)
    r = ipoly.eval(p, _arr([2.0]))
    assert isinstance(r, Interval)
    assert_close(r.lower, np.float32([1.0]), n_ulp=3)
    assert_close(r.upper, np.float32([17.0]), n_ulp=3)


# ─── add ─────────────────────────────────────────────────────────────


def test_add_two_real_polys_same_degree():
    """Coefficient-wise add: 1 add per coeff."""
    a = _make_real_poly_1d([1.0, 2.0, 3.0])
    b = _make_real_poly_1d([4.0, 5.0, 6.0])
    r = ipoly.add(a, b, dim=1)
    assert_close(r.real_coeffs, np.float32([[5.0], [7.0], [9.0]]), n_ulp=1)


def test_add_two_real_polys_different_degree():
    """Lower-deg poly's coeffs add into the higher-deg's first slots."""
    a = _make_real_poly_1d([1.0, 2.0, 3.0])
    b = _make_real_poly_1d([10.0, 20.0])
    r = ipoly.add(a, b, dim=1)
    assert_close(r.real_coeffs, np.float32([[11.0], [22.0], [3.0]]), n_ulp=1)


def test_add_with_interval_coefficient_brackets_truth():
    """Real coeffs sum, interval coeffs add: [-1, 1] + [-0.5, 0.5] = [-1.5, 1.5]."""
    a = _make_quad_with_interval_remainder_1d(1.0, 2.0, -1.0, 1.0)
    b = _make_quad_with_interval_remainder_1d(0.5, 0.5, -0.5, 0.5)
    r = ipoly.add(a, b, dim=1)
    assert_close(r.real_coeffs, np.float32([[1.5], [2.5]]), n_ulp=1)
    assert_close(r.interval_coeffs.lower, np.float32([[-1.5]]), n_ulp=1)
    assert_close(r.interval_coeffs.upper, np.float32([[1.5]]), n_ulp=1)


# ─── scalar_multiply ─────────────────────────────────────────────────


def test_scalar_multiply_positive():
    """1 mult per coeff. Positive scalar: orientation preserved."""
    p = _make_quad_with_interval_remainder_1d(1.0, 2.0, -1.0, 3.0)
    r = ipoly.scalar_multiply(p, _arr(2.0))
    assert_close(r.real_coeffs, np.float32([[2.0], [4.0]]), n_ulp=1)
    assert_close(r.interval_coeffs.lower, np.float32([[-2.0]]), n_ulp=1)
    assert_close(r.interval_coeffs.upper, np.float32([[6.0]]), n_ulp=1)


def test_scalar_multiply_negative_swaps_interval():
    """[-1, 3] × -2 = [-6, 2] (lower/upper swap from sign flip)."""
    p = _make_quad_with_interval_remainder_1d(1.0, 2.0, -1.0, 3.0)
    r = ipoly.scalar_multiply(p, _arr(-2.0))
    assert_close(r.real_coeffs, np.float32([[-2.0], [-4.0]]), n_ulp=1)
    assert_close(r.interval_coeffs.lower, np.float32([[-6.0]]), n_ulp=1)
    assert_close(r.interval_coeffs.upper, np.float32([[2.0]]), n_ulp=1)


# ─── integer_power ───────────────────────────────────────────────────


def test_integer_power_by_zero_returns_constant_one():
    """p^0 = 1 for any p. Bit-precise (no arithmetic on coeffs)."""
    p = _make_real_poly_1d([1.0, 2.0])
    r = ipoly.integer_power(p, power=0, dim=1)
    val = ipoly.eval(r, _arr([0.0]))
    val_arr = val.lower if isinstance(val, Interval) else val
    assert_close(val_arr, np.float32([1.0]), n_ulp=1)


def test_integer_power_squared_real_poly():
    """(1 + 2x)^2 = 1 + 4x + 4x². At x=0.5: 4. At x=1: 9.

    integer_power performs poly multiplication; deg(p)=1, ^2 → deg-2.
    Each output coeff is a sum over k_vecs (combinatorial expansion),
    accumulating ~deg+1 = 2 mult-add chains per output coeff. Plus eval
    over K=3 coeffs ≈ 3 ulps. Combined: ~5 ulps."""
    p = _make_real_poly_1d([1.0, 2.0])
    r = ipoly.integer_power(p, power=2, dim=1)
    val = ipoly.eval(r, _arr([0.5]))
    val_arr = val.lower if isinstance(val, Interval) else val
    assert_close(val_arr, np.float32([4.0]), n_ulp=5)
    val = ipoly.eval(r, _arr([1.0]))
    val_arr = val.lower if isinstance(val, Interval) else val
    assert_close(val_arr, np.float32([9.0]), n_ulp=5)


def test_integer_power_dtype_pinned():
    """fp32 input must produce fp32 output (the `new_coeff = jnp.array(1.0)`
    leak class fixed in 6be2601)."""
    p = _make_real_poly_1d([1.0, 2.0], dtype=jnp.float32)
    r = ipoly.integer_power(p, power=2, dim=1)
    assert_dtype(r.real_coeffs, jnp.float32)


# ─── enclose_in_trust_region ─────────────────────────────────────────


def test_enclose_in_trust_region_truncates_to_max_degree():
    """A real cubic poly truncated to max_degree=2 must enclose the
    true value at any x in the trust region. Validity check: bound
    must bracket truth at 20 sampled points.

    Construction depth: ~3 (truncation involves degree-2 sum + degree-3
    interval bound). Eval: K=3 coeffs. Bracket slop: 6 ulps total."""
    real = _arr([[1.0], [2.0], [3.0], [4.0]])
    empty = _arr(np.empty((0, 1)))
    p = MixedIntervalPolynomial.create(
        real_coeffs=real,
        interval_coeffs=Interval(empty, empty),
        dim=1
    )
    tr = Interval(_arr([-0.1]), _arr([0.1]))
    r = ipoly.enclose_in_trust_region(p, tr, max_degree=2)
    assert r.num_coeffs == 3

    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.uniform(-0.1, 0.1)
        truth = 1.0 + 2.0*x + 3.0*x**2 + 4.0*x**3
        bound = ipoly.eval(r, _arr([x]))
        assert_brackets(bound, np.float32([truth]), n_ulp=6)


# ─── compose_polynomials (validity sampling) ─────────────────────────


def test_compose_polynomials_real_real_brackets_truth():
    """compose_polynomials zeros out the inner's constant term — Taylor
    convention. Effective inner: 0 + 0.5x = 0.5x. Composed:
        outer(0.5x) = 1 + 2*(0.5x) + 3*(0.5x)² = 1 + x + 0.75x².

    Bracket slop: composition + eval ≈ 5 ulps."""
    outer = _make_real_poly_1d([1.0, 2.0, 3.0])
    inner = _make_real_poly_1d([0.5, 0.5])
    r = ipoly.compose_polynomials(outer, inner, dim_inner=1)

    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.uniform(-1.0, 1.0)
        truth = 1.0 + x + 0.75 * x**2
        bound = ipoly.eval(r, _arr([x]))
        assert_brackets(bound, np.float32([truth]), n_ulp=5)


def test_compose_polynomials_dtype_preserved():
    outer = _make_real_poly_1d([1.0, 2.0, 3.0], dtype=jnp.float32)
    inner = _make_real_poly_1d([0.5, 0.5], dtype=jnp.float32)
    r = ipoly.compose_polynomials(outer, inner, dim_inner=1)
    assert_dtype(r.real_coeffs, jnp.float32)
    if r.num_interval_coeffs > 0:
        assert_dtype(r.interval_coeffs.lower, jnp.float32)


# ─── multiply_interval_polynomials ───────────────────────────────────
#
# This op has a known slot-assignment bug in
# `mixed_polynomials_arithmetic.arbitrary_bilinear` (line ~308):
# pair-routing uses `flat < min_num_real_coeffs` instead of
# `inverse_indices_tuple[flat] < min_num_real_coeffs`. Result: the
# returned polynomial does not equal `pa(x) * pb(x)` for cases where
# pair (i, j) maps to a real-degree slot but lies past `flat=2` in
# bilinear-pair order.
#
# Validity tests for this op live in
# `tests/unit/test_polynomial_validity.py` marked `@pytest.mark.xfail`,
# plus a regression test that locks in the current buggy value. The
# smoke test that previously lived here was a no-op cheat that did
# nothing the xfail tests don't already cover. Removed.
