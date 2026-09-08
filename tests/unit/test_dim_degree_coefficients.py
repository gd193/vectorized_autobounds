"""Unit tests for ``jnp_bounds.utils.dim_degree_coefficients``.

This module exposes the lookup caches that govern monomial layout for
every polynomial in the codebase:

  * ``dim_degree_to_exponents_cache`` — exponent matrix in graded-
    lexicographic order (so prefix-stable across degrees).
  * ``dim_degree_to_coeff_len_cache`` — number of coefficients for
    ``(dim, degree)``.
  * ``dim_degree_leq_degree_cache`` — number of exponents in
    ``(dim, degree)`` whose total degree is ≤ ``leq_degree``.
  * ``dim_coeff_len_to_degree_cache`` — inverse of coeff_len: smallest
    ``degree`` such that the basis ``(dim, degree)`` has at least
    ``coeff_len`` slots.

The last cache is **load-bearing for the dead-code guard** at
``mixed_polynomials_arithmetic.py:471-475``:

    try:
        dim_coeff_len_to_degree_cache[(1, outer_poly.num_coeffs)]
    except KeyError:
        raise ValueError("The outer polynomial must be univariate.")

The intent is "if the outer polynomial isn't univariate, reject". The
code uses the lookup cache as a guard, but ``LazyCache.get`` populates
on demand — it never raises ``KeyError`` — so the ``try/except`` is dead
and any non-univariate outer is silently re-interpreted as univariate.
The pin test for that production bug already lives at
``test_polynomial_validity.py::test_compose_non_univariate_outer_silent_misinterpretation_pin``.
This file documents the actual contract via tests so the meaning of
the lookup is locked in.

**Contract — ``dim_coeff_len_to_degree_cache[(dim, coeff_len)]``**:
Returns the smallest ``degree`` such that the graded-lex basis of size
``(dim, degree)`` has at least ``coeff_len`` slots. (Computed by
sequential search starting at degree=0 — see lines 43-50 of the module
under test.) **Never raises** — for any (dim ≥ 1, coeff_len ≥ 1) it
keeps growing ``degree`` until the basis fits. Hence the "univariate
guard" in compose_polynomials cannot rely on it.
"""

from __future__ import annotations

from math import comb

import numpy as np
import pytest
import sympy as sp
from sympy.polys.monomials import itermonomials
from sympy.polys.orderings import monomial_key

from jnp_bounds.utils.dim_degree_coefficients import (
    dim_coeff_len_to_degree,
    dim_coeff_len_to_degree_cache,
    dim_degree_leq_degree_cache,
    dim_degree_to_coeff_len,
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents,
    dim_degree_to_exponents_cache,
    number_exponents_with_degree_leq_d,
)

# ---------------------------------------------------------------------------
# Sympy oracle for graded-lex exponent enumeration
# ---------------------------------------------------------------------------


def _sympy_exponents(dim: int, degree: int) -> list[tuple[int, ...]]:
    """Build ground-truth exponent list matching the production layout.

    The production ordering (see ``dim_degree_to_exponents``) is:
      * primary key: total degree ascending,
      * secondary key: ``exps[:, 0]`` ascending, then ``exps[:, 1]``, ...

    This is exactly sympy's ``grlex`` order with the variable list **reversed**
    (verified empirically: prod gives ``[(0,0),(0,1),(1,0),(0,2),(1,1),(2,0)]``
    for dim=2 deg=2, matching ``grlex`` on ``[y, x]``).
    """
    if dim == 0:
        # No variables: only the constant monomial, exponent tuple of length 0.
        return [tuple()]
    syms = sp.symbols(f"v0:{dim}")
    # Production's secondary sort is ``exps[:, 0]`` ascending (with ``exps[:, dim-1]``
    # as the tightest/fastest-varying key). To match this with sympy's grlex, the
    # variable list passed to ``monomial_key`` must place ``syms[dim-1]`` first
    # (so it sorts as the lex-major variable), then ``syms[dim-2]``, ..., ``syms[0]``.
    # Sympy's ``monoms()`` always returns the exponent tuple in the order of
    # ``Poly(*syms)``'s ``syms`` argument — independent of monomial_key's var list.
    mons = sorted(itermonomials(syms, degree), key=monomial_key("grlex", list(reversed(syms))))
    out: list[tuple[int, ...]] = []
    for m in mons:
        p = sp.Poly(m, *syms)
        # Sympy returns a length-1 list of monomial tuples for a single monomial.
        # ``poly.monoms()`` orders the tuple as (deg in syms[0], deg in syms[1], ...).
        # Production orders columns so that ``exps[:, 0]`` is the lex-major variable,
        # i.e. column 0 corresponds to syms[dim-1] under our reversed-grlex sort.
        # Therefore we must reverse the sympy tuple to align with prod's column order.
        out.append(tuple(int(e) for e in reversed(p.monoms()[0])))
    return out


# ---------------------------------------------------------------------------
# dim_degree_to_coeff_len: forward direction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,degree,expected",
    [
        # In dim D and total degree ≤ N, the number of monomials is C(D+N, D).
        (1, 0, 1),
        (1, 1, 2),  # 1, x
        (1, 2, 3),  # 1, x, x^2
        (1, 3, 4),
        (2, 0, 1),
        (2, 1, 3),  # 1, x, y
        (2, 2, 6),  # 1, x, y, x^2, xy, y^2
        (2, 3, 10),
        (3, 1, 4),
        (3, 2, 10),
        (3, 3, 20),
    ],
)
def test_dim_degree_to_coeff_len_matches_binomial_count(dim, degree, expected):
    """Number of monomials in dim D, total degree ≤ N is C(D+N, D).
    The cache must agree (and the math match the closed-form binomial).
    """
    # Closed-form sanity check.
    assert comb(dim + degree, dim) == expected
    # Direct factory and cached lookup must agree.
    assert dim_degree_to_coeff_len((dim, degree)) == expected
    assert dim_degree_to_coeff_len_cache[(dim, degree)] == expected


# ---------------------------------------------------------------------------
# dim_coeff_len_to_degree: inverse direction (the dead-code-guard subject)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,coeff_len,expected_degree",
    [
        # Boundary: 1 coeff = constant only, degree 0.
        (1, 1, 0),
        (2, 1, 0),
        (3, 1, 0),
        # Univariate: (1, k+1) → degree k (basis size = k+1).
        (1, 2, 1),
        (1, 3, 2),
        (1, 4, 3),
        (1, 5, 4),
        # Multivariate exact-fit: dim=2 deg=1 has 3 coeffs.
        (2, 3, 1),
        (2, 6, 2),  # dim=2 deg=2 has 6 coeffs
        (2, 10, 3),
        (3, 4, 1),  # dim=3 deg=1 has 4 coeffs
        (3, 10, 2),  # dim=3 deg=2 has 10 coeffs
    ],
)
def test_dim_coeff_len_to_degree_smallest_fitting_degree(dim, coeff_len, expected_degree):
    """``dim_coeff_len_to_degree((dim, coeff_len))`` returns the smallest
    ``degree`` such that ``coeff_len_for(dim, degree) >= coeff_len``.
    """
    assert dim_coeff_len_to_degree((dim, coeff_len)) == expected_degree
    assert dim_coeff_len_to_degree_cache[(dim, coeff_len)] == expected_degree
    # Spec: smallest ``degree`` with basis ≥ coeff_len.
    assert dim_degree_to_coeff_len((dim, expected_degree)) >= coeff_len
    if expected_degree > 0:
        assert dim_degree_to_coeff_len((dim, expected_degree - 1)) < coeff_len


@pytest.mark.parametrize(
    "dim,coeff_len",
    [
        # These coeff_len values do NOT correspond to any exact basis size
        # in the chosen dimension (e.g. dim=2 has bases of size 1, 3, 6, 10
        # — there is no basis of size 4 or 5). The lookup must still return
        # the smallest fitting degree, *not* raise.
        (2, 4),  # smallest ≥ 4 in dim 2 is 6 (degree 2)
        (2, 5),  # ditto
        (3, 5),  # dim=3 sizes are 1, 4, 10, 20 — smallest ≥ 5 is 10 (deg 2)
        (3, 9),
    ],
)
def test_dim_coeff_len_to_degree_non_basis_size_does_not_raise(dim, coeff_len):
    """The lookup populates on demand for ANY (dim ≥ 1, coeff_len ≥ 1)
    pair. It never raises ``KeyError`` — which is why the
    ``try/except KeyError`` guard at compose_polynomials lines 471-475
    is dead and cannot be used as a univariate-only check.
    """
    deg = dim_coeff_len_to_degree_cache[(dim, coeff_len)]
    # Smallest fitting degree contract still holds for non-exact lengths.
    assert dim_degree_to_coeff_len((dim, deg)) >= coeff_len
    if deg > 0:
        assert dim_degree_to_coeff_len((dim, deg - 1)) < coeff_len


def test_dim_coeff_len_to_degree_does_not_reject_multivariate_outer():
    """Direct demonstration of the dead-code-guard's failure mode.

    The intent at compose_polynomials:471-475 is "the outer polynomial
    must be univariate; use the (1, num_coeffs) cache lookup, and if it
    raises KeyError treat that as a non-univariate input". A
    multivariate outer with N coeffs has N != C(1+k, 1) = k+1 only when
    N is a basis size of dim>1 that's not 2, 3, 4, ... — but the
    lookup never raises regardless. This test pins that fact: feeding
    the cache a length that came from a non-univariate polynomial
    silently returns a degree, masquerading as univariate.

    Pinned production bug exposure — see
    ``test_polynomial_validity.py::test_compose_non_univariate_outer_silent_misinterpretation_pin``.
    """
    # A 2D degree-1 polynomial has 3 coefficients ('1', 'x', 'y').
    # Treated as (dim=1, coeff_len=3) the lookup returns degree 2.
    # The guard expects it to raise; it does not.
    assert dim_coeff_len_to_degree_cache[(1, 3)] == 2  # silent acceptance


# ---------------------------------------------------------------------------
# dim_degree_to_exponents: structural correctness of the monomial layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 0),
        (3, 1),
        (3, 2),
        (3, 3),
        (4, 2),
        (5, 2),
    ],
)
def test_dim_degree_to_exponents_matches_sympy_grlex(dim, degree):
    """Production exponent enumeration must equal sympy's grlex (vars reversed).

    Verifies both the **set** of exponent tuples (= all multi-indices of total
    degree ≤ ``degree`` in ``dim`` variables) and the **order** (graded-lex
    with reversed variable list). The order is load-bearing because
    ``add()`` and ``compose_polynomials()`` rely on prefix-stability across
    degrees (module docstring lines 11-15 of the production module).
    """
    prod = dim_degree_to_exponents((dim, degree))[0]
    expected = _sympy_exponents(dim, degree)
    assert prod.shape == (len(expected), dim)
    assert [tuple(row) for row in prod.tolist()] == expected


@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 5),
        (2, 4),
        (3, 3),
        (4, 2),
        (5, 2),
    ],
)
def test_dim_degree_to_exponents_count_equals_binomial(dim, degree):
    """|{exps : sum ≤ N, dim D}| = C(D+N, D)."""
    prod = dim_degree_to_exponents((dim, degree))[0]
    assert prod.shape == (comb(dim + degree, dim), dim)


@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 4),
        (2, 3),
        (3, 3),
        (4, 2),
    ],
)
def test_dim_degree_to_exponents_total_degree_filter(dim, degree):
    """Every row has ``sum(row) <= degree`` and every valid multi-index is
    present exactly once."""
    prod = dim_degree_to_exponents((dim, degree))[0]
    sums = prod.sum(axis=1)
    assert int(sums.max()) <= degree
    assert int(sums.min()) == 0  # constant present
    # Uniqueness: rows are distinct tuples.
    rows = {tuple(r) for r in prod.tolist()}
    assert len(rows) == prod.shape[0]


@pytest.mark.parametrize(
    "dim,low,high",
    [
        (1, 2, 5),
        (2, 1, 3),
        (2, 2, 4),
        (3, 1, 3),
        (4, 1, 2),
    ],
)
def test_dim_degree_to_exponents_prefix_stable_across_degrees(dim, low, high):
    """The first ``coeff_len(dim, low)`` rows of the ``(dim, high)`` table
    must equal the entire ``(dim, low)`` table. This is the contract on
    which ``add()`` and ``compose_polynomials()`` rely (mismatched-degree
    addition concatenates the higher-degree tail without re-indexing).
    """
    low_exps = dim_degree_to_exponents((dim, low))[0]
    high_exps = dim_degree_to_exponents((dim, high))[0]
    k = low_exps.shape[0]
    assert np.array_equal(high_exps[:k], low_exps)


def test_dim_degree_to_exponents_cache_returns_same_data():
    """The cache wraps the factory; values must be identical."""
    key = (3, 3)
    direct = dim_degree_to_exponents(key)[0]
    cached = dim_degree_to_exponents_cache.np[key][0]
    assert np.array_equal(direct, cached)


def test_dim_degree_to_exponents_graded_order_explicit():
    """Hand-checked golden for dim=2, degree=2 — locks the exact tuple order
    the rest of the codebase depends on."""
    exps = dim_degree_to_exponents((2, 2))[0].tolist()
    assert exps == [[0, 0], [0, 1], [1, 0], [0, 2], [1, 1], [2, 0]]


# ---------------------------------------------------------------------------
# number_exponents_with_degree_leq_d / dim_degree_leq_degree_cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,degree,leq_degree",
    [
        (1, 3, 0),
        (1, 3, 1),
        (1, 3, 2),
        (1, 3, 3),
        (2, 3, 0),
        (2, 3, 1),
        (2, 3, 2),
        (2, 3, 3),
        (3, 3, 0),
        (3, 3, 1),
        (3, 3, 2),
        (3, 3, 3),
        (4, 2, 0),
        (4, 2, 1),
        (4, 2, 2),
    ],
)
def test_number_exponents_leq_matches_binomial_count(dim, degree, leq_degree):
    """In the basis ``(dim, degree)``, the number of exponent vectors with
    total degree ≤ ``leq_degree`` is C(dim+leq_degree, dim) (independent of
    the enclosing ``degree`` as long as ``leq_degree <= degree``)."""
    got = number_exponents_with_degree_leq_d((dim, degree, leq_degree))
    expected = comb(dim + leq_degree, dim)
    assert got == expected
    assert dim_degree_leq_degree_cache[(dim, degree, leq_degree)] == expected


@pytest.mark.parametrize("dim,degree", [(1, 3), (2, 2), (3, 2)])
def test_number_exponents_leq_full_range_equals_total(dim, degree):
    """``leq_degree == degree`` returns the full basis size."""
    full = dim_degree_to_coeff_len((dim, degree))
    assert number_exponents_with_degree_leq_d((dim, degree, degree)) == full


@pytest.mark.parametrize("dim,degree", [(1, 3), (2, 2), (3, 2)])
def test_number_exponents_leq_zero_is_one(dim, degree):
    """``leq_degree == 0`` counts only the constant exponent → 1."""
    assert number_exponents_with_degree_leq_d((dim, degree, 0)) == 1


@pytest.mark.parametrize(
    "dim,degree,leq_degree",
    [
        (1, 2, 5),
        (2, 2, 4),
        (3, 1, 3),
    ],
)
def test_number_exponents_leq_above_max_equals_total(dim, degree, leq_degree):
    """If ``leq_degree > degree``, the filter is vacuous and we get the full
    basis size (not the binomial for ``leq_degree``)."""
    full = dim_degree_to_coeff_len((dim, degree))
    got = number_exponents_with_degree_leq_d((dim, degree, leq_degree))
    assert got == full


# ---------------------------------------------------------------------------
# Round-trip: coeff_len ↔ degree for exact basis sizes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,degree",
    [
        (1, 0),
        (1, 1),
        (1, 4),
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 1),
        (3, 2),
        (3, 3),
        (4, 2),
    ],
)
def test_coeff_len_to_degree_inverts_dim_degree_to_coeff_len(dim, degree):
    """For exact basis sizes (= C(dim+degree, dim)), the inverse lookup
    returns exactly the original ``degree``."""
    n = dim_degree_to_coeff_len((dim, degree))
    assert dim_coeff_len_to_degree((dim, n)) == degree
