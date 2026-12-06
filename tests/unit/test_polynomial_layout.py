"""Tests for polynomial basis/layout metadata routing."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
from jnp_bounds.polynomial_layout import (
    MonomialLayout,
    layout_from_coeff_len,
)
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_leq_degree_cache,
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)


def test_layout_from_coeff_len_roundtrips_to_degree() -> None:
    coeff_len = dim_degree_to_coeff_len_cache[(3, 2)]

    layout = layout_from_coeff_len("monomial", dim=3, coeff_len=coeff_len)

    assert layout.degree == 2
    assert layout.coeff_len == coeff_len
    assert layout is layout_from_coeff_len("monomial", 3, coeff_len)


@pytest.mark.parametrize(
    ("dim", "degree"),
    [(0, 1), (1, -1)],
)
def test_invalid_monomial_shape(dim: int, degree: int) -> None:
    with pytest.raises(ValueError):
        MonomialLayout(dim, degree)


def test_layout_from_coeff_len_rejects_invalid_monomial_coeff_len() -> None:
    with pytest.raises(ValueError, match="Invalid monomial coeff_len"):
        layout_from_coeff_len("monomial", dim=2, coeff_len=5)
    empty = jnp.empty((0,), jnp.float32)
    with pytest.raises(ValueError, match="Invalid monomial coeff_len"):
        MixedIntervalPolynomial(jnp.ones(5, jnp.float32), Interval(empty, empty), dim=2)


@pytest.mark.parametrize("dim", [0, -1, True, 1.0, np.int64(1)])
def test_polynomial_dimension_must_be_a_positive_python_integer(dim):
    empty = jnp.empty((0,), jnp.float32)
    error = ValueError if type(dim) is int else TypeError
    with pytest.raises(error, match="dim"):
        MixedIntervalPolynomial(jnp.ones(1, jnp.float32), Interval(empty, empty), dim=dim)


@pytest.mark.parametrize(
    "representation", [Interval, MidpointRadius, PreparedMatmulPolynomial]
)
def test_polynomial_dimension_is_static_pytree_metadata(representation):
    """Same array shapes with different dimensions have distinct static JIT keys."""
    real = jnp.arange(3, dtype=jnp.float32)[:, None]
    empty = jnp.empty((0, 1), jnp.float32)
    if representation is PreparedMatmulPolynomial:
        top = ia.MidpointRadiusMatmulOperand(empty, empty, 1)
        polys = [PreparedMatmulPolynomial(real, top, dim=dim, representation=MidpointRadius) for dim in (1, 2)]
    else:
        top = ia.from_point(empty, like=representation)
        polys = [MixedIntervalPolynomial(real, top, dim=dim) for dim in (1, 2)]
    traces = []

    @jax.jit
    def double(poly):
        traces.append(poly.dim)
        return jax.tree.map(lambda x: x * 2, poly)

    for poly, degree in zip(polys, (2, 1), strict=True):
        if isinstance(poly, MixedIntervalPolynomial):
            assert poly.degree == degree and poly.exponents.shape == (3, poly.dim)
        leaves, structure = jax.tree.flatten(poly)
        assert len(leaves) == 3
        assert all(a is b for a, b in zip(leaves, (real, *jax.tree.leaves(top)), strict=True))
        placeholder = object()
        abstract = jax.tree.unflatten(structure, [placeholder] * len(leaves))
        assert abstract.dim == poly.dim and abstract.real_coeffs is placeholder
        if isinstance(poly, PreparedMatmulPolynomial):
            assert abstract.top.midpoint is abstract.top.radius_operand is placeholder
            assert abstract.top.contraction_size == 1
        result = double(poly)
        assert result.dim == poly.dim
        np.testing.assert_array_equal(result.real_coeffs, 2 * real)
        double(jax.tree.map(lambda x: x + 1, poly))
        queries = jax.tree.map(lambda x: jnp.stack((x, x * 3), axis=1), poly)
        mapped = jax.jit(jax.vmap(lambda p: p, in_axes=1, out_axes=1))(queries)
        assert mapped.dim == poly.dim
        jax.tree.map(np.testing.assert_array_equal, queries, mapped)
        tangent = jax.tree.map(jnp.ones_like, poly)
        _, derivative = jax.jvp(lambda p: jax.tree.map(lambda x: x * 2, p), (poly,), (tangent,))
        assert derivative.dim == poly.dim
        np.testing.assert_array_equal(derivative.real_coeffs, 2 * tangent.real_coeffs)
    assert traces == [1, 2]
    assert jax.tree.structure(polys[0]) != jax.tree.structure(polys[1])


@pytest.mark.parametrize("basis", ["bernstein", "chebyshev"])
def test_layout_rejects_unimplemented_basis(basis: str) -> None:
    with pytest.raises(NotImplementedError, match="only 'monomial' is supported"):
        layout_from_coeff_len(basis, dim=2, coeff_len=3)


def test_layout_rejects_unknown_basis() -> None:
    with pytest.raises(ValueError, match="Unknown polynomial basis"):
        layout_from_coeff_len("lagrange", dim=2, coeff_len=3)


def test_monomial_layout_exponent_metadata_matches_coefficient_caches() -> None:
    layout = MonomialLayout(2, 2)

    np.testing.assert_array_equal(
        np.asarray(layout.exponents_static[0]),
        np.asarray(dim_degree_to_exponents_cache.static[(2, 2)][0]),
    )
    np.testing.assert_array_equal(
        np.asarray(layout.exponents_jnp[0]),
        np.asarray(dim_degree_to_exponents_cache.jnp[(2, 2)][0]),
    )
    assert layout.num_coeffs_leq(1) == dim_degree_leq_degree_cache[(2, 2, 1)]
