"""Tests for polynomial basis/layout metadata routing."""

from __future__ import annotations

import dataclasses
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
from jnp_bounds.polynomial_layout import (
    MonomialLayout,
    PolynomialLayout,
    assert_same_basis,
    get_layout,
    implemented_basis_name,
    layout_from_coeff_len,
    require_monomial_basis,
)
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial, ScalarRadius
from jnp_bounds.utils.bilinear import bilinear_exponents_cache
from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_coeff_len_to_degree_cache,
    dim_degree_leq_degree_cache,
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.utils.integer_power import integer_power_helper_cache


@dataclasses.dataclass(frozen=True)
class FakePoly:
    basis: str


def test_get_layout_returns_cached_monomial_layout() -> None:
    layout: PolynomialLayout = get_layout("monomial", dim=2, degree=3)

    assert layout is get_layout("monomial", dim=2, degree=3)
    assert isinstance(layout, MonomialLayout)
    assert layout.basis == "monomial"
    assert layout.dim == 2
    assert layout.degree == 3
    assert layout.coeff_len == dim_degree_to_coeff_len_cache[(2, 3)]


def test_layout_from_coeff_len_roundtrips_to_degree() -> None:
    coeff_len = dim_degree_to_coeff_len_cache[(3, 2)]

    layout = layout_from_coeff_len("monomial", dim=3, coeff_len=coeff_len)

    assert layout.degree == 2
    assert layout.coeff_len == coeff_len
    assert layout.degree_for_coeff_len(coeff_len) == 2


@pytest.mark.parametrize(
    ("dim", "degree"),
    [(0, 1), (1, -1)],
)
def test_get_layout_rejects_invalid_monomial_shape(dim: int, degree: int) -> None:
    with pytest.raises(ValueError):
        get_layout("monomial", dim=dim, degree=degree)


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
        MixedIntervalPolynomial.create(jnp.ones(1, jnp.float32), Interval(empty, empty), dim=dim)


@pytest.mark.parametrize(
    "representation", [Interval, MidpointRadius, ScalarRadius, PreparedMatmulPolynomial]
)
def test_polynomial_dimension_is_static_pytree_metadata(representation):
    """Same array shapes with different dimensions have distinct static JIT keys."""
    real = jnp.arange(3, dtype=jnp.float32)[:, None]
    empty = jnp.empty((0, 1), jnp.float32)
    if representation is PreparedMatmulPolynomial:
        top = ia.PreparedMatmulOperand(empty, empty, 1)
        polys = [PreparedMatmulPolynomial(real, top, dim=dim) for dim in (1, 2)]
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
def test_get_layout_rejects_future_bases_without_silent_monomial_fallback(
    basis: str,
) -> None:
    with pytest.raises(NotImplementedError, match="only 'monomial' is supported"):
        get_layout(basis, dim=2, degree=1)
    with pytest.raises(NotImplementedError, match="only 'monomial' is supported"):
        layout_from_coeff_len(basis, dim=2, coeff_len=3)


def test_get_layout_rejects_unknown_basis() -> None:
    with pytest.raises(ValueError, match="Unknown polynomial basis"):
        get_layout("lagrange", dim=2, degree=1)


def test_monomial_layout_exponent_metadata_matches_coefficient_caches() -> None:
    layout = get_layout("monomial", dim=2, degree=2)

    np.testing.assert_array_equal(
        layout.exponents_np[0], dim_degree_to_exponents_cache.np[(2, 2)][0]
    )
    np.testing.assert_array_equal(
        np.asarray(layout.exponents_static[0]),
        np.asarray(dim_degree_to_exponents_cache.static[(2, 2)][0]),
    )
    np.testing.assert_array_equal(
        np.asarray(layout.exponents_jnp[0]),
        np.asarray(dim_degree_to_exponents_cache.jnp[(2, 2)][0]),
    )
    assert layout.num_coeffs_leq(1) == dim_degree_leq_degree_cache[(2, 2, 1)]
    assert (
        layout.degree_for_coeff_len(layout.coeff_len)
        == dim_coeff_len_to_degree_cache[(2, layout.coeff_len)]
    )


def test_monomial_layout_operation_metadata_matches_coefficient_caches() -> None:
    layout = get_layout("monomial", dim=2, degree=1)

    np.testing.assert_array_equal(
        layout.bilinear_metadata_np(degree_b=1)[1],
        bilinear_exponents_cache.np[(2, 1, 1)][1],
    )
    np.testing.assert_array_equal(
        layout.bilinear_metadata_static(degree_b=1)[1],
        bilinear_exponents_cache.static[(2, 1, 1)][1],
    )
    np.testing.assert_array_equal(
        np.asarray(layout.bilinear_metadata_jnp(degree_b=1)[1]),
        np.asarray(bilinear_exponents_cache.jnp[(2, 1, 1)][1]),
    )
    np.testing.assert_array_equal(
        layout.integer_power_metadata_np(power=2)[1],
        integer_power_helper_cache.np[(2, 1, 2)][1],
    )
    np.testing.assert_array_equal(
        layout.integer_power_metadata_static(power=2)[1],
        integer_power_helper_cache.static[(2, 1, 2)][1],
    )
    np.testing.assert_array_equal(
        np.asarray(layout.integer_power_metadata_jnp(power=2)[1]),
        np.asarray(integer_power_helper_cache.jnp[(2, 1, 2)][1]),
    )
    np.testing.assert_array_equal(
        layout.degree_reduction_metadata_np(reduction_degree=0)[0],
        degree_reduction_cache.np[(2, 1, 0)][0],
    )
    np.testing.assert_array_equal(
        layout.degree_reduction_metadata_static(reduction_degree=0)[0],
        degree_reduction_cache.static[(2, 1, 0)][0],
    )
    np.testing.assert_array_equal(
        np.asarray(layout.degree_reduction_metadata_jnp(reduction_degree=0)[0]),
        np.asarray(degree_reduction_cache.jnp[(2, 1, 0)][0]),
    )


def test_implemented_basis_name_accepts_only_implemented_basis() -> None:
    assert implemented_basis_name("monomial") == "monomial"
    with pytest.raises(NotImplementedError):
        implemented_basis_name("bernstein")
    with pytest.raises(ValueError):
        implemented_basis_name("unknown")


def test_require_monomial_basis_rejects_future_basis_with_context() -> None:
    require_monomial_basis("monomial", context="test operation")

    with pytest.raises(
        NotImplementedError,
        match="test operation supports only monomial polynomials today",
    ):
        require_monomial_basis("chebyshev", context="test operation")


@pytest.mark.parametrize("basis", ["monomial", "unknown"])
def test_require_monomial_basis_normalizes_unknown_basis_errors(basis: str) -> None:
    if basis == "monomial":
        require_monomial_basis(basis)
    else:
        with pytest.raises(ValueError, match="Unknown polynomial basis"):
            require_monomial_basis(basis)


def test_assert_same_basis_accepts_empty_and_matching_monomial_inputs() -> None:
    assert_same_basis()
    assert_same_basis(FakePoly("monomial"), FakePoly("monomial"))


def test_assert_same_basis_rejects_unknown_or_unsupported_bases() -> None:
    with pytest.raises(ValueError, match="Unknown polynomial basis"):
        assert_same_basis(FakePoly("monomial2"))

    with pytest.raises(NotImplementedError):
        assert_same_basis(FakePoly("bernstein"))
    with pytest.raises(NotImplementedError):
        assert_same_basis(FakePoly("monomial"), FakePoly("bernstein"))


def test_polynomial_layout_protocol_is_structurally_satisfied() -> None:
    """Runtime exercise for the public Protocol name from the surface audit."""
    layout = cast(PolynomialLayout, get_layout("monomial", dim=1, degree=1))

    assert layout.basis == "monomial"
    assert layout.coeff_len == 2
    assert layout.exponents_np[0].shape == (2, 1)
