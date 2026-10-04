"""Polynomial basis/layout metadata routing.

Only the existing monomial total-degree layout is implemented today.  This
module centralizes the metadata lookup boundary so future bases can add their
own layout implementations without silently flowing through monomial caches.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Literal, Protocol, TypeAlias, cast

from jnp_bounds.utils.dim_degree_coefficients import (
    dim_coeff_len_to_degree_cache,
    dim_degree_leq_degree_cache,
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.utils.types import (
    BilinearExponentsCacheValueJNP,
    BilinearExponentsCacheValueNP,
    BilinearExponentsCacheValueStatic,
    DimDegreeExponentsCacheValueJNP,
    DimDegreeExponentsCacheValueNP,
    DimDegreeExponentsCacheValueStatic,
    LowHighAdditionCacheValueJNP,
    LowHighAdditionCacheValueNP,
    LowHighAdditionCacheValueStatic,
    PowerHelperCacheValueJNP,
    PowerHelperCacheValueNP,
    PowerHelperCacheValueStatic,
    ReductionDegreeCacheValueJNP,
    ReductionDegreeCacheValueNP,
    ReductionDegreeCacheValueStatic,
)

ImplementedPolynomialBasisName = Literal["monomial"]
PolynomialBasisName: TypeAlias = Literal["monomial", "bernstein", "chebyshev"]


class _HasBasis(Protocol):
    @property
    def basis(self) -> str: ...


class PolynomialLayout(Protocol):
    """Static metadata API for a polynomial coefficient layout."""

    @property
    def basis(self) -> ImplementedPolynomialBasisName: ...

    @property
    def dim(self) -> int: ...

    @property
    def degree(self) -> int: ...

    @property
    def coeff_len(self) -> int: ...

    @property
    def exponents_np(self) -> DimDegreeExponentsCacheValueNP: ...

    @property
    def exponents_static(self) -> DimDegreeExponentsCacheValueStatic: ...

    @property
    def exponents_jnp(self) -> DimDegreeExponentsCacheValueJNP: ...

    def degree_for_coeff_len(self, coeff_len: int) -> int: ...

    def num_coeffs_leq(self, leq_degree: int) -> int: ...

    def low_degree_indices(self, high_degree: int) -> LowHighAdditionCacheValueNP: ...

    def low_degree_indices_np(self, low_degree: int) -> LowHighAdditionCacheValueNP: ...

    def low_degree_indices_static(self, low_degree: int) -> LowHighAdditionCacheValueStatic: ...

    def low_degree_indices_jnp(self, low_degree: int) -> LowHighAdditionCacheValueJNP: ...

    def bilinear_metadata_np(self, degree_b: int) -> BilinearExponentsCacheValueNP: ...

    def bilinear_metadata_static(self, degree_b: int) -> BilinearExponentsCacheValueStatic: ...

    def bilinear_metadata_jnp(self, degree_b: int) -> BilinearExponentsCacheValueJNP: ...

    def integer_power_metadata_np(self, power: int) -> PowerHelperCacheValueNP: ...

    def integer_power_metadata_static(self, power: int) -> PowerHelperCacheValueStatic: ...

    def integer_power_metadata_jnp(self, power: int) -> PowerHelperCacheValueJNP: ...

    def degree_reduction_metadata_np(
        self, reduction_degree: int
    ) -> ReductionDegreeCacheValueNP: ...

    def degree_reduction_metadata_static(
        self, reduction_degree: int
    ) -> ReductionDegreeCacheValueStatic: ...

    def degree_reduction_metadata_jnp(
        self, reduction_degree: int
    ) -> ReductionDegreeCacheValueJNP: ...


@dataclasses.dataclass(frozen=True, slots=True)
class MonomialLayout:
    """Existing graded-lexicographic monomial total-degree layout."""

    dim: int
    degree: int
    basis: ImplementedPolynomialBasisName = "monomial"

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"dim must be positive; got {self.dim}")
        if self.degree < 0:
            raise ValueError(f"degree must be non-negative; got {self.degree}")
        # Touch the cache once for validation and to preserve legacy eager errors.
        dim_degree_to_coeff_len_cache[(self.dim, self.degree)]

    @property
    def coeff_len(self) -> int:
        return dim_degree_to_coeff_len_cache[(self.dim, self.degree)]

    @property
    def exponents_np(self) -> DimDegreeExponentsCacheValueNP:
        return dim_degree_to_exponents_cache.np[(self.dim, self.degree)]

    @property
    def exponents_static(self) -> DimDegreeExponentsCacheValueStatic:
        return dim_degree_to_exponents_cache.static[(self.dim, self.degree)]

    @property
    def exponents_jnp(self) -> DimDegreeExponentsCacheValueJNP:
        return dim_degree_to_exponents_cache.jnp[(self.dim, self.degree)]

    def degree_for_coeff_len(self, coeff_len: int) -> int:
        return dim_coeff_len_to_degree_cache[(self.dim, coeff_len)]

    def num_coeffs_leq(self, leq_degree: int) -> int:
        return dim_degree_leq_degree_cache[(self.dim, self.degree, leq_degree)]

    def low_degree_indices(self, high_degree: int) -> LowHighAdditionCacheValueNP:
        from jnp_bounds.utils.addition import low_high_addition_cache

        return low_high_addition_cache.np[(self.dim, self.degree, high_degree)]

    def low_degree_indices_np(self, low_degree: int) -> LowHighAdditionCacheValueNP:
        from jnp_bounds.utils.addition import low_high_addition_cache

        return low_high_addition_cache.np[(self.dim, low_degree, self.degree)]

    def low_degree_indices_static(self, low_degree: int) -> LowHighAdditionCacheValueStatic:
        from jnp_bounds.utils.addition import low_high_addition_cache

        return low_high_addition_cache.static[(self.dim, low_degree, self.degree)]

    def low_degree_indices_jnp(self, low_degree: int) -> LowHighAdditionCacheValueJNP:
        from jnp_bounds.utils.addition import low_high_addition_cache

        return low_high_addition_cache.jnp[(self.dim, low_degree, self.degree)]

    def bilinear_metadata_np(self, degree_b: int) -> BilinearExponentsCacheValueNP:
        from jnp_bounds.utils.bilinear import bilinear_exponents_cache

        return bilinear_exponents_cache.np[(self.dim, self.degree, degree_b)]

    def bilinear_metadata_static(self, degree_b: int) -> BilinearExponentsCacheValueStatic:
        from jnp_bounds.utils.bilinear import bilinear_exponents_cache

        return bilinear_exponents_cache.static[(self.dim, self.degree, degree_b)]

    def bilinear_metadata_jnp(self, degree_b: int) -> BilinearExponentsCacheValueJNP:
        from jnp_bounds.utils.bilinear import bilinear_exponents_cache

        return bilinear_exponents_cache.jnp[(self.dim, self.degree, degree_b)]

    def integer_power_metadata_np(self, power: int) -> PowerHelperCacheValueNP:
        from jnp_bounds.utils.integer_power import integer_power_helper_cache

        return integer_power_helper_cache.np[(self.dim, self.degree, power)]

    def integer_power_metadata_static(self, power: int) -> PowerHelperCacheValueStatic:
        from jnp_bounds.utils.integer_power import integer_power_helper_cache

        return integer_power_helper_cache.static[(self.dim, self.degree, power)]

    def integer_power_metadata_jnp(self, power: int) -> PowerHelperCacheValueJNP:
        from jnp_bounds.utils.integer_power import integer_power_helper_cache

        return integer_power_helper_cache.jnp[(self.dim, self.degree, power)]

    def degree_reduction_metadata_np(self, reduction_degree: int) -> ReductionDegreeCacheValueNP:
        from jnp_bounds.utils.degree_reduction import degree_reduction_cache

        return degree_reduction_cache.np[(self.dim, self.degree, reduction_degree)]

    def degree_reduction_metadata_static(
        self, reduction_degree: int
    ) -> ReductionDegreeCacheValueStatic:
        from jnp_bounds.utils.degree_reduction import degree_reduction_cache

        return degree_reduction_cache.static[(self.dim, self.degree, reduction_degree)]

    def degree_reduction_metadata_jnp(self, reduction_degree: int) -> ReductionDegreeCacheValueJNP:
        from jnp_bounds.utils.degree_reduction import degree_reduction_cache

        return degree_reduction_cache.jnp[(self.dim, self.degree, reduction_degree)]


def _normalize_basis(basis: str) -> str:
    if basis == "monomial":
        return basis
    if basis in ("bernstein", "chebyshev"):
        raise NotImplementedError(
            f"Polynomial basis {basis!r} is not implemented yet; only 'monomial' is supported."
        )
    raise ValueError(f"Unknown polynomial basis {basis!r}.")


@functools.cache
def _get_monomial_layout(dim: int, degree: int) -> MonomialLayout:
    return MonomialLayout(dim=dim, degree=degree)


@functools.cache
def _monomial_layout_from_coeff_len(dim: int, coeff_len: int) -> MonomialLayout:
    degree = dim_coeff_len_to_degree_cache[(dim, coeff_len)]
    layout = _get_monomial_layout(dim, degree)
    if layout.coeff_len != coeff_len:
        raise ValueError(f"Invalid monomial coeff_len={coeff_len} for dim={dim}.")
    return layout


def get_layout(basis: str, dim: int, degree: int) -> PolynomialLayout:
    """Return layout metadata for ``basis``/``dim``/``degree``.

    Only monomial succeeds today. Future basis tags fail explicitly instead of
    accidentally reusing monomial exponent arithmetic.
    """
    normalized = _normalize_basis(basis)
    if normalized == "monomial":
        return _get_monomial_layout(dim, degree)
    raise AssertionError("unreachable basis normalization state")


def layout_from_coeff_len(basis: str, dim: int, coeff_len: int) -> PolynomialLayout:
    """Resolve layout metadata from a coefficient count."""
    normalized = _normalize_basis(basis)
    if normalized == "monomial":
        return _monomial_layout_from_coeff_len(dim, coeff_len)
    raise AssertionError("unreachable basis normalization state")


def assert_same_basis(*polys: _HasBasis) -> None:
    """Validate that all provided polynomial-like objects share one basis."""
    if not polys:
        return
    basis = polys[0].basis
    _normalize_basis(basis)
    for poly in polys[1:]:
        _normalize_basis(poly.basis)
        if poly.basis != basis:
            raise ValueError(
                f"Mixed polynomial bases are not supported: {basis!r} vs {poly.basis!r}."
            )


def implemented_basis_name(basis: str) -> ImplementedPolynomialBasisName:
    """Return a narrowed implemented basis name or raise for unsupported bases."""
    return cast(ImplementedPolynomialBasisName, _normalize_basis(basis))


def require_monomial_basis(basis: str, *, context: str = "operation") -> None:
    """Validate that a monomial-only operation is not entered by another basis."""
    try:
        _normalize_basis(basis)
    except NotImplementedError as exc:
        raise NotImplementedError(f"{context} supports only monomial polynomials today.") from exc


@functools.cache
def quadratic_layout(dim: int):
    """Linear axes and quadratic index pairs in monomial coefficient order."""
    exps = dim_degree_to_exponents_cache.static[dim, 2][0]
    axes = tuple(next(i for i, p in enumerate(e) if p) for e in exps[1 : dim + 1])
    pairs = tuple(tuple(i for i, p in enumerate(e) for _ in range(p)) for e in exps[dim + 1 :])
    return axes, pairs


__all__ = [
    "ImplementedPolynomialBasisName",
    "MonomialLayout",
    "PolynomialBasisName",
    "PolynomialLayout",
    "assert_same_basis",
    "get_layout",
    "implemented_basis_name",
    "layout_from_coeff_len",
    "quadratic_layout",
    "require_monomial_basis",
]
