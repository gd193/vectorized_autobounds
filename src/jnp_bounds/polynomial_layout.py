"""Polynomial basis/layout metadata routing.

Only the existing monomial total-degree layout is implemented today.  This
module centralizes the metadata lookup boundary so future bases can add their
own layout implementations without silently flowing through monomial caches.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Literal

from jnp_bounds.utils.dim_degree_coefficients import (
    dim_coeff_len_to_degree_cache,
    dim_degree_leq_degree_cache,
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.utils.types import (
    DimDegreeExponentsCacheValueJNP,
    DimDegreeExponentsCacheValueStatic,
)


@dataclasses.dataclass(frozen=True, slots=True)
class MonomialLayout:
    """Existing graded-lexicographic monomial total-degree layout."""

    dim: int
    degree: int
    basis: Literal["monomial"] = "monomial"

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"dim must be positive; got {self.dim}")
        if self.degree < 0:
            raise ValueError(f"degree must be non-negative; got {self.degree}")
        # Validate the cache key eagerly.
        dim_degree_to_coeff_len_cache[(self.dim, self.degree)]

    @property
    def coeff_len(self) -> int:
        return dim_degree_to_coeff_len_cache[(self.dim, self.degree)]

    @property
    def exponents_static(self) -> DimDegreeExponentsCacheValueStatic:
        return dim_degree_to_exponents_cache.static[(self.dim, self.degree)]

    @property
    def exponents_jnp(self) -> DimDegreeExponentsCacheValueJNP:
        return dim_degree_to_exponents_cache.jnp[(self.dim, self.degree)]

    def num_coeffs_leq(self, leq_degree: int) -> int:
        return dim_degree_leq_degree_cache[(self.dim, self.degree, leq_degree)]


def _validate_basis(basis: str) -> None:
    if basis == "monomial":
        return
    if basis in ("bernstein", "chebyshev"):
        raise NotImplementedError(
            f"Polynomial basis {basis!r} is not implemented yet; only 'monomial' is supported."
        )
    raise ValueError(f"Unknown polynomial basis {basis!r}.")


@functools.cache
def _monomial_layout_from_coeff_len(dim: int, coeff_len: int) -> MonomialLayout:
    degree = dim_coeff_len_to_degree_cache[(dim, coeff_len)]
    layout = MonomialLayout(dim, degree)
    if layout.coeff_len != coeff_len:
        raise ValueError(f"Invalid monomial coeff_len={coeff_len} for dim={dim}.")
    return layout


def layout_from_coeff_len(basis: str, dim: int, coeff_len: int) -> MonomialLayout:
    """Resolve layout metadata from a coefficient count."""
    _validate_basis(basis)
    return _monomial_layout_from_coeff_len(dim, coeff_len)


@functools.cache
def quadratic_layout(dim: int):
    """Linear axes and quadratic index pairs in monomial coefficient order."""
    exps = dim_degree_to_exponents_cache.static[dim, 2][0]
    axes = tuple(next(i for i, p in enumerate(e) if p) for e in exps[1 : dim + 1])
    pairs = tuple(tuple(i for i, p in enumerate(e) for _ in range(p)) for e in exps[dim + 1 :])
    return axes, pairs


__all__ = [
    "MonomialLayout",
    "layout_from_coeff_len",
    "quadratic_layout",
]
