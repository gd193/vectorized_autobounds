"""Static composition registrations and layout metadata shared by backends."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

Params = tuple[tuple[str, Hashable], ...]


def working_coefficient_layout(dim: int, degree: int) -> tuple[int, int]:
    """Fixed coefficients below degree d and interval coefficients at degree d."""
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    return fixed, dim_degree_to_coeff_len_cache[dim, degree] - fixed


def range_rule(dim: int, degree: int) -> str:
    """Range evaluator for the working monomial layout, shared by both backends."""
    if degree == 2:
        return "quadratic_extrema" if dim == 1 else "quadratic_box"
    if (degree, dim) == (3, 1):
        return "scalar_cubic"
    return "monomial_box"


def supports_coefficient_layout(stored: tuple[int, int], target: tuple[int, int]) -> bool:
    """Whether fixed rows can be padded and promoted to the working layout."""
    num_real, num_intv = stored
    return stored == target or (num_intv == 0 and 0 < num_real <= sum(target))


@dataclass(frozen=True)
class CompositionFactory:
    jax: Callable
    warp: Callable


@dataclass(frozen=True)
class Composition:
    """One registered composition with its provider and static parameters bound."""

    factory: CompositionFactory
    provider: object
    params: Params
    degree: int
    dim: int
    dtype: np.dtype
    stored: tuple[int, int]

    @cached_property
    def jax(self):
        return self.factory.jax(self)

    @cached_property
    def warp(self):
        return self.factory.warp(self)


@dataclass(frozen=True)
class Rule:
    """Capability predicate for a specialized composition."""

    degree: int
    composition: CompositionFactory
    dimensions: tuple[int, ...] = ()
    when: Callable[[np.dtype, Params], bool] | None = None

    def supports(self, degree: int, dim: int, dtype, params: Params) -> bool:
        return (
            self.degree == degree
            and (not self.dimensions or dim in self.dimensions)
            and (self.when is None or self.when(dtype, params))
        )


@dataclass(frozen=True)
class CompositionPlan:
    """Canonical, array-free key for a bound composition and its launch."""

    composition: Composition
    epilogue: Literal["affine"] | None = None
    launch: Literal["fused", "unfused"] = "unfused"

    @property
    def degree(self):
        return self.composition.degree

    @property
    def dim(self):
        return self.composition.dim

    @property
    def dtype(self):
        return self.composition.dtype

    @property
    def stored(self):
        return self.composition.stored
