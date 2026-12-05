"""Static composition registrations and layout metadata shared by backends."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

Params = tuple[tuple[str, Hashable], ...]


def supports_warp_register_degree(degree: int) -> bool:
    return 1 <= degree <= 3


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
    """Composition math and the provider capabilities it consumes."""

    jax: Callable
    has_warp: bool = True
    requires_scalar: bool = True
    needs_working_layout: bool = True
    hook: str | None = None
    candidates: tuple[str, ...] = ()
    # An empty tuple inherits the provider's scalar Warp dtype capabilities.
    warp_dtypes: tuple[type, ...] = ()
    warp_fast_math: bool = False

    def supports_warp(self, dtype) -> bool:
        return self.has_warp and (
            not self.warp_dtypes or np.dtype(dtype).type in self.warp_dtypes
        )

    @cached_property
    def warp(self):
        if not self.has_warp:
            return None
        from jnp_bounds.warp_kernels import composition

        implementation = getattr(composition, self.jax.__name__, None)
        if not callable(implementation):
            raise TypeError(f"Missing Warp composition {self.jax.__name__}")
        return implementation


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
        from jnp_bounds.jax_enclosures.composition import bind

        return bind(self, self.factory.jax)

    @cached_property
    def warp(self):
        if not self.factory.supports_warp(self.dtype):
            raise NotImplementedError(f"Composition has no Warp implementation for {self.dtype}")
        from jnp_bounds.warp_kernels.composition import bind

        return bind(self, self.factory.warp)


@dataclass(frozen=True)
class Rule:
    """Capability predicate for a specialized composition."""

    degree: int | Callable[[int], bool]
    composition: CompositionFactory
    dimensions: tuple[int, ...] = ()
    when: Callable[[np.dtype, Params], bool] | None = None

    def supports(self, degree: int, dim: int, dtype, params: Params) -> bool:
        return (
            (self.degree(degree) if callable(self.degree) else self.degree == degree)
            and (not self.dimensions or dim in self.dimensions)
            and (self.when is None or self.when(dtype, params))
        )


@dataclass(frozen=True)
class CompositionPlan:
    """Canonical, array-free key for a bound composition and its launch."""

    composition: Composition
    backend: Literal["jax", "warp"]
    representation: type
    has_bias: bool
    prepare_matmul: int

    def launch(self, P, X, Y, *, batched=False, bias=None, return_value_range=False):
        """Apply backend layout and output-buffer conventions around compose(P, X, Y)."""
        if self.backend == "warp":
            from jnp_bounds.warp_kernels.api import compose_enclosure

            return compose_enclosure(
                self,
                P,
                X,
                batched=batched,
                bias=bias,
                supplied_range=Y,
                return_value_range=return_value_range,
            )
        if bias is not None:
            raise ValueError("Bias buffer must match the composition plan")
        if batched:
            from jnp_bounds.jax_enclosures.composition import query_region

            X = query_region(P, X)
        enclosure, image = self.composition.jax(P, X, Y)
        return enclosure, image if return_value_range else None
