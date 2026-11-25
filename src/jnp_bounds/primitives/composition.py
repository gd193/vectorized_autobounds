"""Static composition graph descriptions shared by backends."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

Transfer = Literal["generic", "path", "centered", "reciprocal", "cubic"]
Arithmetic = Literal["checked", "fast_then_checked"]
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
class Rule:
    """One specialized plan row. An empty dimension tuple supports every dimension."""

    degree: int
    base: Transfer
    candidates: tuple[str, ...] = ()
    dimensions: tuple[int, ...] = ()
    when: Callable[[np.dtype, Params], bool] | None = None
    arithmetic: Arithmetic = "checked"

    def supports(self, degree: int, dim: int, dtype, params: Params) -> bool:
        return (
            self.degree == degree
            and (not self.dimensions or dim in self.dimensions)
            and (self.when is None or self.when(dtype, params))
        )


@dataclass(frozen=True)
class CompositionPlan:
    """Canonical, array-free key describing one composition graph."""

    primitive: str
    provider: str
    params: tuple[tuple[str, Hashable], ...]
    degree: int
    dim: int
    dtype: np.dtype
    stored: tuple[int, int]
    base: Transfer
    candidates: tuple[str, ...]
    image: bool
    supplied_range: bool
    arithmetic: Arithmetic = "checked"
    epilogue: Literal["affine"] | None = None
    launch: Literal["fused", "unfused"] = "unfused"
