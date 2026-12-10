"""Layout metadata and static plans for native composition."""

from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

if TYPE_CHECKING:
    from jnp_bounds.interval_arithmetic import ContractionSpec
    from jnp_bounds.primitives.registry import NativeTarget


Params = tuple[tuple[str, Hashable], ...]


def supports_register_degree(degree: int) -> bool:
    return 1 <= degree <= 3


def working_coefficient_layout(dim: int, degree: int) -> tuple[int, int]:
    """Fixed coefficients below degree d and interval coefficients at degree d."""
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    return fixed, dim_degree_to_coeff_len_cache[dim, degree] - fixed


def range_rule(dim: int, degree: int) -> str:
    """Range evaluator for the working monomial layout."""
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
class CompositionPlan:
    """Canonical, array-free key for a bound native composition and its launch."""

    target: "NativeTarget"
    dim: int
    degree: int
    dtype: np.dtype
    stored: tuple[int, int]
    representation: type
    has_bias: bool
    contraction: "ContractionSpec | None"

    def launch(self, P, X, Y, *, batched=False, bias=None, return_value_range=False):
        from jnp_bounds.runtime.compose import compose_plan

        return compose_plan(
            self, P, X, Y, batched=batched, bias=bias, return_value_range=return_value_range
        )
