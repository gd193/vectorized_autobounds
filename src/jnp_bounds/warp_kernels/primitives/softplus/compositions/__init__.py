"""Static selection of Softplus transfer stages."""

from functools import cache

import warp as wp

from ....common.composition import generic_composition_functions
from ....protocols import CompositionFunctions
from .cubic_1d import softplus_cubic_composition_functions
from .quadratic import softplus_quadratic_composition_functions


@cache
def composition_factory(
    dtype: type, dim: int, degree: int, enclose: wp.Function
) -> CompositionFunctions:
    if degree == 1:
        return generic_composition_functions(dtype, dim, degree, enclose)
    if degree == 2:
        return softplus_quadratic_composition_functions(dtype, dim, enclose)
    if degree == 3:
        return softplus_cubic_composition_functions(dtype, dim, enclose)
    raise ValueError("Softplus composition supports degrees 1, 2, 3")
