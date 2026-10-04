"""Static selection of specialized Softplus transfer stages."""

from functools import cache

from ....protocols import CompositionFunctions, TransferStages
from .cubic_1d import softplus_cubic_composition_functions
from .linear import softplus_linear_composition_functions
from .quadratic import softplus_quadratic_composition_functions


@cache
def composition_factory(dtype: type, dim: int, degree: int, enclose) -> CompositionFunctions:
    factories = {
        1: softplus_linear_composition_functions,
        2: softplus_quadratic_composition_functions,
        3: softplus_cubic_composition_functions,
    }
    prepare, scalar, compose = factories[degree](dtype, dim, False)
    assert scalar is enclose
    unchecked = None
    if degree == 2 and dim > 1:
        prepare_fast, _, compose_fast = factories[degree](dtype, dim, True)
        unchecked = TransferStages(prepare_fast, compose_fast)
    return CompositionFunctions(enclose, TransferStages(prepare, compose), unchecked)
