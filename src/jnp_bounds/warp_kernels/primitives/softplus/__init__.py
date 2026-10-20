"""Independent Softplus degree factories."""

from functools import cache

from .degree1 import softplus_linear_functions, softplus_linear_ratio_function
from .degree2 import softplus_quadratic_functions, softplus_quadratic_ratio_function
from .degree3 import softplus_cubic_functions, softplus_cubic_ratio_function

_DEGREE_FUNCTIONS = {
    1: softplus_linear_functions,
    2: softplus_quadratic_functions,
    3: softplus_cubic_functions,
}
_RATIO_FUNCTIONS = {
    1: softplus_linear_ratio_function,
    2: softplus_quadratic_ratio_function,
    3: softplus_cubic_ratio_function,
}


@cache
def softplus_functions(dtype: type, degree: int = 2) -> tuple:
    """Select independent per-degree device functions in Python.

    Returns (enclose, secant) for embedding in arbitrary kernels. No device
    function contains degree dispatch. Each factory builds only its dependencies.
    """
    if degree not in _DEGREE_FUNCTIONS:
        raise ValueError("Softplus supports degrees 1, 2, 3")
    return _DEGREE_FUNCTIONS[degree](dtype)


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import generic_composition_algorithm
    from ...protocols import (
        CompositionAlgorithm,
        CompositionCapability,
        WarpEnclosureSpec,
        WarpImplementation,
    )
    from .compositions import composition_factory

    return WarpImplementation(
        enclosures=tuple(
            WarpEnclosureSpec(
                degree,
                lambda dtype, degree=degree: softplus_functions(dtype, degree)[0],
                ratio=_RATIO_FUNCTIONS[degree],
            )
            for degree in _DEGREE_FUNCTIONS
        ),
        compositions=(
            CompositionAlgorithm(
                "softplus_cheap",
                composition_factory,
                (
                    CompositionCapability(1, (1, 2, 3)),
                    CompositionCapability(2, (1, 2, 3)),
                    CompositionCapability(3, (1,)),
                ),
            ),
            generic_composition_algorithm(),
        ),
    )
