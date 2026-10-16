"""Independent Softplus degree factories."""

from functools import cache

from jnp_bounds.warp_kernels.common.transcendentals import transcendentals

from .degree1 import softplus_linear_functions, softplus_linear_ratio_function
from .degree2 import softplus_quadratic_functions, softplus_quadratic_ratio_function
from .degree3 import softplus_cubic_functions, softplus_cubic_ratio_function
from .numerics import softplus_secant_function

ENCLOSURE_FACTORIES = {
    1: lambda dtype: softplus_linear_functions(dtype)[0],
    2: lambda dtype: softplus_quadratic_functions(dtype)[0],
    3: lambda dtype: softplus_cubic_functions(dtype)[0],
}


@cache
def softplus_functions(dtype: type, degree: int = 2) -> tuple:
    """Select independent per-degree device functions in Python.

    Returns (enclose, secant) for embedding in arbitrary kernels. No device
    function contains degree dispatch. Each factory builds only its dependencies.
    """
    factories = {
        1: softplus_linear_functions,
        2: softplus_quadratic_functions,
        3: softplus_cubic_functions,
    }
    if degree not in factories:
        raise ValueError("Softplus supports degrees 1, 2, 3")
    return factories[degree](dtype)


@cache
def softplus_ratio_functions(dtype: type) -> tuple:
    """All ratio evaluators for numerical audits; kernel factories select one."""
    log1p, _ = transcendentals(dtype)
    return (
        softplus_quadratic_ratio_function(dtype),
        softplus_cubic_ratio_function(dtype),
        softplus_linear_ratio_function(dtype),
        softplus_secant_function(dtype),
        log1p,
    )


def provider():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import generic_composition_algorithm
    from ...protocols import (
        CompositionAlgorithm,
        CompositionCapability,
        EnclosureProvider,
        EnclosureSpec,
    )
    from .compositions import composition_factory

    return EnclosureProvider(
        id="softplus/stable",
        primitive="softplus",
        enclosures=tuple(
            EnclosureSpec(degree, factory) for degree, factory in ENCLOSURE_FACTORIES.items()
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
