"""Softplus Warp implementation: scalar enclosures, the cheap transfer and generic composition."""

from .enclosures import SOFTPLUS
from .numerics import softplus_secant_function


def softplus_functions(dtype: type, degree: int = 2) -> tuple:
    """(enclose, secant) for embedding in arbitrary kernels.

    enclose is the registered enclosure of this degree; secant is the native
    secant slope the compositions share.
    """
    return SOFTPLUS.enclosure(dtype, degree), softplus_secant_function(dtype)


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import generic_composition_algorithm
    from ...protocols import CompositionAlgorithm, CompositionCapability
    from .compositions import composition_factory

    return SOFTPLUS.implementation(
        compositions=(
            *(
                CompositionAlgorithm(
                    algorithm,
                    composition_factory,
                    (
                        CompositionCapability(1, (1, 2, 3)),
                        CompositionCapability(2, (1, 2, 3)),
                        CompositionCapability(3, (1,)),
                    ),
                )
                for algorithm in ("softplus_cheap", "specialized")
            ),
            generic_composition_algorithm(),
        )
    )
