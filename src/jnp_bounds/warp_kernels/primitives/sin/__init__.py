"""Sin Warp provider, and the periodic core shared with cos."""

from .enclosures import (
    sin_linear_ratio_function,
    sin_quadratic_ratio_function,
    sincos_enclosure_function,
)

__all__ = [
    "provider",
    "sin_linear_ratio_function",
    "sin_quadratic_ratio_function",
    "sincos_provider",
]


def sincos_provider(order: int, name: str):
    """Scalar degrees 1-2; the degree-2 transfer as "standard"; generic composition."""
    from ...common.composition import generic_composition_algorithm
    from ...protocols import EnclosureProvider, EnclosureSpec
    from .composition import transfer_algorithm

    return EnclosureProvider(
        id=name,
        primitive=name,
        enclosures=tuple(
            EnclosureSpec(
                degree,
                lambda dtype, degree=degree: sincos_enclosure_function(dtype, order, degree),
            )
            for degree in (1, 2)
        ),
        compositions=(transfer_algorithm(order), generic_composition_algorithm(degrees=(1, 2))),
    )


def provider():
    """Describe this primitive without importing launch orchestration."""
    return sincos_provider(0, "sin")
