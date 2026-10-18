"""Sigmoid Warp provider: scalar enclosures with common generic composition."""

from .enclosures import (
    sigmoid_cubic_ratio_function,
    sigmoid_enclosure_function,
    sigmoid_linear_ratio_function,
    sigmoid_ratio_function,
)

__all__ = [
    "provider",
    "sigmoid_cubic_ratio_function",
    "sigmoid_enclosure_function",
    "sigmoid_linear_ratio_function",
    "sigmoid_ratio_function",
]

ENCLOSURE_FACTORIES = {
    degree: (lambda dtype, degree=degree: sigmoid_enclosure_function(dtype, degree))
    for degree in (1, 2, 3)
}


def provider():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import generic_composition_algorithm
    from ...protocols import EnclosureProvider, EnclosureSpec

    return EnclosureProvider(
        id="sigmoid/stable",
        primitive="sigmoid",
        enclosures=tuple(
            EnclosureSpec(degree, factory) for degree, factory in ENCLOSURE_FACTORIES.items()
        ),
        compositions=(generic_composition_algorithm(),),
    )
