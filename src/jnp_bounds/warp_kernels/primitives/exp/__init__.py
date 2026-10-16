"""Exp Warp provider: scalar enclosures with common generic composition."""

from .enclosures import (
    exp_cubic_ratio_function,
    exp_enclosure_function,
    exp_linear_ratio_function,
    exp_quadratic_ratio_function,
    exp_ratio_function,
)

__all__ = [
    "exp_cubic_ratio_function",
    "exp_enclosure_function",
    "exp_linear_ratio_function",
    "exp_quadratic_ratio_function",
    "exp_ratio_function",
    "provider",
]

ENCLOSURE_FACTORIES = {
    degree: (lambda dtype, degree=degree: exp_enclosure_function(dtype, degree))
    for degree in (1, 2, 3)
}


def provider():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import generic_composition_algorithm
    from ...protocols import EnclosureProvider, EnclosureSpec

    return EnclosureProvider(
        id="exp/stable",
        primitive="exp",
        enclosures=tuple(
            EnclosureSpec(degree, factory) for degree, factory in ENCLOSURE_FACTORIES.items()
        ),
        compositions=(generic_composition_algorithm(),),
    )
