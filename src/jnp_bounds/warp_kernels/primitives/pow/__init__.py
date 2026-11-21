"""Pow Warp implementation: static-exponent scalar enclosures with common generic composition."""

from .enclosures import INTEGER_POW, POW, integer_image, value_range

__all__ = ["implementation", "integer_implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import generic_composition_algorithm
    from .composition import specialized_algorithm

    return POW.implementation(
        compositions=(specialized_algorithm(), generic_composition_algorithm()),
        value_range=value_range,
    )


def integer_implementation():
    from ...common.composition import generic_composition_algorithm
    from .composition import specialized_algorithm

    return INTEGER_POW.implementation(
        compositions=(specialized_algorithm(integer=True), generic_composition_algorithm()),
        value_range=integer_image,
    )
