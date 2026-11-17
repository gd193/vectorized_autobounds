"""Pow Warp implementation: static-exponent scalar enclosures with common generic composition."""

from .enclosures import POW, value_range

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import generic_composition_algorithm
    from .composition import specialized_algorithm

    return POW.implementation(
        compositions=(specialized_algorithm(), generic_composition_algorithm()),
        value_range=value_range,
    )
