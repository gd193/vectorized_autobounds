"""Sin Warp implementation, and the periodic core shared with cos."""

from .enclosures import COS, SIN

__all__ = ["implementation", "sincos_implementation"]


def sincos_implementation(order: int):
    """Scalar degrees 1-2; the degree-2 transfer as "standard"; generic composition."""
    from ...common.composition import generic_composition_algorithm
    from .composition import transfer_algorithm

    primitive = (SIN, COS)[order]
    return primitive.implementation(
        compositions=(transfer_algorithm(order), generic_composition_algorithm(degrees=(1, 2)))
    )


def implementation():
    """Describe this primitive without importing launch orchestration."""
    return sincos_implementation(0)
