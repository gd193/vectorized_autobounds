"""Sin Warp implementation, and the periodic core shared with cos."""

from .enclosures import sincos_enclosure_function, sincos_ratio_function

__all__ = ["implementation", "sincos_implementation"]


def sincos_implementation(order: int):
    """Scalar degrees 1-2; the degree-2 transfer as "standard"; generic composition."""
    from ...common.composition import generic_composition_algorithm
    from ...protocols import WarpEnclosureSpec, WarpImplementation
    from .composition import transfer_algorithm

    return WarpImplementation(
        enclosures=tuple(
            WarpEnclosureSpec(
                degree,
                lambda dtype, degree=degree: sincos_enclosure_function(dtype, order, degree),
                ratio=lambda dtype, degree=degree: sincos_ratio_function(dtype, order, degree),
            )
            for degree in (1, 2)
        ),
        compositions=(transfer_algorithm(order), generic_composition_algorithm(degrees=(1, 2))),
    )


def implementation():
    """Describe this primitive without importing launch orchestration."""
    return sincos_implementation(0)
