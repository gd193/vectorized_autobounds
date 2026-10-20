"""Sigmoid Warp implementation: scalar enclosures with common generic composition."""

from .enclosures import sigmoid_enclosure_function, sigmoid_ratio_function

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import generic_composition_algorithm
    from ...protocols import WarpEnclosureSpec, WarpImplementation

    return WarpImplementation(
        enclosures=tuple(
            WarpEnclosureSpec(
                degree,
                lambda dtype, degree=degree: sigmoid_enclosure_function(dtype, degree),
                ratio=lambda dtype, degree=degree: sigmoid_ratio_function(dtype, degree),
            )
            for degree in (1, 2, 3)
        ),
        compositions=(generic_composition_algorithm(),),
    )
