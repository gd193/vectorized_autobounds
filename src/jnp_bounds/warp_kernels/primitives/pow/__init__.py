"""Pow Warp implementation: static-exponent scalar enclosures with common generic composition."""

from .enclosures import pow_enclosure_function, pow_ratio_function

__all__ = ["implementation"]

PARAMS = ("exponent", "native")


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import generic_composition_algorithm
    from ...protocols import WarpEnclosureSpec, WarpImplementation

    return WarpImplementation(
        enclosures=tuple(
            WarpEnclosureSpec(
                degree,
                lambda dtype, degree=degree, **params: pow_enclosure_function(
                    dtype, degree, **params
                ),
                params=PARAMS,
                ratio=lambda dtype, degree=degree, **params: pow_ratio_function(
                    dtype, degree, **params
                ),
            )
            for degree in (1, 2, 3)
        ),
        compositions=(generic_composition_algorithm(),),
    )
