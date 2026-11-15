"""Exp Warp implementation: scalar enclosures, generic composition and quadratic secant transfer."""

from .enclosures import EXP, value_range

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import monotone_quadratic_algorithms

    return EXP.implementation(
        compositions=monotone_quadratic_algorithms(
            EXP,
            positive_domain=False,
        ),
        value_range=value_range,
    )
