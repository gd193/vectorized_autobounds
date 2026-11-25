"""Exp Warp implementation: scalar enclosures, generic composition and quadratic secant transfer."""

from .enclosures import EXP, value_range

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...composition.hooks import monotone_path
    from .hooks import any_domain

    return EXP.implementation(
        path=lambda dtype, dim, unchecked: monotone_path(
            dtype,
            dim,
            EXP.ratio(dtype, 1),
            EXP.functions(dtype, 1)["top"],
            any_domain(dtype),
            increasing=True,
        ),
        value_range=value_range,
    )
