"""Swish Warp implementation: scalar enclosures and quadratic transfer."""

from .enclosures import SWISH, derivative_range_function, secant_range_function, value_range

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...composition.hooks import secant_path

    return SWISH.implementation(
        path=lambda dtype, dim: secant_path(
            dtype,
            derivative_range_function(dtype),
            secant_range_function(dtype),
        ),
    )


def sharp_implementation():
    """Add the scalar float32 stationary search to the Swish path provider."""
    from dataclasses import replace

    from .stationary import stationary

    base = implementation()
    return replace(base, hooks=replace(base.hooks, stationary=stationary), value_range=value_range)
