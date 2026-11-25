"""Sigmoid Warp implementation: scalar enclosures and quadratic transfer."""

from .enclosures import SIGMOID, derivative_range_function

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...composition.hooks import derivative_path

    return SIGMOID.implementation(
        path=lambda dtype, dim, unchecked: derivative_path(
            dtype, derivative_range_function(dtype), unchecked=unchecked
        ),
    )
