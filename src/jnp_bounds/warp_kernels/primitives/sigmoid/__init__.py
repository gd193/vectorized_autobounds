"""Sigmoid Warp implementation: scalar enclosures and quadratic transfer."""

from .enclosures import SIGMOID, derivative_range_function, value_range

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...composition.hooks import derivative_path
    from ..tanh.stationary import stationary

    return SIGMOID.implementation(
        path=lambda dtype, dim: derivative_path(
            dtype, derivative_range_function(dtype)
        ),
        stationary=stationary,
        value_range=value_range,
    )
