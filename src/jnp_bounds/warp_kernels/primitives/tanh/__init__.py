"""Tanh Warp implementation: scalar enclosures and quadratic transfer."""

from functools import partial

from .enclosures import TANH, derivative_range_function, value_range

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...composition.hooks import derivative_path
    from .stationary import stationary

    return TANH.implementation(
        path=lambda dtype, dim: derivative_path(
            dtype, derivative_range_function(dtype)
        ),
        # tanh(y) = 2 sigmoid(2y) - 1. The translation drops out of the quotient.
        stationary=partial(stationary, argument_scale=2, image_scale=2),
        value_range=value_range,
    )
