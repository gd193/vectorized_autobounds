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
    from jnp_bounds.primitive_constants import swish as constants
    from ...composition.gate_stationary import sharp_gate

    return sharp_gate(
        implementation(), value_range, __file__,
        constants._SWISH_A, constants._SWISH_B, constants._SWISH_MINIMUM, 12,
    )
