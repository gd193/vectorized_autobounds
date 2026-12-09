"""GELU Warp implementation: scalar enclosures and quadratic transfer."""

from .enclosures import GELU, derivative_range_function, secant_range_function, value_range

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...composition.hooks import secant_path

    return GELU.implementation(
        path=lambda dtype, dim: secant_path(
            dtype,
            derivative_range_function(dtype),
            secant_range_function(dtype),
        ),
    )


def sharp_implementation():
    """Add the scalar float32 stationary search to the GELU path provider."""
    from jnp_bounds.primitive_constants import gelu as constants
    from ...composition.gate_stationary import sharp_gate

    return sharp_gate(
        implementation(), value_range, __file__,
        constants._GELU_A, constants._GELU_B, constants._GELU_MINIMUM, 6,
    )
