"""Sin Warp implementation, and the periodic core shared with cos."""

from .enclosures import COS, SIN, slope_range_function

__all__ = ["implementation", "sharp_implementation", "sincos_implementation"]


def sincos_implementation(order: int):
    """Scalar degrees 1-3; quadratic transfer under both public algorithm names."""
    from ...composition.hooks import derivative_path

    from ...common.trigonometry import HEADERS

    return (SIN, COS)[order].implementation(
        native_headers=HEADERS,
        path=lambda dtype, dim: derivative_path(
            dtype, slope_range_function(dtype, order)
        ),
    )


def implementation():
    """Describe this primitive without importing launch orchestration."""
    return sincos_implementation(0)


def sharp_implementation():
    """Bind the scalar FP32 quadratic composition for sin."""
    from .stationary import sharp_periodic

    return sharp_periodic(implementation(), 0)
