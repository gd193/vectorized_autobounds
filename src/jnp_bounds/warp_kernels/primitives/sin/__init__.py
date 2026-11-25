"""Sin Warp implementation, and the periodic core shared with cos."""

from .enclosures import COS, SIN, slope_range_function

__all__ = ["implementation", "sincos_implementation"]


def sincos_implementation(order: int):
    """Scalar degrees 1-3; quadratic transfer under both public algorithm names."""
    from ...composition.hooks import derivative_path

    return (SIN, COS)[order].implementation(
        path=lambda dtype, dim, unchecked: derivative_path(
            dtype, slope_range_function(dtype, order), unchecked=unchecked
        ),
    )


def implementation():
    """Describe this primitive without importing launch orchestration."""
    return sincos_implementation(0)
