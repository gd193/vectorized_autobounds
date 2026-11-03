"""Sin Warp implementation, and the periodic core shared with cos."""

from .enclosures import COS, SIN, slope_range_function

__all__ = ["implementation", "sincos_implementation"]


def sincos_implementation(order: int):
    """Scalar degrees 1-3; quadratic transfer under both public algorithm names."""
    from ...common.composition import quadratic_transfer_algorithms

    return (SIN, COS)[order].implementation(
        compositions=quadratic_transfer_algorithms(lambda dtype: slope_range_function(dtype, order))
    )


def implementation():
    """Describe this primitive without importing launch orchestration."""
    return sincos_implementation(0)
