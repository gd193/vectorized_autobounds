"""Exact-GELU Warp implementation: scalar enclosures and quadratic transfer."""

from .enclosures import GELU, derivative_range_function, secant_range_function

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
