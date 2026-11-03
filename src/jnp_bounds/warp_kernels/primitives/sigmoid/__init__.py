"""Sigmoid Warp implementation: scalar enclosures and quadratic transfer."""

from .enclosures import SIGMOID, derivative_range_function

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import quadratic_transfer_algorithms

    return SIGMOID.implementation(
        compositions=quadratic_transfer_algorithms(derivative_range_function)
    )
