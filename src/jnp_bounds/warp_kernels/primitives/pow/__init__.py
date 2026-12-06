"""Pow Warp implementation: static-exponent scalar enclosures with common generic composition."""

from functools import partial

from .candidates import (
    endpoint_curvature,
    inverse_map,
    normal_fixed_valid,
    power_centered,
)
from .enclosures import INTEGER_POW, POW, integer_image, value_range
from .stationary import stationary

__all__ = ["implementation", "integer_implementation"]


def _reciprocal_valid(dtype, dim, *, exponent, **params):
    return normal_fixed_valid(dtype, dim, exponent)


def implementation():
    """Describe this primitive without importing launch orchestration."""

    return POW.implementation(
        value_range=value_range,
        centered=power_centered,
        reciprocal_valid=_reciprocal_valid,
        stationary=stationary,
        candidates=(
            ("inverse_map", inverse_map),
            ("endpoint_curvature", endpoint_curvature),
        ),
    )


def integer_implementation():
    return INTEGER_POW.implementation(
        value_range=integer_image,
        centered=partial(power_centered, native="ipow"),
        reciprocal_valid=_reciprocal_valid,
        stationary=stationary,
    )
