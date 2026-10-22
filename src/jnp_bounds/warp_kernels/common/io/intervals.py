"""Native interval storage codecs, selected through the interval backend registry."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval, MidpointRadius, ScalarRadius

from ..interval_arithmetic import midpoint_radius_functions


@dataclass(frozen=True)
class IntervalCodec:
    representation: type
    components: Callable
    rebuild: Callable
    requires_conversion: bool = False
    prepared_matmul: bool = False
    compact: bool = False

    device_functions: Callable = midpoint_radius_functions


ENDPOINT_CODEC = IntervalCodec(Interval, ia.endpoints, Interval)
MIDPOINT_RADIUS_CODEC = IntervalCodec(
    MidpointRadius,
    lambda value: (value.midpoint, value.radius),
    MidpointRadius,
    requires_conversion=True,
    prepared_matmul=True,
)
SCALAR_RADIUS_CODEC = IntervalCodec(
    ScalarRadius,
    lambda value: (value.midpoint, value.radius),
    ScalarRadius,
    requires_conversion=True,
    compact=True,
)


@cache
def interval_codec(representation):
    if representation == "endpoints":
        representation = Interval
    elif representation == "midpoint_radius":
        representation = MidpointRadius
    elif representation == "scalar_radius":
        representation = ScalarRadius
    elif isinstance(representation, str):
        raise ValueError(f"Unknown interval representation {representation!r}")
    backend = ia.get_interval_backend(representation)
    factory = getattr(backend, "warp_codec", None)
    if factory is None:
        raise NotImplementedError(f"No Warp storage codec for {representation}")
    return factory()
