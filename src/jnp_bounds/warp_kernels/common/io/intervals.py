"""Native interval storage codecs, selected through the interval backend registry."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval, MidpointRadius

import warp as wp

from ..interval_arithmetic import midpoint_radius_functions
from ..types import dtype_to_vec2_map


@cache
def _identity_pack(dtype):
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def pack(value: interval) -> interval:
        return value

    return pack


@cache
def _prepare_midpoint_radius(dtype, n):
    interval = dtype_to_vec2_map[dtype]
    pack, _ = midpoint_radius_functions(dtype)
    alpha, beta = ia.midpoint_radius_matmul_factors(n, wp.dtype_to_jax(dtype))

    @wp.func
    def prepare(value: interval) -> interval:
        packed = pack(value)
        return interval(
            packed[0],
            dtype(wp.static(alpha)) * wp.abs(packed[0]) + dtype(wp.static(beta)) * packed[1],
        )

    return prepare


@cache
def _prepare_endpoints(dtype, n):
    interval = dtype_to_vec2_map[dtype]
    components = wp.types.vector(length=3, dtype=dtype)
    padding = ia.endpoint_matmul_padding(n, wp.dtype_to_jax(dtype))

    @wp.func
    def prepare(value: interval) -> components:
        lo, hi = value[0], value[1]
        return components(lo, hi, dtype(wp.static(padding)) * wp.max(wp.abs(lo), wp.abs(hi)))

    return prepare


@dataclass(frozen=True)
class IntervalCodec:
    representation: type
    components: Callable
    rebuild: Callable
    requires_conversion: bool = False
    prepared_components: int | None = None
    prepare_device: Callable | None = None

    device_functions: Callable = midpoint_radius_functions
    packed_prepared: bool = False


    def unpack(self, dtype):
        return self.device_functions(dtype)[1] if self.requires_conversion else _identity_pack(dtype)

    def coefficient_pack(self, dtype, n):
        if n:
            return self.prepare_device(dtype, n)
        return self.device_functions(dtype)[0] if self.requires_conversion else _identity_pack(dtype)


ENDPOINT_CODEC = IntervalCodec(
    Interval, ia.endpoints, Interval, prepared_components=3,
    prepare_device=_prepare_endpoints, packed_prepared=True,
)
MIDPOINT_RADIUS_CODEC = IntervalCodec(
    MidpointRadius,
    lambda value: (value.midpoint, value.radius),
    MidpointRadius,
    requires_conversion=True,
    prepared_components=2,
    prepare_device=_prepare_midpoint_radius,
)
@cache
def interval_codec(representation):
    if representation == "endpoints":
        representation = Interval
    elif representation == "midpoint_radius":
        representation = MidpointRadius
    elif isinstance(representation, str):
        raise ValueError(f"Unknown interval representation {representation!r}")
    backend = ia.get_interval_backend(representation)
    factory = getattr(backend, "warp_codec", None)
    if factory is None:
        raise NotImplementedError(f"No Warp storage codec for {representation}")
    return factory()
