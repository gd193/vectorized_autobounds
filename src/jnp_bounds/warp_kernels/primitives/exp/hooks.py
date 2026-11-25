"""Domain hook for the exponential secant path."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map


@cache
def any_domain(dtype):
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def valid(v: interval, u: interval) -> bool:
        return True

    return valid
