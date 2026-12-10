"""Common input contract for scalar quadratic native searches."""

from dataclasses import replace
from functools import cache, partial

import warp as wp

from ..protocols import as_warp_dtype
from .nodes import layout


def bind_sharp(implementation, value_range, extrema, headers):
    return replace(
        implementation, value_range=value_range, native_headers=headers,
        hooks=replace(implementation.hooks, stationary=partial(guarded_stationary, extrema)),
    )


def guarded_stationary(extrema, dtype, dim):
    if (as_warp_dtype(dtype), int(dim)) != (wp.float32, 1):
        raise ValueError("Stationary search requires a scalar float32 quadratic")
    return _guarded_stationary(extrema)


@cache
def _guarded_stationary(extrema):
    types = layout(wp.float32, 1, 2)
    prepared, top = types.prepared, types.top

    @wp.func
    def transfer(p: prepared) -> top:
        c, lo, hi = p.r[0], p.lo[0], p.hi[0]
        yl, yu = p.restriction[0], p.restriction[1]
        if not (
            p.a[0] <= p.a[1] and lo <= 0.0 and 0.0 <= hi and yl <= c and c <= yu
            and wp.isfinite(c) and wp.isfinite(p.r[1])
        ):
            return top(wp.nan)
        return extrema(c, p.r[1], p.a[0], p.a[1], lo, hi, yl, yu)

    return transfer
