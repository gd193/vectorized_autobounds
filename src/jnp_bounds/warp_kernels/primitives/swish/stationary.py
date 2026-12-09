"""Sharp scalar quadratic Swish coefficient for the float32 Warp composition."""

from functools import cache
from pathlib import Path
from string import Template

import warp as wp

from ...common.scalar_math import FAST_DIVIDE_F32_BODY
from ...composition.nodes import layout


@wp.func_native(Template(Path(__file__).with_suffix(".inc").read_text()).substitute(
    fast_divide_f32=FAST_DIVIDE_F32_BODY,
))
def _extrema(
    center: wp.float32, slope: wp.float32, lower: wp.float32, upper: wp.float32,
    left: wp.float32, right: wp.float32, ymin: wp.float32, ymax: wp.float32,
) -> wp.vec2: ...


@cache
def stationary(dtype, dim):
    if (dtype, dim) != (wp.float32, 1):
        raise ValueError("Sharp Swish requires a scalar float32 quadratic")
    types = layout(dtype, dim, 2)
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
        return _extrema(c, p.r[1], p.a[0], p.a[1], lo, hi, yl, yu)

    return transfer
