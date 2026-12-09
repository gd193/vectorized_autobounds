"""Stationary-point search for scalar quadratic compositions of smooth gates."""

from dataclasses import replace
from functools import cache, partial
from pathlib import Path
from string import Template

import warp as wp

from ..common.scalar_math import FAST_DIVIDE_F32_BODY
from .nodes import layout


def sharp_gate(
    implementation, value_range, module_file, inflection, hessian_turn, minimum, peak_bound
):
    """Bind the primitive math and the three curvature intervals at setup."""
    stationary = partial(
        _stationary, Path(module_file).with_name("stationary.inc"),
        inflection, hessian_turn, minimum, peak_bound,
    )
    return replace(
        implementation, hooks=replace(implementation.hooks, stationary=stationary),
        value_range=value_range,
    )


@cache
def _stationary(source, inflection, hessian_turn, minimum, peak_bound, dtype, dim):
    if (dtype, dim) != (wp.float32, 1):
        raise ValueError("The gate stationary search requires a scalar float32 quadratic")
    body = Template(Path(__file__).with_suffix(".inc").read_text()).substitute(
        activation=source.read_text(), fast_divide_f32=FAST_DIVIDE_F32_BODY,
        inflection=inflection, hessian_turn=hessian_turn, minimum=minimum, peak_bound=peak_bound,
    )

    @wp.func_native(body)
    def extrema(
        center: wp.float32, slope: wp.float32, lower: wp.float32, upper: wp.float32,
        left: wp.float32, right: wp.float32, ymin: wp.float32, ymax: wp.float32,
    ) -> wp.vec2: ...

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
        return extrema(c, p.r[1], p.a[0], p.a[1], lo, hi, yl, yu)

    return transfer
