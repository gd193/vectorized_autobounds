"""Log secant domain and centered alternative."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.interval_arithmetic import normal_interval_arithmetic
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map
from jnp_bounds.warp_kernels.composition.hooks import monotone_fixed_valid
from jnp_bounds.warp_kernels.composition.nodes import CenteredHooks, centered, layout

from .enclosures import LOG


@cache
def positive_domain(dtype):
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def valid(v: interval, u: interval) -> bool:
        return v[0] > dtype(0) and u[0] > dtype(0)

    return valid


@cache
def centered_candidate(dtype, dim, *, unchecked):
    types = layout(dtype, dim, 2)
    interval, prepared, real, top = types.interval, types.prepared, types.real, types.top
    top1 = LOG.functions(dtype, 1)["top"]
    _, add, points, point, mul, _, _, _ = normal_interval_arithmetic(dtype)
    fixed_valid = monotone_fixed_valid(dtype, dim)

    @wp.func
    def ratios(c: dtype, u: interval, curve: interval) -> interval:
        return top1(c, u[0], u[1])

    @wp.func
    def offset(p: prepared) -> interval:
        return p.offset

    @wp.func
    def active_terms(
        p: prepared,
        gi: dtype,
        gj: dtype,
        q: interval,
        a: interval,
        factor: interval,
        secant: interval,
    ):
        return q, mul(factor, a)

    @wp.func
    def valid(p: prepared, slope: dtype, output: real, curve: interval) -> bool:
        c = p.r[0]
        return fixed_valid(p, slope, output) and c > dtype(0) and dtype(0) < p.U[0] <= c <= p.U[1]

    transfer = centered(
        dtype, dim, CenteredHooks(ratios, offset, mul, add, points, point, active_terms, valid)
    )

    @wp.func(module="unique")
    def candidate(p: prepared, curve: interval, slope: dtype, output: real, base: top) -> top:
        value, _ = transfer(p, curve, slope, output)
        return value

    return candidate
