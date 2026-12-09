"""Shared degree-two scalar composition geometry and candidate hull."""

from functools import cache
from typing import Any

import warp as wp

from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add
from jnp_bounds.warp_kernels.composition.nodes import layout


@cache
def bisection_function(dtype, state_type, residual):
    steps = 15 if dtype == wp.float32 else 30

    # Keep both bracket endpoints in registers across the caller.
    @wp.func(inline=True)
    def bisect(state: state_type, lo: dtype, hi: dtype, left_positive: bool):
        l, u = lo, hi
        # A counted while loop emits a single residual evaluation in the loop body.
        remaining = int(wp.static(steps))
        while remaining > 0:
            mid = dtype(0.5) * l + dtype(0.5) * u
            left = (residual(state, mid) >= dtype(0)) == left_positive
            l = wp.where(left, mid, l)
            u = wp.where(left, u, mid)
            remaining -= 1
        return l, u

    return bisect


@cache
def preimages_function(dtype):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    top = layout(dtype, 1, 2).top

    @wp.func
    def preimages(g: dtype, a: dtype, delta: dtype) -> top:
        if a == dtype(0):
            if g == dtype(0):
                return top(dtype(wp.inf))
            return top(divide(delta, g), dtype(wp.inf))
        if delta == dtype(0):
            return top(dtype(0), divide(-g, a))
        disc = fma(dtype(4) * a, delta, g * g)
        if disc < dtype(0):
            return top(dtype(wp.inf))
        # The far root uses a sum of like signs. Use the root product for the near root.
        q = dtype(0.5) * (g + wp.copysign(wp.sqrt(disc), g))
        return top(divide(delta, q), divide(-q, a))

    return preimages


@cache
def transfer_function(
    dtype, dim, linear, ratio, stationary, *,
    evaluate=None, cap=None, domain=None, increasing=True, argument_scale=1, image_scale=1,
    bands=1, partition=None,
):
    """Fold private register-local stationary extrema into the admitted candidate hull.

    The stationary hook returns the bounds and the primitive's register
    state for linear(state, a) and ratio(state, delta, y). Each branch
    receives its clip offsets in (lower near/far, upper near/far) order. The optional
    evaluation hook computes the composed coefficient at one candidate.
    Positive scales let affinely related primitives use the same hooks.
    A partition supplies monotone bands with shared boundaries at turning levels.
    """
    if dim != 1 or dtype not in (wp.float32, wp.float64):
        raise ValueError("Sharp scalar composition requires one-dimensional float32 or float64 quadratics")
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    cuts_type = wp.types.vector(length=4, dtype=dtype)
    types = layout(dtype, dim, 2)
    prepared, top = types.prepared, types.top
    preimages = preimages_function(dtype)

    @wp.func
    def everywhere(c: dtype, lower: dtype, upper: dtype):
        return True

    @wp.func
    def uncapped(g: dtype, au: dtype, upper: dtype):
        return upper

    @wp.func(inline=True)
    def full_band(c: dtype, yl: dtype, yu: dtype, band: int):
        return yl, yu, wp.static(increasing)

    check_domain = domain or everywhere
    cap_upper = cap or uncapped
    band_limits = partition or full_band

    @wp.func
    def from_ratio(state: Any, g: dtype, a: dtype, h: dtype, t: dtype, delta: dtype, y: dtype) -> dtype:
        return fma(ratio(state, delta, y) * h, h, linear(state, a))

    coefficient = evaluate or from_ratio

    @wp.func
    def clip_cuts(g: dtype, a: dtype, c: dtype, yl: dtype, yu: dtype):
        at_lower = preimages(g, a, yl - c)
        at_upper = preimages(g, a, yu - c)
        return cuts_type(at_lower[0], at_lower[1], at_upper[0], at_upper[1])

    # CUDA would otherwise be free to return the hull through a stack slot.
    @wp.func(inline=True)
    def candidate_hull(
        c: dtype,
        g: dtype,
        al: dtype,
        au: dtype,
        lo: dtype,
        hi: dtype,
        yl: dtype,
        yu: dtype,
        clip: bool,
        rises: bool,
    ):
        lower_cuts = cuts_type(dtype(wp.inf))
        upper_cuts = cuts_type(dtype(wp.inf))
        if clip:
            lower_cuts = clip_cuts(g, al, c, yl, yu)
            upper_cuts = clip_cuts(g, au, c, yl, yu)
        amin, amax = wp.where(rises, al, au), wp.where(rises, au, al)
        low_cuts = wp.where(rises, lower_cuts, upper_cuts)
        high_cuts = wp.where(rises, upper_cuts, lower_cuts)
        lower, upper, state = stationary(c, g, amin, amax, lo, hi, yl, yu, clip, low_cuts, high_cuts)
        # Stream the center, box endpoints, clip cuts and stationary points
        # of the constant clip branches. Unroll the slots to keep the
        # preimages in registers and specialize the geometry of each slot.
        for i in range(16):
            if wp.static(i < 6) or clip:
                slot = i // 2
                upper_argument = (i & 1) != 0
                a = wp.where(upper_argument, au, al)
                t = dtype(0)
                level = wp.where(upper_argument, yu, yl)
                constant = slot == 7
                active = not constant or g != dtype(0)
                cut = slot >= 3 and slot < 7
                low_level = slot < 5
                if slot == 0:
                    # The center limit must be approached through feasible offsets.
                    if clip and lo != hi:
                        if g == dtype(0):
                            active = (yl < c or au >= dtype(0)) and (
                                yu > c or al <= dtype(0)
                            )
                            if (upper_argument and yu == c and a > dtype(0)) or (
                                not upper_argument and yl == c and a < dtype(0)
                            ):
                                a = dtype(0)
                        else:
                            left_rises = g < dtype(0)
                            active = (
                                (lo < dtype(0) and wp.where(left_rises, c < yu, c > yl))
                                or (hi > dtype(0) and wp.where(left_rises, c > yl, c < yu))
                            )
                    active = active and yl <= c and c <= yu
                elif slot < 3:
                    t = wp.where(slot == 1, lo, hi)
                    active = t != dtype(0)
                    if clip:
                        dl, du = yl - c, yu - c
                        ql = t * fma(al, t, g)
                        qu = t * fma(au, t, g)
                        active = active and ql <= du and qu >= dl
                        constant = wp.where(upper_argument, qu > du, ql < dl)
                elif cut:
                    cuts = wp.where(upper_argument, upper_cuts, lower_cuts)
                    near = (slot & 1) != 0
                    t = wp.where(
                        near, wp.where(low_level, cuts[0], cuts[2]),
                        wp.where(low_level, cuts[1], cuts[3]),
                    )
                    level = wp.where(low_level, yl, yu)
                    active = t != dtype(0)
                if active and lo <= t and t <= hi:
                    h = fma(a, t, g)
                    delta = t * h
                    y = fma(t, h, c)
                    if constant or cut:
                        delta = level - c
                        y = level
                    if slot == 7:
                        r = ratio(state, delta, y)
                        # The derivative vanishes at 2*(f(level)-f(c))/(f'(c)*g).
                        slope = linear(state, dtype(1))
                        prefix_slope = slope * g
                        t = divide((dtype(2) * delta) * fma(delta, r, slope), prefix_slope)
                        active = (
                            t != dtype(0) and lo <= t and t <= hi
                            and t * fma(al, t, g) <= delta
                            and delta <= t * fma(au, t, g)
                        )
                    if active:
                        if constant or cut:
                            inverse = divide(dtype(1), t)
                            h = delta * inverse
                            if constant:
                                a = (fma(-t, g, delta) * inverse) * inverse
                        bound = coefficient(state, g, a, h, t, delta, y)
                        # At an opposite-branch cut, the admitted value is a singleton.
                        upper_bound = upper_argument == rises
                        if upper_bound or (cut and low_level != rises):
                            upper = wp.max(upper, bound)
                        if not upper_bound or (cut and low_level == rises):
                            lower = wp.min(lower, bound)
        return lower, upper

    @wp.func
    def transfer(p: prepared) -> top:
        c, g = p.r[0], p.r[1]
        lo, hi = p.lo[0], p.hi[0]
        yl, yu = p.U[0], p.U[1]
        al, au = p.a[0], p.a[1]
        if not (al <= au and lo <= dtype(0) and dtype(0) <= hi and yl <= c and c <= yu):
            return top(dtype(wp.nan))
        clip = p.restriction[0] != dtype(-wp.inf) or p.restriction[1] != dtype(wp.inf)
        scale = dtype(wp.static(argument_scale))
        c, g, al, au, yl, yu = c * scale, g * scale, al * scale, au * scale, yl * scale, yu * scale
        if not check_domain(c, yl, yu):
            return top(dtype(wp.nan))
        lower, upper = dtype(wp.inf), dtype(-wp.inf)
        for band in range(wp.static(bands)):
            bl, bu, rises = band_limits(c, yl, yu, band)
            if bl <= bu:
                restrict = clip or bl > yl or bu < yu
                low, high = candidate_hull(c, g, al, au, lo, hi, bl, bu, restrict, rises)
                lower, upper = wp.min(lower, low), wp.max(upper, high)
        gain = dtype(wp.static(image_scale))
        return top(gain * lower, gain * cap_upper(g, au, upper))

    return transfer
