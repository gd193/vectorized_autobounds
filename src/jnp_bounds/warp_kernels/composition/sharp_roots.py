"""Register-local stationary candidates of a smooth quadratic endpoint branch."""

from functools import cache, partial
from typing import Any

import warp as wp

from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add
from jnp_bounds.warp_kernels.composition.sharp import bisection_function, preimages_function


@wp.func
def _crosses(l: Any, u: Any):
    return (l < type(l)(0) and u > type(u)(0)) or (l > type(l)(0) and u < type(u)(0))


@cache
def extrema_function(
    dtype, state_type, center, linear, ratio, residual, derivatives, branch_search,
):
    """Bind the smooth branch solver to primitive-local register hooks."""
    fma = fused_multiply_add(dtype)
    cuts_type = wp.types.vector(length=4, dtype=dtype)

    @wp.struct
    class Branch:
        state: state_type
        c: dtype
        g: dtype
        a: dtype

    @wp.func
    def sign(p: Branch, t: dtype) -> dtype:
        return residual(p.state, p.c, p.g, p.a, t)

    bisect = bisection_function(dtype, Branch, sign)

    @wp.func
    def displacement(p: Branch, t: dtype) -> dtype:
        return t * fma(p.a, t, p.g)

    @wp.func(inline=True)
    def candidate(p: Branch, l: dtype, u: dtype, upper: bool, hull: dtype) -> dtype:
        t = dtype(0.5) * l + dtype(0.5) * u
        radius = wp.max(t - l, u - t)
        h = wp.max(wp.abs(fma(p.a, l, p.g)), wp.abs(fma(p.a, u, p.g)))
        twice_a = dtype(2) * p.a
        slope = wp.max(wp.abs(fma(twice_a, l, p.g)), wp.abs(fma(twice_a, u, p.g)))
        ml = p.c + displacement(p, l)
        mu = p.c + displacement(p, u)
        m2, m3, m4 = derivatives(p.c, ml, mu)
        da, dh, db = wp.abs(p.a) * radius, h * radius, slope * radius
        # Integrating (1-u) f''(c+u*delta) bounds b, b', b'' by
        # m2/2, m3/6 and m4/12. At a stationary point R'=0, so half
        # the bound on |R''| times radius² covers its value.
        error = dtype(0.5) * m2 * da * da + ((dtype(2) * da * db + da * dh) * h) * (m3 * dtype(1.0 / 6.0))
        error += (h * db) * (h * db) * (m4 * dtype(1.0 / 24.0))
        h = fma(p.a, t, p.g)
        delta = t * h
        r = ratio(p.state, delta, fma(t, h, p.c))
        value = fma(r * h, h, linear(p.state, p.a))
        return wp.where(upper, wp.max(hull, value + error), wp.min(hull, value - error))

    @wp.func(inline=True)
    def solve(p: Branch, l: dtype, u: dtype, upper: bool, hull: dtype) -> dtype:
        if l >= u:
            return hull
        fl, fu = sign(p, l), sign(p, u)
        if _crosses(fl, fu):
            bl, bu = bisect(p, l, u, fl >= dtype(0))
            return candidate(p, bl, bu, upper, hull)
        if fl == dtype(0) or fu == dtype(0):
            t = wp.where(fl == dtype(0), l, u)
            return candidate(p, t, t, upper, hull)
        return hull

    branch = branch_search(dtype, Branch, solve, candidate)

    # Keep the tuple result in registers when NVRTC would outline this helper.
    @wp.func(inline=True)
    def extrema(
        c: dtype, g: dtype, al: dtype, au: dtype, lo: dtype, hi: dtype,
        yl: dtype, yu: dtype, clip: bool, lower_cuts: cuts_type, upper_cuts: cuts_type,
    ):
        state = center(c)
        lower, upper = dtype(wp.inf), dtype(-wp.inf)
        i = int(0)
        while i < 2:
            upper_branch = i != 0
            a = wp.where(upper_branch, au, al)
            bound = branch(Branch(state, c, g, a), lo, hi, yl, yu, clip, upper_branch)
            lower = wp.where(upper_branch, lower, bound)
            upper = wp.where(upper_branch, bound, upper)
            i += 1
        return lower, upper, state

    return extrema


@cache
def curvature_search(prime, curvature_level):
    """Partition a clipped quadratic arm by curvature, then bracket zeros of N'."""
    return partial(_curvature_branch, prime, curvature_level)


def _curvature_branch(prime, curvature_level, dtype, Branch, solve, candidate):
    fma = fused_multiply_add(dtype)
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    preimages = preimages_function(dtype)

    @wp.func
    def prime_sign(p: Branch, t: dtype) -> dtype:
        return prime(p.state, p.c, p.g, p.a, t)

    bisect_prime = bisection_function(dtype, Branch, prime_sign)

    # Keep the four nested search loops rolled. Warp expands short range loops,
    # which duplicates the residual and candidate code at every subdivision.
    @wp.func(inline=True)
    def isolate(p: Branch, l: dtype, u: dtype, upper: bool, hull: dtype) -> dtype:
        if l >= u:
            return hull
        fl, fu = prime_sign(p, l), prime_sign(p, u)
        pl, pu = u, u
        if _crosses(fl, fu):
            pl, pu = bisect_prime(p, l, u, fl >= dtype(0))
            # The unresolved N' cut can contain a stationary point.
            hull = candidate(p, pl, pu, upper, hull)
        i = int(0)
        while i < 2:
            sl, su = wp.where(i == 0, l, pu), wp.where(i == 0, pl, u)
            hull = solve(p, sl, su, upper, hull)
            i += 1
        return hull

    @wp.func
    def offset(
        p: Branch, delta: dtype, dl: dtype, du: dtype, left: dtype, right: dtype, near: bool,
    ) -> dtype:
        if delta == dl:
            return left
        if delta == du:
            return right
        points = preimages(p.g, p.a, delta)
        return wp.where(near, points[0], points[1])

    @wp.func(inline=True)
    def branch(p: Branch, lo: dtype, hi: dtype, yl: dtype, yu: dtype, clip: bool, upper: bool) -> dtype:
        hull = wp.where(upper, dtype(-wp.inf), dtype(wp.inf))
        vertex = dtype(0)
        if p.a != dtype(0):
            vertex = wp.clamp(divide(dtype(-0.5) * p.g, p.a), lo, hi)
        lo_vertex, hi_vertex = wp.min(vertex, dtype(0)), wp.max(vertex, dtype(0))
        i = int(0)
        while i < 3:
            left = wp.where(i == 0, lo, wp.where(i == 1, lo_vertex, hi_vertex))
            right = wp.where(i == 0, lo_vertex, wp.where(i == 1, hi_vertex, hi))
            if left < right:
                dl, du = left * fma(p.a, left, p.g), right * fma(p.a, right, p.g)
                lower = wp.max(wp.min(dl, du), yl - p.c)
                end = wp.min(wp.max(dl, du), yu - p.c)
                near = p.a == dtype(0) or ((dl <= du) == (wp.copysign(dtype(1), p.g) > dtype(0)))
                if lower < end:
                    cut = curvature_level(p.c, p.g, p.a, lower, end)
                    tl = offset(p, lower, dl, du, left, right, near)
                    tu = offset(p, end, dl, du, left, right, near)
                    tcut = offset(p, cut, dl, du, left, right, near)
                    l, u = wp.min(tl, tu), wp.max(tl, tu)
                    k = int(0)
                    while k < 2:
                        sl = wp.where(k == 0, l, tcut)
                        su = wp.where(k == 0, tcut, u)
                        hull = isolate(p, sl, su, upper, hull)
                        k += 1
            i += 1
        return hull

    return branch
