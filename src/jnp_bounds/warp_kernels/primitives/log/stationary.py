"""Register-local sharp scalar quadratic composition for log."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants.log import _LOG_T_HIGH, _LOG_T_LOW
from jnp_bounds.warp_kernels.common.interval_arithmetic import outward_step_function
from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add
from jnp_bounds.warp_kernels.composition.sharp import preimages_function, transfer_function
from jnp_bounds.warp_kernels.composition.sharp_roots import curvature_search, extrema_function

from .enclosures import atanh_series_function


@cache
def _derivative_cuts_f32():
    outward = outward_step_function(wp.float32)

    @wp.func(inline=True)
    def cuts(c: wp.float32, g: wp.float32, a: wp.float32) -> wp.vec4f:
        # In z=a*t the prime polynomial is
        # g*z² + 2*(g²-2ac)*z + g*(g²-3ac). Its quarter-discriminant
        # factors as ac*(4ac-g²). Binary32 products ac and g² and
        # the small integer multiples of ac are exact in binary64.
        # Each difference is correctly rounded, including its sign/zero.
        ad, gd = wp.float64(a), wp.float64(g)
        ac, gg = ad * wp.float64(c), gd * gd
        discriminant = ac * (wp.float64(4) * ac - gg)
        if discriminant < wp.float64(0):
            return wp.vec4f(wp.float32(wp.inf))
        half_b = gg - wp.float64(2) * ac
        q = -half_b - wp.copysign(wp.sqrt(discriminant), half_b)
        # q adds like signs and cannot vanish for nonzero g, a, positive c.
        # Vieta avoids subtractive cancellation even at a center root.
        # All nonzero intermediates are normal binary64 for finite FP32
        # inputs. The differences, product, sqrt, same-sign sum and two
        # divisions accumulate < 10 binary64 unit roundoffs of relative
        # error. One outward FP32 neighbor on either side of the final
        # cast therefore encloses the root, including under/overflow.
        first = wp.float32((q / gd) / ad)
        second = wp.float32(((gg - wp.float64(3) * ac) * gd / q) / ad)
        left = outward(wp.vec2f(wp.min(first, second)))
        right = outward(wp.vec2f(wp.max(first, second)))
        return wp.vec4f(left[0], left[1], right[0], right[1])

    return cuts


def _analytic_branch(dtype, Branch, solve, candidate):
    cuts_for = _derivative_cuts_f32()
    preimages = preimages_function(dtype)
    fma = fused_multiply_add(dtype)

    @wp.func(inline=True)
    def search(p: Branch, cuts: wp.vec4f, l: dtype, u: dtype, upper: bool, hull: dtype):
        i = int(0)
        while i < 3 and l < u:
            cut = wp.where(i == 0, cuts[0], cuts[2])
            end = wp.where(i < 2, wp.clamp(cut, l, u), u)
            # N=t³R' is monotone between derivative roots and N(0)=0.
            # An interval containing zero needs only the existing center candidate.
            if l > dtype(0) or end < dtype(0):
                hull = solve(p, l, end, upper, hull)
            l = end
            if i < 2 and cut <= u:
                right = wp.where(i == 0, cuts[1], cuts[3])
                if l <= right:
                    end = wp.min(right, u)
                    hull = candidate(p, l, end, upper, hull)
                    l = end
            i += 1
        return hull

    @wp.func(inline=True)
    def branch(p: Branch, lo: dtype, hi: dtype, yl: dtype, yu: dtype, clip: bool, upper: bool):
        hull = wp.where(upper, dtype(-wp.inf), dtype(wp.inf))
        c, g, a = p.c, p.g, p.a
        if a == dtype(0) or g == dtype(0):
            return hull  # N is monotone on each side of zero in the positive domain.
        # Exclude an interior derivative root before taking a square root.
        # P(t)=g(g²-3ac)+2a(g²-2ac)t+ga²t². The factor of two
        # leaves slack for rounding the triangle bound in binary64.
        ad, gd = wp.float64(a), wp.float64(g)
        ac, gg = ad * wp.float64(c), gd * gd
        radius = wp.float64(wp.max(-lo, hi))
        at = radius * wp.abs(ad)
        # A vertex outside X, a concave parabola, or a strictly positive
        # minimum keeps the admitted arm connected to the center through y>0.
        connected = not clip or a < dtype(0) or gg < wp.float64(4) * ac or wp.float64(2) * at < wp.abs(gd)
        if connected and wp.abs(gd * (gg - wp.float64(3) * ac)) > wp.float64(2) * at * (
            wp.float64(2) * wp.abs(gg - wp.float64(2) * ac) + wp.abs(gd) * at
        ):
            return hull
        cuts = cuts_for(c, g, a)
        if connected and (cuts[1] < lo or hi < cuts[0]) and (cuts[3] < lo or hi < cuts[2]):
            return hull

        # A supplied range can leave two pieces, one on either side of
        # the vertex. Without clipping the entire offset interval is valid.
        vertex = hi
        if clip:
            vertex = wp.clamp(fast_divide_f32(dtype(-0.5) * g, a), lo, hi)
        k = int(0)
        while k < wp.where(vertex < hi, 2, 1):
            l, u = wp.where(k == 0, lo, vertex), wp.where(k == 0, vertex, hi)
            if clip and l < u:
                dl, du = l * fma(a, l, g), u * fma(a, u, g)
                low, high = yl - c, yu - c
                if wp.max(wp.min(dl, du), low) >= wp.min(wp.max(dl, du), high):
                    u = l
                else:
                    near = (dl <= du) == (g > dtype(0))
                    if dl < low or dl > high:
                        points = preimages(g, a, wp.clamp(dl, low, high))
                        l = wp.where(near, points[0], points[1])
                    if du < low or du > high:
                        points = preimages(g, a, wp.clamp(du, low, high))
                        u = wp.where(near, points[0], points[1])
            hull = search(p, cuts, l, u, upper, hull)
            k += 1
        return hull

    return branch


@cache
def stationary(dtype, dim):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    series = atanh_series_function(dtype, 3)

    @wp.func
    def center(c: dtype) -> dtype:
        return c

    @wp.func(inline=True)
    def factors(c: dtype, delta: dtype, y: dtype):
        x = divide(delta, c)
        inverse_argument = divide(c, y)
        if dtype(_LOG_T_LOW) <= x and x <= dtype(_LOG_T_HIGH):
            m, tail = series(x)
            # L'_2(x) = 1/(1+x) - 2*L_3(x), and L_3 = m/2 + tail.
            return fma(x, tail, -m), fma(dtype(-2), tail, inverse_argument - m)
        b = divide(divide(wp.log(divide(y, c)), x) - dtype(1), x)
        return b, divide(fma(dtype(-2), b, -inverse_argument), x)

    @wp.func
    def linear(c: dtype, a: dtype) -> dtype:
        return divide(a, c)

    @wp.func
    def ratio(c: dtype, delta: dtype, y: dtype) -> dtype:
        b, _ = factors(c, delta, y)
        return divide(divide(b, c), c)

    @wp.func
    def residual(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
        h = fma(a, t, g)
        b, bp = factors(c, t * h, fma(t, h, c))
        return h * fma(divide(h, c) * fma(a, t, h), bp, dtype(2) * a * b)

    @wp.func
    def derivatives(c: dtype, lo: dtype, hi: dtype):
        # |log^(k)(y)| = (k-1)!/y**k, largest at the smallest argument.
        inverse = divide(dtype(1), wp.min(c, wp.min(lo, hi)))
        squared = inverse * inverse
        return squared, dtype(2) * squared * inverse, dtype(6) * squared * squared

    @wp.func
    def domain(c: dtype, yl: dtype, yu: dtype):
        return yl > dtype(0)

    if dtype == wp.float32:
        search = _analytic_branch
    else:
        @wp.func
        def prime(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            # q² N'/t². The reverse second remainder ratio of f' = 1/y is 1/(q² c).
            return fma(g * h, divide(h, c), -a * fma(dtype(4) * a, t, dtype(3) * g))

        @wp.func
        def curvature(c: dtype, g: dtype, a: dtype, lo: dtype, hi: dtype):
            # L(q)=3a*q gives the eligible argument displacement 3c-g²/a.
            if a > dtype(0):
                cut = fma(-g, divide(g, a), dtype(3) * c)
                if lo < cut and cut < hi:
                    return cut
            return hi

        search = curvature_search(prime, curvature)

    extrema = extrema_function(
        dtype, dtype, center, linear, ratio, residual, derivatives, search,
    )
    return transfer_function(dtype, dim, linear, ratio, extrema, domain=domain)
