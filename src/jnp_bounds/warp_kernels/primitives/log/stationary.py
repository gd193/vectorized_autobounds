"""Register-local sharp scalar quadratic composition for log."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants.log import _LOG_T_HIGH, _LOG_T_LOW
from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    outward_step_function,
    upper_fma_function,
)
from jnp_bounds.warp_kernels.common.scalar_math import binary_scaling_functions, fast_divide_f32, fused_multiply_add
from jnp_bounds.warp_kernels.composition.sharp import preimages_function, transfer_function
from jnp_bounds.warp_kernels.composition.sharp_roots import curvature_search, extrema_function

from .enclosures import atanh_series_function


@cache
def _derivative_cuts_f32():
    fma = fused_multiply_add(wp.float32)
    outward = outward_step_function(wp.float32)
    fraction, exponent, scale = binary_scaling_functions(wp.float32)

    @wp.func(inline=True)
    def two_sum(x: float, y: float):
        s = x + y
        z = s - x
        return s, (x - (s - z)) + (y - z)

    @wp.func(inline=True)
    def add_pairs(x: float, xe: float, y: float, ye: float):
        h, he = two_sum(x, y)
        l, le = two_sum(xe, ye)
        # Renormalize the head and tail sums. When the heads cancel,
        # their nonzero difference is at least one aligned head ULP.
        e = he + l
        v = h + e
        tail = (e - (v - h)) + le
        r = v + tail
        return r, tail - (r - v)

    @wp.func(inline=True)
    def quotient(n: float, ne: float, d: float, de: float):
        inv = fast_divide_f32(1.0, d)
        t = n * inv
        return fma(inv, fma(-t, d, n) + fma(-t, de, ne), t)

    @wp.func(inline=True)
    def cuts(c0: float, g0: float, a0: float) -> wp.vec4f:
        # Factor powers of two out of ac and g² separately. In units
        # of 2**k the larger product is in [1/4,1), even for coefficients
        # at opposite ends of the FP32 exponent range. If the smaller
        # product underflows, its relative size is below 2**-123. Even
        # its square root is then below a half-ULP of the dominant root
        # factor. Near cancellation both products and their tails are normal.
        ea, ec, eg = exponent(a0), exponent(c0), exponent(g0)
        a, g = fraction(a0), fraction(g0)
        k = wp.max(ea + ec, 2 * eg)
        ca, gs = scale(c0, ea - k), scale(g0, eg - k)
        ac, gg = fma(a, ca, 0.0), fma(g, gs, 0.0)
        ace, gge = fma(a, ca, -ac), fma(g, gs, -gg)
        # D = ac(4ac-g²). Keep product tails through both differences
        # that determine root multiplicity (g²-4ac) and a center root (g²-3ac).
        d, de = add_pairs(gg, gge, -4.0 * ac, -4.0 * ace)
        if a * d > 0.0:
            return wp.vec4f(wp.inf)
        b, be = two_sum(gg, -2.0 * ac)
        be = be + fma(-2.0, ace, gge)
        s = wp.sqrt(-ac * d)
        se = float(0.0)
        if s > 0.0:
            product = fma(-ac, d, 0.0)
            pe = fma(-ac, d, -product) - fma(ac, de, ace * d)
            se = fast_divide_f32(fma(-s, s, product) + pe, 2.0 * s)
        n, ne = add_pairs(d, de, ac, ace)
        # q = b + sign(b)*sqrt(D) has no cancellation. Use Vieta for
        # the other root. Correct both quotients with their FMA residuals.
        q, qe = two_sum(b, wp.copysign(s, b))
        qe = qe + (be + wp.copysign(1.0, b) * se)
        den = fma(a, g, 0.0)
        t = scale(quotient(-q, -qe, den, fma(a, g, -den)), k - ea - eg)
        p, aq = fma(-g, n, 0.0), fma(a, q, 0.0)
        u = quotient(p, fma(-g, n, -p) - g * ne, aq, fma(a, q, -aq) + a * qe)
        u = scale(u, eg - ea)
        left = outward(wp.vec2f(wp.min(t, u)))
        right = outward(wp.vec2f(wp.max(t, u)))
        return wp.vec4f(left[0], left[1], right[0], right[1])

    return cuts


def _analytic_branch(dtype, Branch, solve, candidate):
    cuts_for = _derivative_cuts_f32()
    up = upper_fma_function(dtype)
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
        # The positive component containing zero includes the whole box
        # if q is concave, has positive minimum, or its vertex lies outside.
        # g² < ac suffices for a positive minimum and |at| < |g|/2
        # keeps the vertex outside. Use directed residuals for both tests.
        at = up(wp.abs(a), wp.max(-lo, hi), 0.0)
        outside = at < 0.5 * wp.abs(g)
        ac_lower = -up(-a, c, 0.0)
        connected = not clip or a < 0.0 or outside or up(g, g, -ac_lower) < 0.0
        # In z=a*t, the nonconstant terms of the prime polynomial
        # are 2(g²-2ac)z + g z². Exclude its roots when their maximum
        # magnitude is smaller than the absolute constant |g(g²-3ac)|.
        ac_upper = up(a, c, 0.0)
        low = -up(-g, g, up(3.0, ac_upper, 0.0))
        high = up(g, g, up(-3.0, ac_lower, 0.0))
        constant = -up(-wp.abs(g), wp.max(low, -high), 0.0)
        linear = wp.max(up(g, g, -2.0 * ac_lower), up(-g, g, 2.0 * ac_upper))
        if connected and constant > up(at, up(wp.abs(g), at, 2.0 * linear), 0.0):
            return hull
        cuts = cuts_for(c, g, a)
        if connected and (cuts[1] < lo or hi < cuts[0]) and (cuts[3] < lo or hi < cuts[2]):
            return hull

        # A clip can leave two pieces. Split convex branches even without
        # clipping: the stationary-value error uses the smallest argument
        # on each cut band, which must occur at an arm endpoint.
        vertex = hi
        if clip or a > 0.0:
            v = fast_divide_f32(dtype(-0.5) * g, a)
            vertex = wp.where(lo < v and v < hi, v, hi)
        l, end = lo, vertex
        while True:
            u = end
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
            if end == hi:
                break
            l, end = vertex, hi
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
            # L_2(x) = -1/2 + x*L_3(x) retains the exact center term.
            third = fma(dtype(0.5), m, tail)
            return fma(x, third, dtype(-0.5)), fma(dtype(-2), tail, inverse_argument - m)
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
