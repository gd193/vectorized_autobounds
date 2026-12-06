"""Register-local sharp quadratic compositions of powers."""

from fractions import Fraction
from functools import cache
from math import prod

import warp as wp

from jnp_bounds.primitive_constants import pow as source
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add, horner_function
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.composition.sharp import preimages_function, transfer_function
from jnp_bounds.warp_kernels.composition.sharp_roots import extrema_function

from .enclosures import INTEGER_POW, POW, _native_integer_power, native_roots


@cache
def _reciprocal(dtype, dim):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    cuts_type = wp.types.vector(length=4, dtype=dtype)

    @wp.func
    def linear(c: dtype, a: dtype) -> dtype:
        return divide(divide(-a, c), c)

    @wp.func
    def ratio(c: dtype, delta: dtype, y: dtype) -> dtype:
        return divide(divide(divide(dtype(1), c), c), y)

    @wp.func
    def domain(c: dtype, yl: dtype, yu: dtype):
        return yl > dtype(0) or yu < dtype(0)

    @wp.func
    def branch(c: dtype, g: dtype, a: dtype, lo: dtype, hi: dtype, yl: dtype, yu: dtype, upper: bool):
        identity = wp.where(upper, dtype(-wp.inf), dtype(wp.inf))
        bound = identity
        if a != dtype(0):
            first = divide(-g, a)
            if first != dtype(0) and lo <= first and first <= hi and yl <= c and c <= yu:
                bound = linear(c, a)
            if g != dtype(0):
                # R'(t) has numerator (at+s)(2ca-s²-sat). At the second
                # root the coefficient is a*s²/(c²*(4ac-s²)).
                ac2 = (dtype(2) * a) * c
                s2 = g * g
                second = divide(divide(ac2 - s2, g), a)
                y = fma(second, fma(a, second, g), c)
                if second != dtype(0) and lo <= second and second <= hi and yl <= y and y <= yu:
                    v = divide(divide(a, c), c) * divide(s2, dtype(2) * ac2 - s2)
                    bound = wp.where(upper, wp.max(bound, v), wp.min(bound, v))
        return bound

    @wp.func
    def extrema(
        c: dtype, g: dtype, al: dtype, au: dtype, lo: dtype, hi: dtype,
        yl: dtype, yu: dtype, clip: bool, upper_cuts: cuts_type,
    ):
        lower = branch(c, g, al, lo, hi, yl, yu, False)
        upper = branch(c, g, au, lo, hi, yl, yu, True)
        return lower, upper, c

    return transfer_function(dtype, dim, linear, ratio, extrema, domain=domain, increasing=False)


@cache
def _integer_factors(dtype, exponent):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    bits = tuple(bit == "1" for bit in f"{abs(exponent):b}"[1:])
    values = wp.types.vector(length=7, dtype=dtype)

    @wp.func(inline=True)
    def multiply(left: values, right: values, delta: dtype) -> values:
        fc, fp, fy, fq, fs, fb, fd = left[0], left[1], left[2], left[3], left[4], left[5], left[6]
        gc, gp, gy, gq, gs, gb, gd = right[0], right[1], right[2], right[3], right[4], right[5], right[6]
        # Expand f(y)*g(y) in the repeated-node divided differences.
        return values(
            fc * gc, fma(fp, gc, fc * gp), fy * gy, fma(fq, gy, fy * gq),
            fma(fy, gs, fs * gc), fma(fy, gb, fma(fs, gp, fb * gc)),
            fma(fq, gb, fma(fy, gd, fma(fma(delta, fd, fb), gp, fd * gc))),
        )

    @wp.func(inline=True)
    def factors(c: dtype, delta: dtype, y: dtype) -> values:
        zero, one = dtype(0), dtype(1)
        if wp.static(exponent == 0):
            return values(one, zero, one, zero, zero, zero, zero)
        if wp.static(exponent > 0):
            base = values(c, one, y, one, one, zero, zero)
        else:
            fc, fy = divide(one, c), divide(one, y)
            secant = -fc * fy
            ratio = -secant * fc
            base = values(fc, -fc * fc, fy, -fy * fy, secant, ratio, -ratio * fy)
        result = base
        for i in range(wp.static(len(bits))):
            result = multiply(result, result, delta)
            if wp.static(bits[i]):
                result = multiply(base, result, delta)
        return result

    return factors


@cache
def _fractional_factors(dtype, exponent):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    _, expm1 = transcendentals(dtype)
    radius, coefs, derivative = source.stationary_series(exponent, numpy_dtype(dtype))
    series = horner_function(dtype, coefs)
    series_prime = horner_function(dtype, derivative)
    p = float(exponent)

    @wp.func(inline=True)
    def factors(c: dtype, delta: dtype, y: dtype):
        x = divide(delta, c)
        if wp.abs(x) <= dtype(wp.static(radius)):
            return series(x), series_prime(x)
        log_ratio = wp.log(divide(y, c))
        b = divide(divide(expm1(dtype(wp.static(p)) * log_ratio), x) - dtype(wp.static(p)), x)
        bp = divide(fma(dtype(wp.static(p)), divide(expm1(dtype(wp.static(p - 1)) * log_ratio), x), dtype(-2) * b), x)
        return b, bp

    return factors


@cache
def stationary(dtype, dim, *, exponent, native="ipow"):
    plan = source.plan(exponent, native, 2, numpy_dtype(dtype))
    if plan.exponent == -1:
        return _reciprocal(dtype, dim)
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    preimages = preimages_function(dtype)
    cuts_type = wp.types.vector(length=4, dtype=dtype)
    derivative_type = wp.types.vector(length=3, dtype=dtype)
    sqrt, _, cbrt, power = native_roots(dtype)
    exact = Fraction(1, 3) if plan.kind == "cbrt" else Fraction(plan.exponent)
    p = float(exact)
    integer = exact.denominator == 1
    even = integer and not int(exact) % 2
    closed = plan.kind == "sqrt" or (integer and 0 <= p <= 3)
    powers = tuple(float(prod(exact - j for j in range(k))) for k in (2, 3, 4))
    primitive = INTEGER_POW if native == "ipow" else POW
    params = {"exponent": exponent} if native == "ipow" else {"exponent": exponent, "native": native}
    funcs = primitive.functions(dtype, 2, **params)
    valid = funcs["valid"]

    @wp.func
    def center(c: dtype) -> dtype:
        return c

    if integer:
        n = int(exact)
        slope = _native_integer_power(dtype, n - 1)
        second = _native_integer_power(dtype, n - 2)
        direct = _integer_factors(dtype, n)
        backward = _integer_factors(dtype, n - 1)

        @wp.func
        def linear(c: dtype, a: dtype) -> dtype:
            if wp.static(n == 0):
                return dtype(0)
            return (dtype(wp.static(p)) * slope(c)) * a

        @wp.func(inline=True)
        def factors(c: dtype, delta: dtype, y: dtype):
            terms = direct(c, delta, y)
            return terms[5], terms[6]

        @wp.func(inline=True)
        def prime_terms(c: dtype, delta: dtype, y: dtype):
            return dtype(wp.static(powers[0])) * second(y), dtype(wp.static(p)) * backward(y, -delta, c)[5]

    else:
        root_ratio = funcs["root_quotient"]

        @wp.func
        def value(y: dtype) -> dtype:
            if wp.static(plan.kind == "cbrt"):
                return cbrt(y)
            return power(y, dtype(wp.static(p)))

        @wp.func
        def linear(c: dtype, a: dtype) -> dtype:
            return divide(dtype(wp.static(p)) * value(c), c) * a

        if plan.kind == "sqrt":
            @wp.func(inline=True)
            def factors(c: dtype, delta: dtype, y: dtype):
                return root_ratio(c, y), dtype(0)
        elif plan.kind == "rsqrt":
            @wp.func(inline=True)
            def factors(c: dtype, delta: dtype, y: dtype):
                b = root_ratio(c, y)
                u, v = sqrt(y), sqrt(c)
                bp = -divide(b, u) * (divide(v, u * (u + dtype(2) * v)) + divide(dtype(1), u + v))
                return b, bp
        elif plan.kind == "cbrt":
            @wp.func(inline=True)
            def factors(c: dtype, delta: dtype, y: dtype):
                b = root_ratio(c, y)
                u, v = cbrt(y), cbrt(c)
                s = fma(u, u + v, v * v)
                bp = divide(b, dtype(3) * u * u) * (
                    divide(dtype(1), u + dtype(2) * v) - divide(dtype(2) * (dtype(2) * u + v), s)
                )
                return b, bp
        else:
            direct = _fractional_factors(dtype, exact)

            @wp.func(inline=True)
            def factors(c: dtype, delta: dtype, y: dtype):
                b, bp = direct(c, delta, y)
                scale = divide(divide(value(c), c), c)
                return scale * b, divide(scale, c) * bp

        if not closed:
            backward = _fractional_factors(dtype, exact - 1)

            @wp.func(inline=True)
            def prime_terms(c: dtype, delta: dtype, y: dtype):
                yp = divide(dtype(wp.static(p)) * value(y), y)
                factor, _ = backward(y, -delta, c)
                return divide(dtype(wp.static(p - 1)) * yp, y), divide(divide(factor * yp, y), y)

    @wp.func
    def ratio(c: dtype, delta: dtype, y: dtype) -> dtype:
        b, _ = factors(c, delta, y)
        return b

    sqrt_coefficient = None
    if plan.kind == "sqrt":
        @wp.func(inline=True)
        def sqrt_coefficient(c: dtype, g: dtype, a: dtype, h: dtype, t: dtype, delta: dtype, y: dtype) -> dtype:
            u, v = sqrt(y), sqrt(c)
            left = (dtype(2) * a * v) * u
            right = fma(g, h, -(dtype(2) * a) * c)
            # Rationalize when the numerator terms can cancel. Their
            # squared difference is (4*a*c-g²)*h², including exact squares.
            if (left > dtype(0) and right > dtype(0)) or (left < dtype(0) and right < dtype(0)):
                factor = divide(h, u + v)
                disc = fma(dtype(4) * a, c, -g * g)
                return divide((divide(disc, left + right) * factor) * factor, dtype(2) * v)
            return divide(divide(divide(left - right, u + v), u + v), dtype(2) * v)

    bands = 2 if integer and (p >= 4 or p > 0 and even) else 1

    @wp.func(inline=True)
    def partition(c: dtype, yl: dtype, yu: dtype, band: int):
        if wp.static(bands == 2):
            # Zero is the turning level of positive even powers. For odd
            # powers above degree three it is also a curvature partition.
            if band == 0:
                return yl, wp.min(yu, dtype(0)), wp.static(not even)
            return wp.max(yl, dtype(0)), yu, True
        if wp.static(integer and p < 0 and even):
            return yl, yu, c < dtype(0)
        return yl, yu, wp.static(p >= 0)

    if closed:
        @wp.func(inline=True)
        def branch(c: dtype, g: dtype, a: dtype, lo: dtype, hi: dtype, yl: dtype, yu: dtype, upper: bool):
            bound = wp.where(upper, dtype(-wp.inf), dtype(wp.inf))
            if a != dtype(0):
                tstar = divide(-g, a)
                if tstar != dtype(0) and lo <= tstar and tstar <= hi and yl <= c and c <= yu:
                    bound = linear(c, a)
            if wp.static(plan.kind == "sqrt"):
                # When H vanishes away from the cusp, (s²-4ac)*h²=0.
                # Thus the remaining case is a perfect square, with a
                # constant quotient on the arm containing the center.
                roots = preimages(g, a, -c)
                for i in range(2):
                    t = roots[i]
                    if t != dtype(0) and lo <= t and t <= hi and yl <= dtype(0) and dtype(0) <= yu:
                        h = fma(a, t, g)
                        v = sqrt_coefficient(c, g, a, h, t, -c, dtype(0))
                        bound = wp.where(upper, wp.max(bound, v), wp.min(bound, v))
            elif wp.static(p == 3):
                # R'=h(4a²t²+5ast+s²+6ac).
                if a != dtype(0):
                    roots = preimages(dtype(5) * a * g, dtype(4) * a * a, -fma(dtype(6) * a, c, g * g))
                    for i in range(2):
                        t = roots[i]
                        if t != dtype(0) and lo <= t and t <= hi:
                            h = fma(a, t, g)
                            y = fma(t, h, c)
                            if yl <= y and y <= yu:
                                v = fma(ratio(c, t * h, y) * h, h, linear(c, a))
                                bound = wp.where(upper, wp.max(bound, v), wp.min(bound, v))
            return bound

        @wp.func(inline=True)
        def solve(
            c: dtype, g: dtype, al: dtype, au: dtype, lo: dtype, hi: dtype,
            yl: dtype, yu: dtype, clip: bool, upper_cuts: cuts_type,
        ):
            lower = branch(c, g, al, lo, hi, yl, yu, False)
            upper = branch(c, g, au, lo, hi, yl, yu, True)
            return lower, upper, c
    else:
        @wp.func
        def residual(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            b, bp = factors(c, t * h, fma(t, h, c))
            return h * fma(h * fma(a, t, h), bp, dtype(2) * a * b)

        @wp.func
        def prime(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            ypp, reverse = prime_terms(c, t * h, fma(t, h, c))
            return fma(a * fma(dtype(4) * a, t, dtype(3) * g), ypp, g * h * h * reverse)

        @wp.func
        def curvature(c: dtype, g: dtype, a: dtype, lo: dtype, hi: dtype):
            if a != dtype(0):
                level = divide(
                    -fma(dtype(wp.static(p - 2)) * g, divide(g, a), dtype(6) * c),
                    dtype(wp.static(4 * p - 2)),
                )
                if lo < level and level < hi:
                    return level
            return hi

        @wp.func(inline=True)
        def derivatives(c: dtype, lo: dtype, hi: dtype):
            low = wp.min(wp.abs(c), wp.min(wp.abs(lo), wp.abs(hi)))
            high = wp.max(wp.abs(c), wp.max(wp.abs(lo), wp.abs(hi)))
            result = derivative_type()
            for i in range(wp.static(3)):
                k = wp.static(i + 2)
                x = wp.where(wp.static(p >= k), high, low)
                result[i] = dtype(wp.static(abs(powers[i]))) * power(x, dtype(wp.static(p - k)))
            return result[0], result[1], result[2]

        solve = extrema_function(dtype, dtype, center, linear, ratio, residual, prime, curvature, derivatives)
    return transfer_function(
        dtype, dim, linear, ratio, solve, domain=valid, bands=bands, partition=partition,
        evaluate=sqrt_coefficient,
    )
