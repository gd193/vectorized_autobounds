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
from jnp_bounds.warp_kernels.composition.sharp_roots import curvature_search, extrema_function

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
        yl: dtype, yu: dtype, clip: bool, lower_cuts: cuts_type, upper_cuts: cuts_type,
    ):
        lower = branch(c, g, al, lo, hi, yl, yu, False)
        upper = branch(c, g, au, lo, hi, yl, yu, True)
        return lower, upper, c

    return transfer_function(dtype, dim, linear, ratio, extrema, domain=domain, increasing=False)


@cache
def _integer_stationary_signs(dtype, exponent):
    fma = fused_multiply_add(dtype)
    if exponent == -2:
        divide = fast_divide_f32 if dtype == wp.float32 else wp.div

        @wp.func
        def residual(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            q = divide(fma(t, h, c), c)
            # q=y/c>0. Clearing the positive denominator of R' leaves
            # the linear factor h times a cubic in t.
            return h * fma(divide(h, c), fma(-g, q + dtype(2), h), dtype(3) * a)

        @wp.func
        def prime(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            q = divide(fma(t, h, c), c)
            # Scale by y**4/2. The reverse second difference of -2/y**3
            # contributes -(3+2q+q²)/c after scaling.
            reverse = fma(q, q + dtype(2), dtype(3))
            return fma(-g * h, divide(h, c) * reverse, dtype(3) * a * fma(dtype(4) * a, t, dtype(3) * g))

    else:
        factors = _integer_factors(dtype, exponent)
        backward = _integer_factors(dtype, exponent - 1)
        second = _native_integer_power(dtype, exponent - 2)

        @wp.func
        def residual(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            b, bp = factors(c, t * h, fma(t, h, c))
            return h * fma(h * fma(a, t, h), bp, dtype(2) * a * b)

        @wp.func
        def prime(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            y = fma(t, h, c)
            b, _ = backward(y, -t * h, c)
            ypp = dtype(wp.static(float(exponent * (exponent - 1)))) * second(y)
            reverse = dtype(wp.static(float(exponent))) * b
            return fma(a * fma(dtype(4) * a, t, dtype(3) * g), ypp, g * h * h * reverse)

    return residual, prime


@cache
def _integer_factors(dtype, exponent):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    if 4 <= exponent <= 7:
        # B_n(c,y) = sum_{j=0}^{n-2}(j+1)c^j y^(n-2-j).
        # Differentiate the same Horner recurrence with respect to y.
        @wp.func(inline=True)
        def polynomial(c: dtype, delta: dtype, y: dtype):
            b, bp, cp = dtype(1), dtype(0), dtype(1)
            for j in range(wp.static(exponent - 2)):
                cp = cp * c
                bp = fma(bp, y, b)
                b = fma(b, y, dtype(j + 2) * cp)
            return b, bp

        return polynomial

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
    def factors(c: dtype, delta: dtype, y: dtype):
        zero, one = dtype(0), dtype(1)
        if wp.static(exponent == 0):
            return zero, zero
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
        return result[5], result[6]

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
        r = divide(y, c)
        log_ratio = wp.log(r)
        diff = expm1(dtype(wp.static(p)) * log_ratio)
        # r^(p-1)-1 = (r^p-1-x)/r. Near p=1 the subtraction can
        # cancel; for r close to zero it can lose the entire numerator.
        if wp.static(abs(p - 1) >= 0.25) and r >= dtype(0.5):
            slope_diff = divide(diff - x, r)
        else:
            slope_diff = expm1(dtype(wp.static(p - 1)) * log_ratio)
        b = divide(divide(diff, x) - dtype(wp.static(p)), x)
        bp = divide(fma(dtype(wp.static(p)), divide(slope_diff, x), dtype(-2) * b), x)
        return b, bp

    return factors


@cache
def _fractional_stationary(dtype, exponent, kind, root_ratio):
    """Use a fixed center scale and dimensionless divided differences on one sign arm."""
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    sqrt, _, cbrt, power = native_roots(dtype)
    p = float(exponent)
    half_integer = abs(p) == 2.5
    radical = kind in ("cbrt", "rsqrt") or half_integer
    root = cbrt if kind == "cbrt" else sqrt
    state_len = 3 if half_integer or kind == "rsqrt" else 2
    state_type = wp.types.vector(length=state_len, dtype=dtype)

    @wp.func
    def center(c: dtype) -> state_type:
        if wp.static(state_len == 3):
            return state_type(c, root(c), power(c, dtype(wp.static(p))))
        elif wp.static(kind == "cbrt"):
            return state_type(c, root(c))
        else:
            return state_type(c, power(c, dtype(wp.static(p))))

    @wp.func
    def linear(state: state_type, a: dtype) -> dtype:
        value = state[wp.static(state_len - 1)]
        return divide(dtype(wp.static(p)) * value, state[0]) * a

    if kind in ("rsqrt", "cbrt"):
        @wp.func
        def ratio(state: state_type, delta: dtype, y: dtype) -> dtype:
            return root_ratio(state[0], y)
    else:
        direct = _fractional_factors(dtype, exponent)

        @wp.func
        def ratio(state: state_type, delta: dtype, y: dtype) -> dtype:
            # The series retains the displacement even if y rounds to c.
            b, _ = direct(state[0], delta, y)
            value = state[wp.static(state_len - 1)]
            return divide(divide(value, state[0]), state[0]) * b

    if radical:
        @wp.func(inline=True)
        def weights(state: state_type, y: dtype):
            # q and s are nonnegative on either admissible cbrt arm.
            u, v = root(y), state[1]
            inv = divide(dtype(1), u + v)
            return u * inv, v * inv

        # With r = root(y)/root(c), q=r/(1+r), s=1/(1+r), B is
        # ((y/c)^p - 1 - p*(y/c-1))/(y/c-1)^2. Cancel (r-1)^2
        # before evaluation. The following polynomials have bounded inputs.
        if p == -2.5:
            # Write the polynomials in w=s-q so Horner evaluation is
            # well conditioned near q=s. The log derivative is even in w.
            neg5_b = horner_function(dtype, tuple(v / 32 for v in (35, -35, 70, -14, 7, 1)))
            neg5_d = horner_function(dtype, tuple(v / 64 for v in (105, 189, 27, -1)))
            neg5_e = horner_function(dtype, tuple(v / 128 for v in (63, 105, 315, 189, 189, 27, 9, -1)))

        @wp.func(inline=True)
        def log_derivative(q: dtype, s: dtype):
            k = q * s
            if wp.static(kind == "rsqrt"):
                return -(dtype(1) + k), dtype(1) + s
            if wp.static(kind == "cbrt"):
                return -q * (dtype(1) + k), (dtype(1) + s) * (dtype(1) - k)
            if wp.static(p == 2.5):
                num = fma(s, dtype(1) + k, fma(dtype(-3), k, dtype(2)))
                return q * q * (dtype(1) + k), num
            if wp.static(p == -2.5):
                w = s - q
                return -neg5_d(w * w), neg5_b(w)

        @wp.func(inline=True)
        def reverse(q: dtype, s: dtype):
            # Numerator/denominator of c * f'[y,y,c] / f''(y).
            k = q * s
            if wp.static(kind == "rsqrt"):
                num = fma(s, dtype(1) + k, fma(dtype(-3), k, dtype(2)))
                return -num, dtype(3) * s
            if wp.static(kind == "cbrt"):
                z = dtype(1) - k
                num = fma(-s, dtype(1) + k, fma(dtype(-2), k, dtype(3)))
                return -s * num, dtype(2) * z * z
            if wp.static(p == 2.5):
                return s * s * (dtype(1) + s), dtype(3) * q
            if wp.static(p == -2.5):
                s2 = s * s
                return -neg5_e(s - q), dtype(7) * s * s2 * s2

        @wp.func
        def residual(state: state_type, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            y = fma(t, h, c)
            q, s = weights(state, y)
            num, den = log_derivative(q, s)
            # num/den = y * B'(y)/B(y). B/y has constant sign on this arm.
            return h * fma(h * fma(a, t, h), num, dtype(2) * a * (y * den))

        @wp.func
        def prime(state: state_type, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            q, s = weights(state, fma(t, h, c))
            num, den = reverse(q, s)
            return fma(a * fma(dtype(4) * a, t, dtype(3) * g), c * den, (g * h) * h * num)
    else:
        backward = _fractional_factors(dtype, exponent - 1)

        @wp.func
        def residual(state: state_type, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            b, bp = direct(c, t * h, fma(t, h, c))
            # Divide out c^(p-3), positive throughout the admitted range.
            return h * fma(h * fma(a, t, h), bp, dtype(2) * a * c * b)

        @wp.func
        def prime(state: state_type, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
            h = fma(a, t, g)
            y = fma(t, h, c)
            b, _ = backward(y, -t * h, c)
            # The common p*y^(p-3) has fixed sign.
            return fma(a * fma(dtype(4) * a, t, dtype(3) * g), dtype(wp.static(p - 1)) * y, g * h * h * b)

    return state_type, center, linear, ratio, residual, prime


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
    sqrt, _, _, power = native_roots(dtype)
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

    state_type = dtype

    @wp.func
    def center(c: dtype) -> dtype:
        return c

    if integer:
        n = int(exact)
        slope = _native_integer_power(dtype, n - 1)
        @wp.func
        def linear(c: dtype, a: dtype) -> dtype:
            if wp.static(n == 0):
                return dtype(0)
            return (dtype(wp.static(p)) * slope(c)) * a

        if n == -2:
            @wp.func
            def ratio(c: dtype, delta: dtype, y: dtype) -> dtype:
                ic, iy = divide(dtype(1), c), divide(dtype(1), y)
                return ((ic * iy) * ic) * fma(dtype(2), ic, iy)
        else:
            factors = _integer_factors(dtype, n)

            @wp.func
            def ratio(c: dtype, delta: dtype, y: dtype) -> dtype:
                b, _ = factors(c, delta, y)
                return b

        if not closed:
            residual, prime = _integer_stationary_signs(dtype, n)
    elif plan.kind == "sqrt":
        root_ratio = funcs["root_quotient"]

        @wp.func
        def linear(c: dtype, a: dtype) -> dtype:
            return divide(dtype(0.5) * power(c, dtype(0.5)), c) * a

        @wp.func
        def ratio(c: dtype, delta: dtype, y: dtype) -> dtype:
            return root_ratio(c, y)
    else:
        state_type, center, linear, ratio, residual, prime = _fractional_stationary(
            dtype, exact, plan.kind, funcs["root_quotient"]
        )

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
            yl: dtype, yu: dtype, clip: bool, lower_cuts: cuts_type, upper_cuts: cuts_type,
        ):
            lower = branch(c, g, al, lo, hi, yl, yu, False)
            upper = branch(c, g, au, lo, hi, yl, yu, True)
            return lower, upper, c
    else:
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

        solve = extrema_function(
            dtype, state_type, center, linear, ratio, residual, derivatives, curvature_search(prime, curvature)
        )
    return transfer_function(
        dtype, dim, linear, ratio, solve, domain=valid, bands=bands, partition=partition,
        evaluate=sqrt_coefficient,
    )
