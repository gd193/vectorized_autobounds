"""Sharp scalar quadratic compositions of powers."""

from fractions import Fraction
from functools import partial
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds.jax_enclosures.composition.sharp import preimages, transfer
from jnp_bounds.jax_enclosures.composition.sharp_roots import extrema
from jnp_bounds.jax_enclosures.primitives._numerics import _horner
from jnp_bounds.jax_enclosures.primitives.pow.enclosures import _root_ratio, valid_region
from jnp_bounds.primitive_constants import pow as source


def _linear(c, a):
    return (-a / c) / c


def _ratio(c, delta, y):
    return ((1 / c) / c) / y


def _domain(c, yl, yu):
    return (yl > 0) | (yu < 0)


def _branch(c, g, a, lo, hi, yl, yu, upper):
    identity = -jnp.inf if upper else jnp.inf
    first = -g / a
    first_valid = (a != 0) & (first != 0) & (lo <= first) & (first <= hi) & (yl <= c) & (c <= yu)
    bound = jnp.where(first_valid, _linear(c, a), identity)

    # R'(t) has numerator (at+s)(2ca-s²-sat). The first root has y=c.
    # At the second root R(t)=a*s²/(c²*(4ac-s²)).
    ac2 = (2 * a) * c
    s2 = g * g
    second = ((ac2 - s2) / g) / a
    y = c + second * (g + a * second)
    valid = (a != 0) & (g != 0) & (second != 0)
    valid &= (lo <= second) & (second <= hi) & (yl <= y) & (y <= yu)
    value = ((a / c) / c) * (s2 / (2 * ac2 - s2))
    combine = jnp.maximum if upper else jnp.minimum
    return combine(bound, jnp.where(valid, value, identity))


def _extrema(c, g, al, au, lo, hi, yl, yu, clip, upper_cuts):
    return _branch(c, g, al, lo, hi, yl, yu, False), _branch(c, g, au, lo, hi, yl, yu, True), c


def _integer_factors(exponent, c, delta, y):
    """Value, slope, secant, second ratio, and derivative of the ratio."""
    one = jnp.ones_like(c)
    zero = jnp.zeros_like(c)
    if exponent == 0:
        return one, zero, one, zero, zero, zero, zero
    if exponent > 0:
        base = c, one, y, one, one, zero, zero
    else:
        fc, fy = 1 / c, 1 / y
        secant = -fc * fy
        ratio = -secant * fc
        base = fc, -fc * fc, fy, -fy * fy, secant, ratio, -ratio * fy

    def multiply(left, right):
        fc, fp, fy, fq, fs, fb, fd = left
        gc, gp, gy, gq, gs, gb, gd = right
        # Expand f(y)*g(y) in the repeated-node divided differences.
        return (
            fc * gc,
            fp * gc + fc * gp,
            fy * gy,
            fq * gy + fy * gq,
            fy * gs + fs * gc,
            fy * gb + fs * gp + fb * gc,
            fq * gb + fy * gd + (fb + delta * fd) * gp + fd * gc,
        )

    result = base
    for bit in f"{abs(exponent):b}"[1:]:
        result = multiply(result, result)
        if bit == "1":
            result = multiply(base, result)
    return result


def _fractional_factors(exponent, c, delta, y):
    radius, series, derivative = source.stationary_series(exponent, np.dtype(c.dtype))
    exponent = float(exponent)
    x = delta / c
    small = jnp.abs(x) <= radius
    u = jnp.where(small, x, 0)
    b, bp = _horner(series, u), _horner(derivative, u)
    t = jnp.where(small, 1, x)
    log_ratio = jnp.log(y / c)
    far = (jnp.expm1(exponent * log_ratio) / t - exponent) / t
    far_prime = (exponent * jnp.expm1((exponent - 1) * log_ratio) / t - 2 * far) / t
    return jnp.where(small, b, far), jnp.where(small, bp, far_prime)


def _sqrt_coefficient(c, g, a, h, t, delta, y):
    u, v = jnp.sqrt(y), jnp.sqrt(c)
    left = (2 * a * v) * u
    right = g * h - (2 * a) * c
    same_sign = ((left > 0) & (right > 0)) | ((left < 0) & (right < 0))
    # Rationalize 2*a*v*u - (g*h-2*a*c) when its terms can cancel.
    # Their squared difference is (4*a*c-g²)*h², including exact squares.
    factor = h / (u + v)
    conjugate = jnp.where(same_sign, left + right, 1)
    rational = (((4 * a) * c - g * g) / conjugate) * factor * factor
    direct = ((left - right) / (u + v)) / (u + v)
    return jnp.where(same_sign, rational, direct) / (2 * v)


def _closed_branch(c, g, a, lo, hi, yl, yu, upper, plan, linear, ratio):
    combine = jnp.maximum if upper else jnp.minimum
    identity = jnp.full_like(c, -jnp.inf if upper else jnp.inf)

    def include(bound, t, y, delta):
        h = g + a * t
        value = linear(c, a) + ratio(c, delta, y) * h * h
        take = (a != 0) & (t != 0) & (lo <= t) & (t <= hi) & (yl <= y) & (y <= yu)
        return combine(bound, jnp.where(take, value, identity))

    # h=0 at -g/a for every power.
    tstar = -g / a
    keep_star = (a != 0) & (tstar != 0) & (lo <= tstar) & (tstar <= hi) & (yl <= c) & (c <= yu)
    bound = jnp.where(keep_star, linear(c, a), identity)
    if plan.kind == "sqrt":
        # At a nonzero root of H away from q=0, s*h-2ac=2a*sqrt(c*q).
        # Squaring gives (s²-4ac)*h²=0. When q is a perfect square, the
        # arm containing the center has constant quotient and the other
        # still only has tstar. Include the cusp whenever q reaches zero.
        for t in preimages(g, a, -c):
            h = g + a * t
            value = _sqrt_coefficient(c, g, a, h, t, -c, jnp.zeros_like(c))
            keep_cusp = (t != 0) & (lo <= t) & (t <= hi) & (yl <= 0) & (0 <= yu)
            bound = combine(bound, jnp.where(keep_cusp, value, identity))
    elif plan.exponent == 3:
        # R'=h(4a²t²+5ast+s²+6ac).
        for t in preimages(5 * a * g, 4 * a * a, -(g * g + 6 * a * c)):
            delta = t * (g + a * t)
            bound = include(bound, t, c + delta, delta)
    return bound


def stationary(p, *, exponent, native="ipow"):
    plan = source.plan(exponent, native, 2, np.dtype(p.c.dtype))
    exponent = plan.exponent
    if exponent == -1:
        return transfer(p, _linear, _ratio, _extrema, domain=_domain, increasing=False)
    exact = Fraction(1, 3) if plan.kind == "cbrt" else Fraction(exponent)
    integer = exact.denominator == 1
    n = int(exact)
    exponent = float(exact)
    even = integer and not n % 2
    powers = tuple(float(prod(exact - j for j in range(k))) for k in (2, 3, 4))

    def linear(c, a):
        if integer:
            return (exponent * jax.lax.integer_pow(c, n - 1)) * a if n else jnp.zeros_like(c)
        return ((exponent * value(c)) / c) * a

    def value(y):
        return jnp.cbrt(y) if plan.kind == "cbrt" else jnp.power(y, exponent)

    def factors(c, delta, y):
        if integer:
            return _integer_factors(n, c, delta, y)[-2:]
        if plan.kind == "sqrt":
            return _root_ratio(plan, c, y), jnp.zeros_like(c)
        if plan.kind in {"rsqrt", "cbrt"}:
            b = _root_ratio(plan, c, y)
            if plan.kind == "rsqrt":
                u, v = jnp.sqrt(y), jnp.sqrt(c)
                return b, -(b / u) * (v / (u * (u + 2 * v)) + 1 / (u + v))
            u, v = jnp.cbrt(y), jnp.cbrt(c)
            s = u * (u + v) + v * v
            return b, (b / (3 * u * u)) * (1 / (u + 2 * v) - 2 * (2 * u + v) / s)
        b, bp = _fractional_factors(exact, c, delta, y)
        scale = (value(c) / c) / c
        return scale * b, (scale / c) * bp

    def ratio(c, delta, y):
        return factors(c, delta, y)[0]

    def residual(state, c, g, a, t):
        h = g + a * t
        delta = t * h
        b, bp = factors(c, delta, c + delta)
        return h * (2 * a * b + h * (h + a * t) * bp)

    def prime(state, c, g, a, t):
        h = g + a * t
        delta = t * h
        y = c + delta
        if integer:
            ypp = powers[0] * jax.lax.integer_pow(y, n - 2)
            reverse = exponent * _integer_factors(n - 1, y, -delta, c)[-2]
        else:
            yp = (exponent * value(y)) / y
            ypp = ((exponent - 1) * yp) / y
            factor, _ = _fractional_factors(exact - 1, y, -delta, c)
            reverse = ((factor * yp) / y) / y
        return a * (3 * g + 4 * a * t) * ypp + g * h * h * reverse

    def curvature(c, g, a, lo, hi):
        level = -((exponent - 2) * g * g / a + 6 * c) / (4 * exponent - 2)
        return jnp.where((a != 0) & (lo < level) & (level < hi), level, hi)

    def derivatives(c, lo, hi):
        low = jnp.minimum(jnp.abs(c), jnp.minimum(jnp.abs(lo), jnp.abs(hi)))
        high = jnp.maximum(jnp.abs(c), jnp.maximum(jnp.abs(lo), jnp.abs(hi)))
        return tuple(
            abs(coefficient) * jnp.power(high if exponent >= k else low, exponent - k)
            if coefficient else jnp.zeros_like(c)
            for k, coefficient in zip((2, 3, 4), powers, strict=True)
        )

    unit_partition = None
    bands = 1
    if (integer and exponent > 0 and even) or (integer and exponent >= 4):
        bands = 2

        def unit_partition(c, yl, yu, band):
            return (jnp.maximum(yl, 0), yu, True) if band else (yl, jnp.minimum(yu, 0), not even)
    elif integer and exponent < 0 and even:
        def unit_partition(c, yl, yu, band):
            return yl, yu, c < 0

    if plan.kind == "sqrt" or (integer and 0 <= exponent <= 3):
        branch = partial(_closed_branch, plan=plan, linear=linear, ratio=ratio)

        def stationary_extrema(c, g, al, au, lo, hi, yl, yu, clip, upper_cuts):
            return branch(c, g, al, lo, hi, yl, yu, False), branch(c, g, au, lo, hi, yl, yu, True), c
    else:
        stationary_extrema = extrema(lambda c: c, linear, ratio, residual, prime, curvature, derivatives)
    return transfer(
        p, linear, ratio, stationary_extrema, domain=partial(valid_region, plan),
        increasing=exponent >= 0 or even, bands=bands, partition=unit_partition,
        evaluate=_sqrt_coefficient if plan.kind == "sqrt" else None,
    )
