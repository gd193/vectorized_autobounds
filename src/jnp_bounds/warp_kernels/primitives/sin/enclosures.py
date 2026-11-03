"""Sin/cos scalar device functions; numerics mirror ``jax_enclosures.primitives.sin.enclosures``.

f = sin^(ORDER) with ORDER 0 (sin) or 1 (cos). Series tables, thresholds,
phase guards and padding come from ``primitive_constants.sincos``. Real
branches replace the JAX selects, so unused arms need no benign arguments.
Fixed coefficients are native sin/cos at the center, as JAX's JVP chain.
See ``common.primitive`` for ``Real``, ``Interval`` and the bound names.
"""

import math
from functools import cache, partial

import numpy as np
import warp as wp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.primitive_constants import sincos as source
from jnp_bounds.warp_kernels.common.interval_arithmetic import corrected_interval_arithmetic
from jnp_bounds.warp_kernels.common.primitive import (
    EPS,
    GUARD,
    D,
    Interval,
    Real,
    WarpPrimitive,
    bound_in_setup,
    lower,
    upper,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.common.scalar_math import horner_function
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map

cos_series = bound_in_setup("cos_series")  # (cos(t) - 1)/t**2 in u = t**2
sin_series = bound_in_setup("sin_series")  # (sin(t) - t)/t**3 in u = t**2
quartic_series = bound_in_setup("quartic_series")  # (cos(t) - 1 + t**2/2)/t**4
f = bound_in_setup("f")  # sin^(ORDER)(x) from native sin(x), cos(x)
df = bound_in_setup("df")  # sin^(ORDER+1)
g = bound_in_setup("g")  # sin^(ORDER+2)
fallback = bound_in_setup("fallback")  # derivative range of f^(D)/D!


@cache
def derivative_function(dtype: type, order: int) -> wp.Function:
    """sin^(order)(x) from native sin(x), cos(x); order is static."""
    n = order % 4

    @wp.func
    def derivative(sine: dtype, cosine: dtype) -> dtype:
        if wp.static(n == 0):
            return sine
        elif wp.static(n == 1):
            return cosine
        elif wp.static(n == 2):
            return -sine
        return -cosine

    return derivative


@cache
def ulp_function(dtype: type) -> wp.Function:
    """eps * 2**(e-1) for x = m * 2**e, m in [1/2, 1): one ulp of |x| (eps/2 at 0)."""
    eps = float(np.finfo(numpy_dtype(dtype)).eps)
    suffix = "f" if dtype == wp.float32 else ""

    @wp.func_native(f"""
        int e;
        #ifdef __CUDA_ARCH__
        frexp{suffix}(x, &e);
        return ldexp{suffix}({eps!r}, e - 1);
        #else
        __builtin_frexp{suffix}(x, &e);
        return __builtin_ldexp{suffix}({eps!r}, e - 1);
        #endif
        """)
    def ulp(x: dtype) -> dtype: ...

    return ulp


@cache
def derivative_range_function(dtype: type, order: int, degree: int) -> wp.Function:
    """range(lo, hi, sa, ca, sb, cb) -> vec2: outward sin^(order+degree)/degree! on [lo, hi].

    Same angle test and endpoint padding as the JAX ``_derivative_range``.
    """
    n = order + degree
    eps = float(np.finfo(numpy_dtype(dtype)).eps)
    f = derivative_function(dtype, n)
    ulp = ulp_function(dtype)
    peak = math.remainder(math.pi / 2 - (n % 4) * math.pi / 2, 2 * math.pi)
    trough = math.remainder(peak + math.pi, 2 * math.pi)
    scale = 1 / math.factorial(degree)
    interval = dtype_to_vec2_map[dtype]
    scale_lo, scale_hi = ia.rational_constant_bounds(1, math.factorial(degree), numpy_dtype(dtype))
    interval_mul = corrected_interval_arithmetic(dtype)[3]

    @wp.func
    def attained(angle: dtype, start: dtype, reach: dtype) -> bool:
        ahead = angle - start
        if ahead < dtype(0):
            ahead = ahead + dtype(wp.static(2 * math.pi))
        return ahead <= reach

    @wp.func
    def derivative_range(
        lo: dtype, hi: dtype, sa: dtype, ca: dtype, sb: dtype, cb: dtype
    ) -> interval:
        fa, fb = f(sa, ca), f(sb, cb)
        # Native endpoint values lie within 1.4 ulp of exact; +/-1 are exact.
        pa = dtype(wp.static(source._K_RANGE)) * ulp(fa)
        pb = dtype(wp.static(source._K_RANGE)) * ulp(fb)
        width = hi - lo
        reach = width + dtype(wp.static(source._K_ANGLE * eps)) * (dtype(1) + width)
        start = wp.atan2(sa, ca)
        upper = wp.max(fa + pa, fb + pb)
        lower = wp.min(fa - pa, fb - pb)
        if attained(dtype(wp.static(peak)), start, reach):
            upper = dtype(1)
        if attained(dtype(wp.static(trough)), start, reach):
            lower = dtype(-1)
        if wp.static(degree == 3):
            factor = interval(dtype(wp.static(scale_lo)), dtype(wp.static(scale_hi)))
            return interval_mul(interval(lower, upper), factor)
        return interval(lower * dtype(wp.static(scale)), upper * dtype(wp.static(scale)))

    return derivative_range


def series(s: Real, k: Real, t: Real):
    """Ratio and term scale of s*cos(t) + k*sin(t) from the series near t = 0."""
    u = t * t
    if wp.static(D == 3):
        a = s * t * quartic_series(u)
        b = k * sin_series(u)
        return a + b, wp.abs(a) + wp.abs(b)
    else:
        c = cos_series(u)
        sr = t * sin_series(u)
        if wp.static(D == 1):
            h = Real(1) + t * sr
            return s * (t * c) + k * h, wp.abs(s * t * c) + wp.abs(k * h)
        return s * c + k * sr, wp.abs(s * c) + wp.abs(k * sr)


def endpoint(s: Real, k: Real, t: Real, fx: Real):
    """Ratio and term scale at offset t; native fx = f(x0 + t) beyond the series range."""
    if wp.abs(t) <= Real(source._SINCOS_T_SERIES):
        return series(s, k, t)
    value = (fx - s) / t
    scale = (wp.abs(fx) + wp.abs(s)) / wp.abs(t)
    if wp.static(D >= 2):
        value = (value - k) / t
        scale = (scale + wp.abs(k)) / wp.abs(t)
    if wp.static(D == 3):
        value = (value + s / Real(2)) / t
        scale = (scale + wp.abs(s) / Real(2)) / wp.abs(t)
    return value, scale


def offset(s: Real, k: Real, t: Real):
    """Ratio and term scale at t from the sinc forms at t itself (the Theorem 2 point)."""
    if wp.abs(t) <= Real(source._SINCOS_T_SERIES):
        return series(s, k, t)
    half = wp.sin(t / Real(2)) / t
    sinc = wp.sin(t) / t
    c = Real(-2) * half * half
    if wp.static(D == 1):
        return s * (t * c) + k * sinc, wp.abs(s * t * c) + wp.abs(k * sinc)
    sr = (sinc - Real(1)) / t
    if wp.static(D == 3):
        value = (s * c + k * sr + s / Real(2)) / t
        scale = (wp.abs(s * c) + wp.abs(k * sr) + wp.abs(s) / Real(2)) / wp.abs(t)
        return value, scale
    return s * c + k * sr, wp.abs(s * c) + wp.abs(k * sr)


def padded(value: Real, scale: Real) -> Interval:
    # The absolute guard is the smallest NORMAL value: arithmetic may flush.
    if wp.static(D == 3):
        pad = Real(wp.static(source._K_CUBIC * EPS)) * scale + Real(wp.static(GUARD))
    else:
        pad = Real(wp.static(source._K_SINCOS * EPS)) * scale + Real(wp.static(GUARD))
    return Interval(value - pad, value + pad)


def ratio(c: Real, x: Real) -> Interval:
    """Outward bound for the remainder ratio of sin^(ORDER)."""
    s0, c0 = wp.sin(c), wp.cos(c)
    value, scale = endpoint(f(s0, c0), df(s0, c0), x - c, f(wp.sin(x), wp.cos(x)))
    return padded(value, scale)


def top(c: Real, lo: Real, hi: Real, s: Real, k: Real, unused: Real) -> Interval:
    """The JAX ``_coefficient_bounds`` rule: sharp endpoint/Theorem 2 hull, else the range.

    s = f(c) and k = f'(c) come from ``native`` (top_takes_native).
    """
    sa, ca, sb, cb = wp.sin(lo), wp.cos(lo), wp.sin(hi), wp.cos(hi)
    ta, tb = lo - c, hi - c
    va, ka = endpoint(s, k, ta, f(sa, ca))
    vb, kb = endpoint(s, k, tb, f(sb, cb))
    a, b = padded(va, ka), padded(vb, kb)
    bounds = Interval(wp.min(lower(a), lower(b)), wp.max(upper(a), upper(b)))
    sharp = False
    if wp.static(D == 1 or D == 3):
        # f'' = -f and f'''' = f: equal signs over width < pi exclude a zero.
        ga, gb = g(sa, ca), g(sb, cb)
        same = (ga >= Real(0) and gb >= Real(0)) or (ga <= Real(0) and gb <= Real(0))
        sharp = hi - lo < Real(wp.static(source._PI_LOWER)) and same
    else:
        # Zero of f' nearest the midpoint, then Theorem 2 by translation.
        delta = wp.atan(k / s)
        j = wp.round(((ta + tb) / Real(2) - delta) / Real(wp.static(math.pi)))
        tp = delta + j * Real(wp.static(math.pi))
        window = Real(wp.static(source._PI_LOWER))
        sharp = ta >= tp - window and tb <= tp + window
        if sharp:
            vr, kr = offset(s, k, wp.clamp(Real(2) * tp, ta, tb))
            r = padded(vr, kr)
            bounds = Interval(wp.min(lower(bounds), lower(r)), wp.max(upper(bounds), upper(r)))
    if sharp:
        return bounds
    return fallback(lo, hi, sa, ca, sb, cb)


def native(c: Real):
    """Native f(c), f'(c), and (for cubic enclosures) f''(c)/2."""
    s0, c0 = wp.sin(c), wp.cos(c)
    s = f(s0, c0)
    if wp.static(D == 3):
        return s, df(s0, c0), -s / Real(2)
    else:
        return s, df(s0, c0), Real(0)


def setup(dtype, degree, *, order):
    c_table, s_table, u_table = source._series(numpy_dtype(dtype))
    return {
        "cos_series": horner_function(dtype, c_table),
        "sin_series": horner_function(dtype, s_table),
        "quartic_series": horner_function(dtype, u_table),
        "f": derivative_function(dtype, order),
        "df": derivative_function(dtype, order + 1),
        "g": derivative_function(dtype, order + degree + 1),
        "fallback": derivative_range_function(dtype, order, degree),
    }


def _sincos(name: str, order: int) -> WarpPrimitive:
    return WarpPrimitive(
        name,
        (1, 2, 3),
        ratio=ratio,
        native=native,
        top=top,
        top_takes_native=True,
        helpers=(series, endpoint, offset, padded),
        setup=partial(setup, order=order),
    )


SIN = _sincos("sin", 0)
COS = _sincos("cos", 1)


@cache
def slope_range_function(dtype: type, order: int) -> wp.Function:
    derivative_range = derivative_range_function(dtype, order, 1)
    interval = dtype_to_vec2_map[dtype]

    @wp.func(module="unique")
    def slope_range(lo: dtype, hi: dtype) -> interval:
        return derivative_range(lo, hi, wp.sin(lo), wp.cos(lo), wp.sin(hi), wp.cos(hi))

    return slope_range
