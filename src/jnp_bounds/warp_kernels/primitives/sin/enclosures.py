"""Sin/cos scalar device functions; numerics mirror ``jax_enclosures.primitives.sin.enclosures``.

f = sin^(order) with order 0 (sin) or 1 (cos). Series tables, thresholds,
phase guards and padding come from ``primitive_constants.sincos``. Real
branches replace the JAX selects, so unused arms need no benign arguments.
Fixed coefficients are native sin/cos at the center, as JAX's JVP chain.
"""

import math
from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import sincos as source
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types


def _numpy(dtype: type) -> np.dtype:
    return np.dtype(np.float32 if dtype == wp.float32 else np.float64)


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
    eps = float(np.finfo(_numpy(dtype)).eps)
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
def _ratio_functions(dtype: type, degree: int) -> tuple:
    """(endpoint, offset, padded): ratio and term scale of s*cos(t) + k*sin(t).

    endpoint(s, k, t, fx) uses native fx = f(x0 + t) beyond the series range;
    offset(s, k, t) uses the sinc forms at t itself (the Theorem 2 point).
    """
    np_dtype = _numpy(dtype)
    info = np.finfo(np_dtype)
    eps, tiny = float(info.eps), float(info.tiny)
    c_table, s_table = source._series(np_dtype)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def series(s: dtype, k: dtype, t: dtype):
        u = t * t
        c = dtype(wp.static(c_table[-1]))
        sr = dtype(wp.static(s_table[-1]))
        for i in range(wp.static(len(c_table) - 1)):
            c = c * u + dtype(wp.static(c_table[len(c_table) - 2 - i]))
            sr = sr * u + dtype(wp.static(s_table[len(s_table) - 2 - i]))
        sr = t * sr
        if wp.static(degree == 1):
            g = dtype(1) + t * sr
            return s * (t * c) + k * g, wp.abs(s * t * c) + wp.abs(k * g)
        return s * c + k * sr, wp.abs(s * c) + wp.abs(k * sr)

    @wp.func
    def endpoint(s: dtype, k: dtype, t: dtype, fx: dtype):
        if wp.abs(t) <= dtype(source._SINCOS_T_SERIES):
            return series(s, k, t)
        value = (fx - s) / t
        scale = (wp.abs(fx) + wp.abs(s)) / wp.abs(t)
        if wp.static(degree == 2):
            value = (value - k) / t
            scale = (scale + wp.abs(k)) / wp.abs(t)
        return value, scale

    @wp.func
    def offset(s: dtype, k: dtype, t: dtype):
        if wp.abs(t) <= dtype(source._SINCOS_T_SERIES):
            return series(s, k, t)
        half = wp.sin(t / dtype(2)) / t
        sinc = wp.sin(t) / t
        c = dtype(-2) * half * half
        if wp.static(degree == 1):
            return s * (t * c) + k * sinc, wp.abs(s * t * c) + wp.abs(k * sinc)
        sr = (sinc - dtype(1)) / t
        return s * c + k * sr, wp.abs(s * c) + wp.abs(k * sr)

    @wp.func
    def padded(value: dtype, scale: dtype) -> interval:
        # The absolute guard is the smallest NORMAL value: arithmetic may flush.
        pad = dtype(wp.static(source._K_SINCOS * eps)) * scale + dtype(wp.static(8 * tiny))
        return interval(value - pad, value + pad)

    return endpoint, offset, padded


@cache
def sincos_ratio_function(dtype: type, order: int, degree: int) -> wp.Function:
    """ratio(c, x) -> vec2: outward bound for the remainder ratio of sin^(order)."""
    if degree not in (1, 2):
        raise ValueError("Warp sin/cos ratios support degrees 1, 2")
    endpoint, _, padded = _ratio_functions(dtype, degree)
    f, df = derivative_function(dtype, order), derivative_function(dtype, order + 1)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def ratio(c: dtype, x: dtype) -> interval:
        s0, c0 = wp.sin(c), wp.cos(c)
        value, scale = endpoint(f(s0, c0), df(s0, c0), x - c, f(wp.sin(x), wp.cos(x)))
        return padded(value, scale)

    return ratio


@cache
def derivative_range_function(dtype: type, order: int, degree: int) -> wp.Function:
    """range(lo, hi, sa, ca, sb, cb) -> vec2: outward sin^(order+degree)/degree! on [lo, hi].

    Same angle test and endpoint padding as the JAX ``_derivative_range``.
    """
    n = order + degree
    eps = float(np.finfo(_numpy(dtype)).eps)
    f = derivative_function(dtype, n)
    ulp = ulp_function(dtype)
    peak = math.remainder(math.pi / 2 - (n % 4) * math.pi / 2, 2 * math.pi)
    trough = math.remainder(peak + math.pi, 2 * math.pi)
    scale = 1 / math.factorial(degree)
    interval = dtype_to_vec2_map[dtype]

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
        return interval(lower * dtype(wp.static(scale)), upper * dtype(wp.static(scale)))

    return derivative_range


@cache
def sincos_enclosure_function(dtype: type, order: int, degree: int) -> wp.Function:
    """enclose(c, lo, hi) -> degree struct; the JAX ``_coefficient_bounds`` rule."""
    if degree not in (1, 2):
        raise ValueError("Warp sin/cos enclosures support degrees 1, 2")
    endpoint, offset, padded = _ratio_functions(dtype, degree)
    f, df = derivative_function(dtype, order), derivative_function(dtype, order + 1)
    g = derivative_function(dtype, order + 2)
    fallback = derivative_range_function(dtype, order, degree)
    enclosure = get_enclosure_types(dtype)[degree - 1]
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def top(c: dtype, lo: dtype, hi: dtype, s: dtype, k: dtype) -> interval:
        sa, ca, sb, cb = wp.sin(lo), wp.cos(lo), wp.sin(hi), wp.cos(hi)
        ta, tb = lo - c, hi - c
        va, ka = endpoint(s, k, ta, f(sa, ca))
        vb, kb = endpoint(s, k, tb, f(sb, cb))
        a, b = padded(va, ka), padded(vb, kb)
        bounds = interval(wp.min(a[0], b[0]), wp.max(a[1], b[1]))
        sharp = False
        if wp.static(degree == 1):
            # Signs of f'' = -f at stored endpoints are exact; with b - a < pi
            # equal signs exclude a zero inside.
            ga, gb = g(sa, ca), g(sb, cb)
            same = (ga >= dtype(0) and gb >= dtype(0)) or (ga <= dtype(0) and gb <= dtype(0))
            sharp = hi - lo < dtype(wp.static(source._PI_LOWER)) and same
        else:
            # Zero of f' nearest the midpoint, then Theorem 2 by translation.
            delta = wp.atan(k / s)
            j = wp.round(((ta + tb) / dtype(2) - delta) / dtype(wp.static(math.pi)))
            tp = delta + j * dtype(wp.static(math.pi))
            window = dtype(wp.static(source._PI_LOWER))
            sharp = ta >= tp - window and tb <= tp + window
            if sharp:
                vr, kr = offset(s, k, wp.clamp(dtype(2) * tp, ta, tb))
                r = padded(vr, kr)
                bounds = interval(wp.min(bounds[0], r[0]), wp.max(bounds[1], r[1]))
        if sharp:
            return bounds
        return fallback(lo, hi, sa, ca, sb, cb)

    if degree == 1:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            s0, c0 = wp.sin(c), wp.cos(c)
            s = f(s0, c0)
            bounds = top(c, lo, hi, s, df(s0, c0))
            return enclosure(s, bounds[0], bounds[1])

    else:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            s0, c0 = wp.sin(c), wp.cos(c)
            s, k = f(s0, c0), df(s0, c0)
            bounds = top(c, lo, hi, s, k)
            return enclosure(s, k, bounds[0], bounds[1])

    return enclose


def sin_linear_ratio_function(dtype: type) -> wp.Function:
    return sincos_ratio_function(dtype, 0, 1)


def sin_quadratic_ratio_function(dtype: type) -> wp.Function:
    return sincos_ratio_function(dtype, 0, 2)


def cos_linear_ratio_function(dtype: type) -> wp.Function:
    return sincos_ratio_function(dtype, 1, 1)


def cos_quadratic_ratio_function(dtype: type) -> wp.Function:
    return sincos_ratio_function(dtype, 1, 2)
