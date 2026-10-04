"""Shared Softplus scalar numerical functions; no array or kernel operations."""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds import _softplus_coefficients as source


@cache
def _softplus_transcendentals(dtype: type) -> tuple:
    if dtype not in (wp.float32, wp.float64):
        raise ValueError("Softplus requires float32/float64")
    suffix = "f" if dtype == wp.float32 else ""

    @wp.func_native(f"""
        #ifdef __CUDA_ARCH__
        return log1p{suffix}(x);
        #else
        return __builtin_log1p{suffix}(x);
        #endif
        """)
    def log1p(x: dtype) -> dtype: ...

    @wp.func_native(f"""
        #ifdef __CUDA_ARCH__
        return expm1{suffix}(x);
        #else
        return __builtin_expm1{suffix}(x);
        #endif
        """)
    def expm1(x: dtype) -> dtype: ...

    return log1p, expm1


@cache
def _softplus_quadratic_core(dtype: type) -> wp.Function:
    log1p, _ = _softplus_transcendentals(dtype)
    info = np.finfo(np.float32 if dtype == wp.float32 else np.float64)
    ac, bc = source._coeffs(np.dtype(info.dtype))

    @wp.func
    def q_on_form(s: dtype, normalizer: dtype, t: dtype, endpoint: dtype):
        big = wp.abs(t) > dtype(source._T_SERIES)
        value = dtype(0)
        k = dtype(source._K_SERIES)
        if big:
            z = endpoint - normalizer
            ez = wp.exp(-wp.abs(z))
            v = ez - s
            if z >= dtype(0):
                v = (dtype(1) - s) * ez
            delta = wp.max(z, dtype(0)) + log1p(v)
            value = (delta / t - s) / t
            k = dtype(source._K_DIRECT)
        else:
            a = dtype(wp.static(ac[-1]))
            for i in range(wp.static(len(ac) - 1)):
                a = a * t + dtype(wp.static(ac[len(ac) - 2 - i]))
            u = dtype(1) + t * (dtype(0.5) + t * a)
            atail = t * a
            g = s * u
            v = g * t
            b = dtype(wp.static(bc[-1]))
            for i in range(wp.static(len(bc) - 1)):
                b = b * v + dtype(wp.static(bc[len(bc) - 2 - i]))
            ltail = v * b
            w = (dtype(1) - s) - s * t * (dtype(0.5) + atail) * (dtype(1) + u)
            value = s * w / dtype(2) + s * atail + g * g * ltail
        return value, k

    return q_on_form


@cache
def softplus_secant_function(dtype: type) -> wp.Function:
    log1p, expm1 = _softplus_transcendentals(dtype)

    @wp.func
    def secant(x: dtype, y: dtype) -> dtype:
        lo, hi = wp.min(x, y), wp.max(x, y)
        al, ah = wp.abs(lo), wp.abs(hi)
        gap = wp.abs(ah - al)
        e = wp.exp(-wp.min(al, ah))
        m = -expm1(-gap)
        a = e / (dtype(1) + e * (dtype(1) - m))
        v = a * m
        log_ratio = dtype(1)
        if v != dtype(0):
            log_ratio = log1p(v) / v
        h = hi - lo
        scale = dtype(1)
        if wp.isinf(h):
            scale = dtype(0.5)
            h = hi * scale - lo * scale
        if h == dtype(0):
            if lo >= dtype(0):
                return dtype(1) / (dtype(1) + e)
            return e / (dtype(1) + e)
        relu = hi * scale / h
        if lo >= dtype(0):
            relu = dtype(1)
        elif hi <= dtype(0):
            relu = dtype(0)
        correction = a * (m * scale / h) * log_ratio
        if al >= ah:
            return relu + correction
        return relu - correction

    return secant
