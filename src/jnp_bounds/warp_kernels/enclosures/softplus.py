"""Stable quadratic Softplus functions shared by standalone and fused kernels.

Port of _softplus_enclosures: the same fitted tables and empirical error
budgets, not a new floating-point certification. Fixed coefficients use native
Warp evaluation; bitwise agreement with JAX transcendental implementations is
not promised.
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds import _softplus_enclosures as source
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map, get_enclosure_types


@cache
def softplus_functions(dtype):
    """Return (enclose, secant), callable within a single device thread."""
    if dtype not in (wp.float32, wp.float64):
        raise ValueError("Softplus requires float32/float64")
    suffix = "f" if dtype == wp.float32 else ""
    info = np.finfo(np.float32 if dtype == wp.float32 else np.float64)
    eps, tiny = float(info.eps), float(info.tiny)
    ac, bc = source._coeffs(np.dtype(info.dtype))
    interval = dtype_to_vec2_map[dtype]
    _, enclosure, _ = get_enclosure_types(dtype)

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

    @wp.func
    def ratio(c: dtype, x: dtype, s: dtype, normalizer: dtype) -> interval:
        t = x - c
        endpoint = x
        if c > dtype(0):
            t = -t
            endpoint = -x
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
        pad = k * dtype(eps) * wp.abs(value) + dtype(wp.static(8 * tiny))
        return interval(wp.max(value - pad, dtype(0)), value + pad)

    @wp.func
    def peak_upper(c: dtype) -> dtype:
        # q_c(-c) = tanh(c/2)/(4*c). The constant branch is an upper
        # bound with excess <= c*c/96 (<= 1/6 ULP at either threshold).
        a = wp.abs(c)
        if a <= dtype(wp.static(2.0 ** (-12 if dtype == wp.float32 else -26))):
            return dtype(0.125)
        # Standard CUDA tanhf/tanh, NOT __tanhf; requires fast_math=False.
        # Published errors vs RN are 2/1 ULP. Including reference rounding,
        # division and final addition gives conservative 4/3 eps budgets.
        # Divide before scaling to avoid overflow in 4*a.
        value = (wp.tanh(a * dtype(0.5)) / a) * dtype(0.25)
        k = dtype(wp.static(4 if dtype == wp.float32 else 3))
        upper = value + (k * dtype(eps)) * value
        # A normal floor covers underflow/FTZ at extreme finite centers.
        return wp.min(dtype(0.125), wp.max(dtype(tiny), upper))

    @wp.func
    def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
        e = wp.exp(-wp.abs(c))
        s = e / (dtype(1) + e)
        normalizer = log1p(e)
        left, right = ratio(c, lo, s, normalizer), ratio(c, hi, s, normalizer)
        upper = left[1]
        if -c >= hi:
            upper = right[1]
        elif -c > lo:
            upper = peak_upper(c)
        p0 = wp.max(c, dtype(0)) + normalizer
        # JAX softplus AD uses exp(c - softplus(c)), not a separate sigmoid.
        p1 = wp.exp(c - p0)
        return enclosure(p0, p1, wp.min(left[0], right[0]), upper)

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

    return enclose, secant
