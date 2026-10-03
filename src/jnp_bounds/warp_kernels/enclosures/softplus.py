"""Stable Softplus functions for degrees 1–3 shared by standalone and fused kernels.

Port of _softplus_enclosures: the same fitted tables and empirical error
budgets, not a new floating-point certification. Fixed coefficients use native
Warp evaluation; bitwise agreement with JAX transcendental implementations is
not promised.
"""

from functools import cache
from math import factorial

import numpy as np
import warp as wp

from jnp_bounds import _softplus_enclosures as source
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map, get_enclosure_types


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


@cache
def softplus_linear_ratio_function(dtype: type) -> wp.Function:
    secant = softplus_secant_function(dtype)
    info = np.finfo(np.float32 if dtype == wp.float32 else np.float64)
    eps, tiny = float(info.eps), float(info.tiny)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def linear(c: dtype, x: dtype) -> interval:
        value = secant(c, x)
        pad = dtype(wp.static(64 * eps)) * wp.abs(value) + dtype(wp.static(8 * tiny))
        return interval(wp.max(dtype(0), value - pad), wp.min(dtype(1), value + pad))

    return linear


@cache
def softplus_quadratic_ratio_function(dtype: type) -> wp.Function:
    q_on_form = _softplus_quadratic_core(dtype)
    log1p, _ = _softplus_transcendentals(dtype)
    info = np.finfo(np.float32 if dtype == wp.float32 else np.float64)
    eps, tiny = float(info.eps), float(info.tiny)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def quadratic(c: dtype, x: dtype) -> interval:
        e = wp.exp(-wp.abs(c))
        s = e / (dtype(1) + e)
        t, endpoint = x - c, x
        if c > dtype(0):
            t, endpoint = -t, -x
        value, k = q_on_form(s, log1p(e), t, endpoint)
        pad = k * dtype(eps) * wp.abs(value) + dtype(wp.static(8 * tiny))
        return interval(wp.max(value - pad, dtype(0)), value + pad)

    return quadratic


@cache
def softplus_cubic_ratio_function(dtype: type) -> wp.Function:
    q_on_form = _softplus_quadratic_core(dtype)
    log1p, _ = _softplus_transcendentals(dtype)

    info = np.finfo(np.float32 if dtype == wp.float32 else np.float64)
    eps, tiny = float(info.eps), float(info.tiny)
    interval = dtype_to_vec2_map[dtype]
    ac4 = tuple(1 / factorial(i) for i in range(4, 13 if dtype == wp.float32 else 19))
    bc4 = source._B4_F32 if dtype == wp.float32 else source._B4_F64
    fitting = 2e-11 if dtype == wp.float32 else 2e-22

    @wp.func
    def cubic(c: dtype, x: dtype) -> interval:
        e = wp.exp(-wp.abs(c))
        s = e / (dtype(1) + e)
        t, endpoint = x - c, x
        if c > dtype(0):
            t, endpoint = -t, -x
        k = s * (dtype(1) - s) / dtype(2)
        value, pad = dtype(0), dtype(0)
        if wp.abs(t) > dtype(source._CUBIC_T_SERIES):
            q, budget = q_on_form(s, log1p(e), t, endpoint)
            value = (q - k) / t
            pad = dtype(eps) * ((budget + dtype(4)) * wp.abs(q) + dtype(4) * wp.abs(k)) / wp.abs(t)
        else:
            a4 = dtype(wp.static(ac4[-1]))
            for i in range(wp.static(len(ac4) - 1)):
                a4 = a4 * t + dtype(wp.static(ac4[len(ac4) - 2 - i]))
            a3 = dtype(wp.static(1.0 / 6.0)) + t * a4
            et = dtype(0.5) + t * a3
            h = dtype(1) + t * et
            v = s * t * h
            b4 = dtype(wp.static(bc4[-1]))
            for i in range(wp.static(len(bc4) - 1)):
                b4 = b4 * v + dtype(wp.static(bc4[len(bc4) - 2 - i]))
            k3 = (k / dtype(3)) * wp.tanh(wp.abs(c) / dtype(2))
            b = -s * (dtype(2) * a3 + et * et) / dtype(2)
            cc = s * s * et * (h * h + h + dtype(1)) / dtype(3)
            d = s * s * s * h * h * h * h * b4
            value = k3 + t * s * (a4 + b + cc + d)
            scale = wp.abs(k3) + wp.abs(t * s) * (wp.abs(a4) + wp.abs(b) + wp.abs(cc) + wp.abs(d))
            pad = dtype(wp.static(24 * eps)) * scale + dtype(fitting) * wp.abs(
                t * s * s * s * s * h * h * h * h
            )
        if c > dtype(0):
            value = -value
        pad += dtype(wp.static(16 * tiny))
        return interval(value - pad, value + pad)

    return cubic


@cache
def softplus_linear_functions(dtype: type) -> tuple:
    linear = softplus_linear_ratio_function(dtype)
    log1p, _ = _softplus_transcendentals(dtype)
    enclosure = get_enclosure_types(dtype)[0]

    @wp.func
    def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
        e = wp.exp(-wp.abs(c))
        p0 = wp.max(c, dtype(0)) + log1p(e)
        left, right = linear(c, lo), linear(c, hi)
        return enclosure(p0, left[0], right[1])

    return enclose, softplus_secant_function(dtype)


@cache
def softplus_quadratic_functions(dtype: type) -> tuple:
    quadratic = softplus_quadratic_ratio_function(dtype)
    log1p, _ = _softplus_transcendentals(dtype)
    enclosure = get_enclosure_types(dtype)[1]

    info = np.finfo(np.float32 if dtype == wp.float32 else np.float64)
    eps, tiny = float(info.eps), float(info.tiny)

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
        normalizer = log1p(e)
        p0 = wp.max(c, dtype(0)) + normalizer
        p1 = wp.exp(c - p0)
        left, right = quadratic(c, lo), quadratic(c, hi)
        upper = left[1]
        if -c >= hi:
            upper = right[1]
        elif -c > lo:
            upper = peak_upper(c)
        return enclosure(p0, p1, wp.min(left[0], right[0]), upper)

    return enclose, softplus_secant_function(dtype)


@cache
def softplus_cubic_functions(dtype: type) -> tuple:
    cubic = softplus_cubic_ratio_function(dtype)
    log1p, _ = _softplus_transcendentals(dtype)
    enclosure = get_enclosure_types(dtype)[2]

    info = np.finfo(np.float32 if dtype == wp.float32 else np.float64)
    eps, tiny = float(info.eps), float(info.tiny)
    interval = dtype_to_vec2_map[dtype]
    alpha = info.dtype.type(1.3169578969248167)
    alpha_lo = float(np.nextafter(alpha, info.dtype.type(-np.inf)))
    alpha_hi = float(np.nextafter(alpha, info.dtype.type(np.inf)))

    @wp.func
    def derivative_ratio(x: dtype) -> dtype:
        e = wp.exp(-wp.abs(x))
        s = e / (dtype(1) + e)
        return -(s * (dtype(1) - s) / dtype(6)) * wp.tanh(x / dtype(2))

    @wp.func
    def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
        e = wp.exp(-wp.abs(c))
        normalizer = log1p(e)
        p0 = wp.max(c, dtype(0)) + normalizer
        p1 = wp.exp(c - p0)
        left, right = cubic(c, lo), cubic(c, hi)
        bounds = interval(left[0], right[1])
        if lo >= dtype(-alpha_lo) and hi <= dtype(alpha_lo):
            bounds = interval(right[0], left[1])
        elif not (hi <= dtype(-alpha_hi) or lo >= dtype(alpha_hi)):
            dl, du = derivative_ratio(lo), derivative_ratio(hi)
            lower, upper = wp.min(dl, du), wp.max(dl, du)
            if lo <= dtype(alpha_hi) and hi >= dtype(alpha_lo):
                lower = -dtype(0.016037507477489603)
            if lo <= dtype(-alpha_lo) and hi >= dtype(-alpha_hi):
                upper = dtype(0.016037507477489603)
            pl = dtype(wp.static(32 * eps)) * wp.abs(lower) + dtype(wp.static(8 * tiny))
            pu = dtype(wp.static(32 * eps)) * wp.abs(upper) + dtype(wp.static(8 * tiny))
            bounds = interval(lower - pl, upper + pu)
        # Match the existing fixed quadratic coefficient, retaining positive tails.
        sp = dtype(1) / (dtype(1) + e)
        sm = e / (dtype(1) + e)
        p2 = sp * sm / dtype(2)
        return enclosure(p0, p1, p2, bounds[0], bounds[1])

    return enclose, softplus_secant_function(dtype)


@cache
def softplus_functions(dtype: type, degree: int = 2) -> tuple:
    """Select independent per-degree device functions in Python.

    Returns (enclose, secant) for embedding in arbitrary kernels. No device
    function contains degree dispatch. Each factory builds only its dependencies.
    """
    factories = {
        1: softplus_linear_functions,
        2: softplus_quadratic_functions,
        3: softplus_cubic_functions,
    }
    if degree not in factories:
        raise ValueError("Softplus supports degrees 1, 2, 3")
    return factories[degree](dtype)


@cache
def softplus_ratio_functions(dtype: type) -> tuple:
    """All ratio evaluators for numerical audits; kernel factories select one."""
    log1p, _ = _softplus_transcendentals(dtype)
    return (
        softplus_quadratic_ratio_function(dtype),
        softplus_cubic_ratio_function(dtype),
        softplus_linear_ratio_function(dtype),
        softplus_secant_function(dtype),
        log1p,
    )


def softplus_enclosure_factory(dtype: type, degree: int) -> wp.Function:
    """Primitive factory accepted by generic fused composition builders."""
    return softplus_functions(dtype, degree)[0]
