"""Tanh scalar device functions; numerics mirror ``jax_enclosures.primitives.tanh.enclosures``.

Series tables, thresholds, turning points and padding come from ``primitive_constants.tanh``.
Real branches replace the JAX selects, so unused arms need no benign arguments.
Fixed coefficients repeat the native JAX JVP chain with XLA's GPU rounding
(``common.native_jax``): T = tanh(c), (1 + T)*(1 - T), and the product rule.
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import tanh as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types


def _numpy(dtype: type) -> np.dtype:
    return np.dtype(np.float32 if dtype == wp.float32 else np.float64)


def _neighbors(value: float, dtype: type) -> tuple[float, float]:
    """Stored neighbors below and above a rounded constant, as in the JAX guards."""
    v = _numpy(dtype).type(value)
    return float(np.nextafter(v, -np.inf)), float(np.nextafter(v, np.inf))


@cache
def tanh_center_function(dtype: type) -> wp.Function:
    """For a <= 0: T = tanh(a), S = sech(a)**2 and q = exp(2a), as _center_terms."""
    _, expm1 = transcendentals(dtype)

    @wp.func
    def center(a: dtype):
        q = wp.exp(dtype(2) * a)
        return (
            expm1(dtype(2) * a) / (dtype(1) + q),
            dtype(4) * q / ((dtype(1) + q) * (dtype(1) + q)),
            q,
        )

    return center


@cache
def tanh_ratio_function(dtype: type, degree: int = 2) -> wp.Function:
    """ratio(c, x) -> vec2: outward bound for the degree-d tanh remainder ratio."""
    if degree not in (1, 2, 3):
        raise ValueError("Warp tanh ratios support degrees 1, 2, 3")
    _, expm1 = transcendentals(dtype)
    center = tanh_center_function(dtype)
    info = np.finfo(_numpy(dtype))
    eps, tiny = float(info.eps), float(info.tiny)
    coeffs = source._series(_numpy(dtype))
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def ratio(x0: dtype, x: dtype) -> interval:
        flip = x0 > dtype(0)
        c = x0
        endpoint = x
        if flip:
            c = -x0
            endpoint = -x
        t = endpoint - c
        T, S, q = center(c)
        value = dtype(0)
        scale = dtype(0)
        k = dtype(source._K_TANH_SERIES)
        if wp.abs(t) <= dtype(source._TANH_T_SERIES):
            t2 = t * t
            pt = dtype(wp.static(coeffs[-1]))
            for i in range(wp.static(len(coeffs) - 1)):
                pt = pt * t2 + dtype(wp.static(coeffs[len(coeffs) - 2 - i]))
            a = t * pt
            g = dtype(1) + t * a
            den = dtype(1) + T * (t * g)
            if wp.static(degree == 1):
                value = S * g / den
                scale = value
            elif wp.static(degree == 2):
                value = S * (a - T * g) / den
                scale = S * (wp.abs(a) + wp.abs(T) * g) / den
            else:
                value = S * (pt * (dtype(1) - T * t) + T * T * g) / den
                scale = S * (wp.abs(pt) * (dtype(1) + wp.abs(T * t)) + T * T * g) / den
        else:
            p = wp.exp(dtype(-2) * wp.abs(endpoint))
            m = -expm1(dtype(-2) * wp.abs(t))
            weight = q
            if endpoint > dtype(0):
                weight = dtype(1)
            elif endpoint > c:
                weight = p
            sign = dtype(1)
            if t < dtype(0):
                sign = dtype(-1)
            d = dtype(2) * sign * m * weight / ((dtype(1) + p) * (dtype(1) + q))
            slope = d / t
            if wp.static(degree == 1):
                value = slope
                scale = wp.abs(slope)
            else:
                value = (slope - S) / t
                scale = (wp.abs(slope) + S) / wp.abs(t)
                if wp.static(degree == 3):
                    value = (value + T * S) / t
                    scale = (scale + wp.abs(T) * S) / wp.abs(t)
            k = dtype(source._K_TANH_DIRECT)
        # Odd degrees are invariant under reflection; degree 2 changes sign.
        if wp.static(degree == 2):  # noqa: SIM102 - static degree, then runtime branch
            if flip:
                value = -value
        # The absolute guard is the smallest NORMAL value: arithmetic may flush.
        pad = k * scale * dtype(eps) + dtype(wp.static(8 * tiny))
        lower = value - pad
        upper = value + pad
        if wp.static(degree == 1):
            # Secant slopes of tanh lie in (0, 1].
            lower = wp.max(lower, dtype(0))
            upper = wp.min(upper, dtype(1))
        return interval(lower, upper)

    return ratio


def tanh_linear_ratio_function(dtype: type) -> wp.Function:
    return tanh_ratio_function(dtype, 1)


def tanh_cubic_ratio_function(dtype: type) -> wp.Function:
    return tanh_ratio_function(dtype, 3)


@cache
def tanh_coefficient_function(dtype: type, degree: int) -> wp.Function:
    """top(c, lower, upper) -> vec2: the JAX tanh*_coefficient_bounds rule."""
    ratio = tanh_ratio_function(dtype, degree)
    center = tanh_center_function(dtype)
    info = np.finfo(_numpy(dtype))
    eps, tiny = float(info.eps), float(info.tiny)
    interval = dtype_to_vec2_map[dtype]
    al, au = _neighbors(source._TANH_ALPHA, dtype)
    bl, bu = _neighbors(source._TANH_BETA, dtype)

    if degree == 1:

        @wp.func
        def top(c: dtype, lo: dtype, hi: dtype) -> interval:
            left = ratio(c, lo)
            right = ratio(c, hi)
            if hi <= dtype(0):
                return interval(left[0], right[1])
            if lo >= dtype(0):
                return interval(right[0], left[1])
            middle = ratio(c, c)
            return interval(wp.min(wp.min(left[0], right[0]), middle[0]), dtype(1))

    elif degree == 2:

        @wp.func
        def second(x: dtype) -> dtype:
            T, S, _ = center(-wp.abs(x))
            if x > dtype(0):
                return T * S
            return -T * S

        @wp.func
        def top(c: dtype, lo: dtype, hi: dtype) -> interval:
            left = ratio(c, lo)
            right = ratio(c, hi)
            if (hi <= dtype(-au)) or (lo >= dtype(au)):
                return interval(left[0], right[1])
            if (lo >= dtype(-al)) and (hi <= dtype(al)):
                return interval(right[0], left[1])
            dl = second(lo)
            du = second(hi)
            low = wp.min(dl, du)
            high = wp.max(dl, du)
            if (lo <= dtype(au)) and (hi >= dtype(al)):
                low = dtype(-source._TANH_PEAK)
            if (lo <= dtype(-al)) and (hi >= dtype(-au)):
                high = dtype(source._TANH_PEAK)
            pl = dtype(wp.static(32 * eps)) * wp.abs(low) + dtype(wp.static(8 * tiny))
            pu = dtype(wp.static(32 * eps)) * wp.abs(high) + dtype(wp.static(8 * tiny))
            return interval(low - pl, high + pu)

    else:

        @wp.func
        def third(x: dtype):
            T, S, _ = center(-wp.abs(x))
            return S * (dtype(3) * T * T - dtype(1)) / dtype(3), S * (
                dtype(3) * T * T + dtype(1)
            ) / dtype(3)

        @wp.func
        def top(c: dtype, lo: dtype, hi: dtype) -> interval:
            left = ratio(c, lo)
            right = ratio(c, hi)
            if (hi <= dtype(-bu)) or ((lo >= dtype(0)) and (hi <= dtype(bl))):
                return interval(left[0], right[1])
            if ((lo >= dtype(-bl)) and (hi <= dtype(0))) or (lo >= dtype(bu)):
                return interval(right[0], left[1])
            dl, ml = third(lo)
            du, mu = third(hi)
            low = wp.min(dl, du)
            high = wp.max(dl, du)
            if (lo <= dtype(0)) and (hi >= dtype(0)):
                low = dtype(source._TANH_CUBIC_TROUGH)
            if ((lo <= dtype(bu)) and (hi >= dtype(bl))) or (
                (lo <= dtype(-bl)) and (hi >= dtype(-bu))
            ):
                high = dtype(source._TANH_CUBIC_PEAK)
            magnitude = wp.max(ml, mu)
            pl = dtype(wp.static(32 * eps)) * wp.max(wp.abs(low), magnitude) + dtype(
                wp.static(8 * tiny)
            )
            pu = dtype(wp.static(32 * eps)) * wp.max(wp.abs(high), magnitude) + dtype(
                wp.static(8 * tiny)
            )
            return interval(low - pl, high + pu)

    return top


@cache
def tanh_native_coefficients(dtype: type) -> wp.Function:
    """(p0, p1, p2) = native JAX tanh, its JVP and half its second JVP at c."""
    mul, add, _, tanh = native_jax(dtype)

    @wp.func
    def coefficients(c: dtype):
        T = tanh(c)
        a = dtype(1) + T
        q = dtype(1) - T
        p1 = mul(a, q)
        return T, p1, mul(add(mul(p1, q), mul(a, -p1)), dtype(0.5))

    return coefficients


@cache
def tanh_enclosure_function(dtype: type, degree: int) -> wp.Function:
    """enclose(c, lo, hi) -> degree struct from ``get_enclosure_types(dtype)``."""
    top = tanh_coefficient_function(dtype, degree)
    coefficients = tanh_native_coefficients(dtype)
    enclosure = get_enclosure_types(dtype)[degree - 1]
    return enclosure_from(dtype, degree, coefficients, top, enclosure)


def enclosure_from(dtype, degree, coefficients, top, enclosure) -> wp.Function:
    """Assemble native fixed coefficients and a top interval into a degree struct."""
    if degree == 1:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            p0, _, _ = coefficients(c)
            r = top(c, lo, hi)
            return enclosure(p0, r[0], r[1])

    elif degree == 2:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            p0, p1, _ = coefficients(c)
            r = top(c, lo, hi)
            return enclosure(p0, p1, r[0], r[1])

    else:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            p0, p1, p2 = coefficients(c)
            r = top(c, lo, hi)
            return enclosure(p0, p1, p2, r[0], r[1])

    return enclose
