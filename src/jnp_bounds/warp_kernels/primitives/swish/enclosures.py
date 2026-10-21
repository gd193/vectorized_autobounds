"""Swish scalar device functions; numerics mirror ``jax_enclosures.primitives.swish.enclosures``.

R_swish,d(x0, x) = x0*R_sigmoid,d(x0, x) + R_sigmoid,d-1(x0, x), from the
sigmoid ratio functions, with R_sigmoid,0(x0, x) = sigmoid(x). Turning points,
their values and padding come from ``primitive_constants.swish``. Real branches
replace the JAX selects. Fixed coefficients repeat the native JAX JVP chain of
x*sigmoid(x) with XLA's GPU rounding (``common.native_jax``).
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import swish as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types
from jnp_bounds.warp_kernels.primitives.sigmoid.enclosures import (
    sigmoid_native_coefficients,
    sigmoid_ratio_function,
)
from jnp_bounds.warp_kernels.primitives.tanh.enclosures import enclosure_from


def _numpy(dtype: type) -> np.dtype:
    return np.dtype(np.float32 if dtype == wp.float32 else np.float64)


def _neighbors(value: float, dtype: type) -> tuple[float, float]:
    """Stored neighbors below and above a rounded constant, as in the JAX guards."""
    v = _numpy(dtype).type(value)
    return float(np.nextafter(v, -np.inf)), float(np.nextafter(v, np.inf))


def _padded(value: float, dtype: type) -> tuple[float, float]:
    """The JAX _padded_constant bounds, rounded in the working dtype."""
    numpy = _numpy(dtype).type
    info = np.finfo(_numpy(dtype))
    v = numpy(value)
    pad = numpy(32) * info.eps * np.abs(v) + numpy(8) * info.tiny
    return float(v - pad), float(v + pad)


@cache
def _sigmoid_value_function(dtype: type) -> wp.Function:
    """ratio(c, x) -> vec2 for R_sigmoid,0 = sigmoid(x), from exp(-|x|)."""
    info = np.finfo(_numpy(dtype))
    k, tiny = float(source._K_SWISH_SIGMOID * info.eps), float(8 * info.tiny)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def ratio(x0: dtype, x: dtype) -> interval:
        e = wp.exp(-wp.abs(x))
        s = e / (dtype(1) + e)
        if x >= dtype(0):
            s = dtype(1) / (dtype(1) + e)
        pad = dtype(wp.static(k)) * s + dtype(wp.static(tiny))
        return interval(s - pad, s + pad)

    return ratio


@cache
def swish_ratio_function(dtype: type, degree: int = 2) -> wp.Function:
    """ratio(c, x) -> vec2: outward bound for the degree-d swish remainder ratio."""
    if degree not in (1, 2, 3):
        raise ValueError("Warp swish ratios support degrees 1, 2, 3")
    top = sigmoid_ratio_function(dtype, degree)
    below = (
        _sigmoid_value_function(dtype) if degree == 1 else sigmoid_ratio_function(dtype, degree - 1)
    )
    info = np.finfo(_numpy(dtype))
    k, tiny = float(source._K_SWISH_COMBINE * info.eps), float(8 * info.tiny)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def ratio(x0: dtype, x: dtype) -> interval:
        t = top(x0, x)
        b = below(x0, x)
        p = x0 * t[0]
        q = x0 * t[1]
        scale = wp.max(wp.abs(p), wp.abs(q)) + wp.max(wp.abs(b[0]), wp.abs(b[1]))
        pad = dtype(wp.static(k)) * scale + dtype(wp.static(tiny))
        return interval(wp.min(p, q) + b[0] - pad, wp.max(p, q) + b[1] + pad)

    return ratio


@cache
def _turn_function(dtype: type) -> wp.Function:
    """Fold one turning point (below, above, value bounds) into a Corollary 1 range."""

    @wp.func
    def turn(
        lo: dtype,
        hi: dtype,
        below: dtype,
        above: dtype,
        vlo: dtype,
        vhi: dtype,
        low: dtype,
        high: dtype,
        turning: bool,
    ):
        if (lo <= above) and (hi >= below):
            return wp.min(low, vlo), wp.max(high, vhi), True
        return low, high, turning

    return turn


def _turns(dtype: type, turns) -> list[tuple[float, float, float, float]]:
    return [(*_neighbors(point, dtype), *_padded(value, dtype)) for point, value in turns]


def _with_center(dtype: type, hull_top: wp.Function) -> wp.Function:
    """top(c, lo, hi) = hull_top on the region widened to contain c, as in JAX."""
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def top(c: dtype, lo: dtype, hi: dtype) -> interval:
        return hull_top(c, wp.min(lo, c), wp.max(hi, c))

    return top


@cache
def swish_coefficient_function(dtype: type, degree: int) -> wp.Function:
    """top(c, lower, upper) -> vec2: the JAX swish*_coefficient_bounds rule."""
    ratio = swish_ratio_function(dtype, degree)
    info = np.finfo(_numpy(dtype))
    eps, tiny = float(info.eps), float(info.tiny)
    interval = dtype_to_vec2_map[dtype]
    turn = _turn_function(dtype)

    if degree == 1:
        a = float(_numpy(dtype).type(source._SWISH_A))
        al, au = _neighbors(source._SWISH_A, dtype)
        _, peak = _padded(source._SWISH_SLOPE_PEAK, dtype)
        trough, _ = _padded(source._SWISH_SLOPE_TROUGH, dtype)

        @wp.func
        def split(c: dtype, s: dtype, far: dtype, extreme: dtype, maximum: bool) -> dtype:
            # _secant_extreme: E + w*(R(c, s) - E), w = (s - c)/(far - c).
            w = dtype(0)
            if far != c:
                w = wp.clamp((s - c) / (far - c), dtype(0), dtype(1))
            r = ratio(c, s)
            near = r[0]
            if maximum:
                near = r[1]
            value = extreme + w * (near - extreme)
            pad = dtype(wp.static(8 * eps)) * (wp.abs(extreme) + wp.abs(near)) + dtype(
                wp.static(8 * tiny)
            )
            if maximum:
                return value + pad
            return value - pad

        @wp.func
        def hull_top(c: dtype, lo: dtype, hi: dtype) -> interval:
            left = ratio(c, lo)
            right = ratio(c, hi)
            middle = ratio(c, c)
            low = wp.min(wp.min(left[0], right[0]), middle[0])
            high = wp.max(wp.max(left[1], right[1]), middle[1])
            if (lo <= dtype(-al)) and (hi >= dtype(-au)):
                if c < dtype(-a):
                    low = wp.min(low, split(c, dtype(-au), hi, dtype(trough), False))
                else:
                    low = wp.min(low, split(c, dtype(-al), lo, dtype(trough), False))
            if (lo <= dtype(au)) and (hi >= dtype(al)):
                if c < dtype(a):
                    high = wp.max(high, split(c, dtype(al), hi, dtype(peak), True))
                else:
                    high = wp.max(high, split(c, dtype(au), lo, dtype(peak), True))
            return interval(wp.max(low, dtype(trough)), wp.min(high, dtype(peak)))

        return _with_center(dtype, hull_top)

    if degree == 2:
        inner, _ = _neighbors(source._SWISH_B, dtype)
        (b0, b1, b2, b3), (z0, z1, z2, z3), (c0, c1, c2, c3) = _turns(
            dtype,
            (
                (-source._SWISH_B, source._SWISH_HESSIAN_TROUGH),
                (0.0, source._SWISH_HESSIAN_PEAK),
                (source._SWISH_B, source._SWISH_HESSIAN_TROUGH),
            ),
        )

        @wp.func
        def hull_top(c: dtype, lo: dtype, hi: dtype) -> interval:
            left = ratio(c, lo)
            right = ratio(c, hi)
            if (lo >= dtype(-inner)) and (hi <= dtype(inner)):
                # Theorem 2 about 0.
                peak = ratio(c, wp.clamp(-c, lo, hi))
                return interval(wp.min(left[0], right[0]), peak[1])
            at_lo = ratio(lo, lo)
            at_hi = ratio(hi, hi)
            low = wp.min(at_lo[0], at_hi[0])
            high = wp.max(at_lo[1], at_hi[1])
            turning = False
            low, high, turning = turn(
                lo, hi, dtype(b0), dtype(b1), dtype(b2), dtype(b3), low, high, turning
            )
            low, high, turning = turn(
                lo, hi, dtype(z0), dtype(z1), dtype(z2), dtype(z3), low, high, turning
            )
            low, high, turning = turn(
                lo, hi, dtype(c0), dtype(c1), dtype(c2), dtype(c3), low, high, turning
            )
            if turning:
                return interval(low, high)
            return interval(wp.min(left[0], right[0]), wp.max(left[1], right[1]))

        return _with_center(dtype, hull_top)

    if degree != 3:
        raise ValueError("Warp swish enclosures support degrees 1, 2, 3")
    (a0, a1, a2, a3), (b0, b1, b2, b3), (c0, c1, c2, c3), (d0, d1, d2, d3) = _turns(
        dtype,
        (
            (-source._SWISH_C2, -source._SWISH_CUBIC_C2),
            (-source._SWISH_C1, source._SWISH_CUBIC_C1),
            (source._SWISH_C1, -source._SWISH_CUBIC_C1),
            (source._SWISH_C2, source._SWISH_CUBIC_C2),
        ),
    )

    @wp.func
    def hull_top(c: dtype, lo: dtype, hi: dtype) -> interval:
        left = ratio(c, lo)
        right = ratio(c, hi)
        at_lo = ratio(lo, lo)
        at_hi = ratio(hi, hi)
        low = wp.min(at_lo[0], at_hi[0])
        high = wp.max(at_lo[1], at_hi[1])
        turning = False
        low, high, turning = turn(
            lo, hi, dtype(a0), dtype(a1), dtype(a2), dtype(a3), low, high, turning
        )
        low, high, turning = turn(
            lo, hi, dtype(b0), dtype(b1), dtype(b2), dtype(b3), low, high, turning
        )
        low, high, turning = turn(
            lo, hi, dtype(c0), dtype(c1), dtype(c2), dtype(c3), low, high, turning
        )
        low, high, turning = turn(
            lo, hi, dtype(d0), dtype(d1), dtype(d2), dtype(d3), low, high, turning
        )
        if turning:
            return interval(low, high)
        return interval(wp.min(left[0], right[0]), wp.max(left[1], right[1]))

    return _with_center(dtype, hull_top)


@cache
def swish_native_coefficients(dtype: type) -> wp.Function:
    """(p0, p1, p2) = native JAX silu, its JVP and half its second JVP at c.

    silu(x) = x*s(x). JAX's product rule adds xdot*y + x*ydot in that order and
    the logistic JVP is s*(1 - s), so with s' = s*(1 - s) and
    s'' = s'*(1 - s) + s*(-s'): p1 = s + c*s' and 2*p2 = s' + (s' + c*s'').
    """
    mul, add, _, _ = native_jax(dtype)
    sigmoid = sigmoid_native_coefficients(dtype)

    @wp.func
    def coefficients(c: dtype):
        s, d, _ = sigmoid(c)
        q = dtype(1) - s
        dd = add(mul(d, q), mul(s, -d))
        return mul(c, s), add(s, mul(c, d)), mul(add(d, add(d, mul(c, dd))), dtype(0.5))

    return coefficients


@cache
def swish_enclosure_function(dtype: type, degree: int) -> wp.Function:
    """enclose(c, lo, hi) -> degree struct from ``get_enclosure_types(dtype)``."""
    top = swish_coefficient_function(dtype, degree)
    enclosure = get_enclosure_types(dtype)[degree - 1]
    return enclosure_from(dtype, degree, swish_native_coefficients(dtype), top, enclosure)
