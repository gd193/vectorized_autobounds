"""Degree-3 Softplus primitive enclosure."""

from functools import cache
from math import factorial

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import softplus as source
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types

from .numerics import _softplus_quadratic_core, softplus_secant_function


@cache
def softplus_cubic_ratio_function(dtype: type) -> wp.Function:
    q_on_form = _softplus_quadratic_core(dtype)
    log1p, _ = transcendentals(dtype)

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
def softplus_cubic_functions(dtype: type) -> tuple:
    cubic = softplus_cubic_ratio_function(dtype)
    log1p, _ = transcendentals(dtype)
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
        # Match JAX's repeated JVP of softplus, (1 - p1) * p1, not the stable
        # sigmoid product: the enclosed function is JAX's softplus.
        p2 = (dtype(1) - p1) * p1 / dtype(2)
        return enclosure(p0, p1, p2, bounds[0], bounds[1])

    return enclose, softplus_secant_function(dtype)
