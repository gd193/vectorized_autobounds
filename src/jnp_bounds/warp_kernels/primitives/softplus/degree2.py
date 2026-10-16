"""Degree-2 Softplus primitive enclosure."""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types

from .numerics import _softplus_quadratic_core, softplus_secant_function


@cache
def softplus_quadratic_ratio_function(dtype: type) -> wp.Function:
    q_on_form = _softplus_quadratic_core(dtype)
    log1p, _ = transcendentals(dtype)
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
def softplus_quadratic_functions(dtype: type) -> tuple:
    quadratic = softplus_quadratic_ratio_function(dtype)
    log1p, _ = transcendentals(dtype)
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
