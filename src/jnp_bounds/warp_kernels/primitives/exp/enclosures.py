"""Exp scalar device functions; numerics mirror ``jax_enclosures.primitives.exp.enclosures``.

Series tables, term counts and padding come from ``primitive_constants.exp``, so
both backends share one numerical source. Real branches replace the JAX selects,
so unused arms need no benign arguments.
"""

from functools import cache
from math import factorial

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import exp as source
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types


@cache
def exp_ratio_function(dtype: type, degree: int) -> wp.Function:
    """ratio(c, x) -> vec2: outward bound for the degree-d remainder ratio.

    Same branches, constants and padding as ``jax_enclosures.primitives.exp.enclosures._ratio_bounds``.
    """
    if degree not in (1, 2, 3):
        raise ValueError("Warp exp ratios support degrees 1, 2, 3")
    _, expm1 = transcendentals(dtype)
    np_dtype = np.dtype(np.float32 if dtype == wp.float32 else np.float64)
    info = np.finfo(np_dtype)
    eps, tiny = float(info.eps), float(info.tiny)
    floor = float(info.max * (1 - np_dtype.type(source._K_EXP) * info.eps))
    coeffs = source._series(degree, np_dtype)
    inverse = [1 / factorial(k - 1) for k in range(2, degree + 1)]
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def ratio(c: dtype, x: dtype) -> interval:
        t = x - c
        a = c
        factor = dtype(0)
        scale = dtype(0)
        if wp.abs(t) <= dtype(source._EXP_T_SERIES):
            at = wp.abs(t)
            factor = dtype(wp.static(coeffs[-1]))
            scale = factor
            for i in range(wp.static(len(coeffs) - 1)):
                factor = factor * t + dtype(wp.static(coeffs[len(coeffs) - 2 - i]))
                scale = scale * at + dtype(wp.static(coeffs[len(coeffs) - 2 - i]))
        elif t < dtype(0):
            factor = expm1(t) / t
            scale = factor
            for k in range(wp.static(degree - 1)):
                inv = dtype(wp.static(inverse[k]))
                factor, scale = (factor - inv) / t, (scale + inv) / -t
        else:
            m = wp.exp(-t)
            factor = -expm1(-t) / t
            scale = factor
            for k in range(wp.static(degree - 1)):
                inv = dtype(wp.static(inverse[k]))
                factor, scale = (factor - m * inv) / t, (scale + m * inv) / t
            a = x
        h = wp.exp(a / dtype(2))
        value = (h * factor) * h
        if wp.isnan(value):
            return interval(dtype(0), dtype(wp.inf))
        if wp.isinf(value):
            return interval(dtype(wp.static(floor)), value)
        # The absolute guard is the smallest NORMAL value: arithmetic may flush.
        pad = dtype(wp.static(source._K_EXP * eps)) * (scale / factor) * value + dtype(
            wp.static(8 * tiny)
        )
        return interval(wp.max(value - pad, dtype(0)), value + pad)

    return ratio


def exp_linear_ratio_function(dtype: type) -> wp.Function:
    return exp_ratio_function(dtype, 1)


def exp_quadratic_ratio_function(dtype: type) -> wp.Function:
    return exp_ratio_function(dtype, 2)


def exp_cubic_ratio_function(dtype: type) -> wp.Function:
    return exp_ratio_function(dtype, 3)


@cache
def exp_enclosure_function(dtype: type, degree: int) -> wp.Function:
    """enclose(c, lo, hi) -> degree struct from ``get_enclosure_types(dtype)``.

    Fixed coefficients exp(c)/k! use the operations of JAX's native JVP chain;
    the top coefficient is [ratio(c, lo)[0], ratio(c, hi)[1]] (Theorem 1).
    """
    ratio = exp_ratio_function(dtype, degree)
    enclosure = get_enclosure_types(dtype)[degree - 1]

    if degree == 1:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            return enclosure(wp.exp(c), ratio(c, lo)[0], ratio(c, hi)[1])

    elif degree == 2:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            e = wp.exp(c)
            return enclosure(e, e, ratio(c, lo)[0], ratio(c, hi)[1])

    else:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            e = wp.exp(c)
            return enclosure(e, e, e / dtype(2), ratio(c, lo)[0], ratio(c, hi)[1])

    return enclose
