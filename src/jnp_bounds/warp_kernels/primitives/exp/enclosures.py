"""Exp scalar device functions; numerics mirror ``jax_enclosures.primitives.exp.enclosures``.

Series tables, term counts and padding come from ``primitive_constants.exp``, so
both backends share one numerical source. Real branches replace the JAX selects,
so unused arms need no benign arguments. See ``common.primitive`` for ``Real``,
``Interval`` and the bound names ``D``, ``EPS`` and ``GUARD``.
"""

from functools import cache
from math import factorial

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import exp as source
from jnp_bounds.warp_kernels.common.primitive import (
    EPS,
    GUARD,
    D,
    Interval,
    Real,
    WarpPrimitive,
    bound_in_setup,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.common.scalar_math import endpoint_rule, horner_function
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals

series = bound_in_setup("series")  # Horner over the degree-D series table
INVERSE = bound_in_setup("INVERSE")
FLOOR = bound_in_setup("FLOOR")
expm1 = bound_in_setup("expm1")


def ratio(c: Real, x: Real) -> Interval:
    """Outward bound for the degree-D remainder ratio (JAX ``_ratio_bounds``)."""
    t = x - c
    a = c
    factor = Real(0)
    scale = Real(0)
    if wp.abs(t) <= Real(source._EXP_T_SERIES):
        factor = series(t)
        scale = series(wp.abs(t))
    elif t < Real(0):
        factor = expm1(t) / t
        scale = factor
        for k in range(wp.static(D - 1)):
            inv = Real(wp.static(INVERSE[k]))
            factor, scale = (factor - inv) / t, (scale + inv) / -t
    else:
        m = wp.exp(-t)
        factor = -expm1(-t) / t
        scale = factor
        for k in range(wp.static(D - 1)):
            inv = Real(wp.static(INVERSE[k]))
            factor, scale = (factor - m * inv) / t, (scale + m * inv) / t
        a = x
    h = wp.exp(a / Real(2))
    value = (h * factor) * h
    if wp.isnan(value):
        return Interval(Real(0), Real(wp.inf))
    if wp.isinf(value):
        return Interval(Real(wp.static(FLOOR)), value)
    # The absolute guard is the smallest NORMAL value: arithmetic may flush.
    pad = Real(wp.static(source._K_EXP * EPS)) * (scale / factor) * value + Real(wp.static(GUARD))
    return Interval(wp.max(value - pad, Real(0)), value + pad)


def native(c: Real):
    """exp(c), its JVP and half its second JVP, with JAX's native JVP chain."""
    e = wp.exp(c)
    return e, e, e / Real(2)


def top(c: Real, lo: Real, hi: Real) -> Interval:
    """Theorem 1: exp^(D) increases, so the ratio is monotone in x."""
    return endpoint_rule(ratio(c, lo), ratio(c, hi), True)


def setup(dtype, degree):
    np_dtype = numpy_dtype(dtype)
    info = np.finfo(np_dtype)
    return {
        "series": horner_function(dtype, source._series(degree, np_dtype)),
        "INVERSE": tuple(1 / factorial(k - 1) for k in range(2, degree + 1)),
        "FLOOR": float(info.max * (1 - np_dtype.type(source._K_EXP) * info.eps)),
        "expm1": transcendentals(dtype)[1],
    }


EXP = WarpPrimitive("exp", (1, 2, 3), ratio=ratio, native=native, top=top, setup=setup)


@cache
def value_range(dtype):
    """Monotone image with the same padded derivative limit as the JAX provider."""
    from ...common.types import dtype_to_vec2_map

    interval = dtype_to_vec2_map[dtype]
    linear_ratio = EXP.ratio(dtype, 1)

    @wp.func
    def image(region: interval) -> interval:
        lo = linear_ratio(region[0], region[0])
        hi = linear_ratio(region[1], region[1])
        return interval(lo[0], hi[1])

    return image
