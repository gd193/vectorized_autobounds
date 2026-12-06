"""Log scalar device functions; numerics mirror ``jax_enclosures.primitives.log.enclosures``.

Series tables, thresholds, term counts and padding come from
``primitive_constants.log``, so both backends share one numerical source. Real
branches replace the JAX selects, so unused arms need no benign arguments.
Fixed coefficients repeat the native JAX JVP chain of log with XLA's GPU
rounding (``common.native_jax``). Off the domain every output is NaN.
See ``common.primitive`` for ``Real``, ``Interval`` and the bound names.
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import log as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.primitive import (
    EPS,
    GUARD,
    MAX,
    TINY,
    D,
    Interval,
    Real,
    WarpPrimitive,
    bound_in_setup,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.common.scalar_math import endpoint_rule, horner_function

atanh_series = bound_in_setup("atanh_series")
OVERFLOW = bound_in_setup("OVERFLOW")  # max*(1 - K*eps) with the sign of L_D
SIGN_ONLY = bound_in_setup("SIGN_ONLY")  # [0, inf] or [-inf, 0] for the sign of L_D
input_kind = bound_in_setup("input_kind")
native_mul = bound_in_setup("native_mul")
native_div = bound_in_setup("native_div")


@cache
def atanh_series_function(dtype, offset):
    evaluate = horner_function(dtype, source._series(offset, numpy_dtype(dtype)))

    @wp.func(inline=True)
    def series(t: dtype):
        m = dtype(1) / (dtype(2) + t)
        s = t * m
        value = evaluate(s * s)
        if wp.static(offset == 3):
            value = dtype(2) * (m * m * m) * value
        return m, value

    return series


def ratio(c: Real, x: Real) -> Interval:
    """Outward bound for the degree-D remainder ratio (JAX ``_ratio_bounds``)."""
    center_kind = input_kind(c)
    x_kind = input_kind(x)
    if center_kind == 0 or x_kind == 0:
        return Interval(Real(wp.nan), Real(wp.nan))
    if center_kind == 1 or x_kind == 1:
        return Interval(Real(wp.static(SIGN_ONLY[0])), Real(wp.static(SIGN_ONLY[1])))
    # The difference can be subnormal even when both inputs are normal.
    t = x / c - Real(1)
    value = Real(0)
    scale = Real(0)
    if t >= Real(wp.static(source._LOG_T_LOW)) and t <= Real(wp.static(source._LOG_T_HIGH)):
        m, series = atanh_series(t)
        if wp.static(D == 1):
            value = Real(2) * m * series
            scale = value
        else:
            tail = series
            if wp.static(D == 2):
                value = t * tail - m
                scale = wp.abs(t) * tail + m
            else:
                value = m / Real(2) + tail
                scale = value
        for _k in range(wp.static(D)):
            value = value / c
            scale = scale / c
    else:
        input_ratio = x / c
        log_ratio = Real(0)
        log_scale = Real(0)
        if input_ratio >= Real(wp.static(TINY)) and input_ratio <= Real(wp.static(MAX)):
            log_ratio = wp.log(input_ratio)
            log_scale = wp.abs(log_ratio)
        else:
            log_x = wp.log(x)
            log_center = wp.log(c)
            log_ratio = log_x - log_center
            log_scale = wp.abs(log_x) + wp.abs(log_center)
        delta = x - c
        abs_delta = wp.abs(delta)
        inverse_center = Real(1) / c
        value = log_ratio / delta
        scale = log_scale / abs_delta
        if wp.static(D >= 2):
            value = (value - inverse_center) / delta
            scale = (scale + inverse_center) / abs_delta
        if wp.static(D == 3):
            cubic_correction = (inverse_center / delta) * (inverse_center / Real(2))
            value = value / delta + cubic_correction
            scale = scale / abs_delta + wp.abs(cubic_correction)
    if wp.isnan(value):
        return Interval(Real(wp.static(SIGN_ONLY[0])), Real(wp.static(SIGN_ONLY[1])))
    if wp.isinf(value):
        if value > Real(0):
            return Interval(Real(wp.static(OVERFLOW)), value)
        return Interval(value, Real(wp.static(OVERFLOW)))
    # The absolute guard is the smallest NORMAL value: arithmetic may flush.
    pad = Real(wp.static(source._K_LOG * EPS)) * scale + Real(wp.static(GUARD))
    return Interval(value - pad, value + pad)


def top(c: Real, lo: Real, hi: Real) -> Interval:
    """Theorem 1, Table 1: log^(D) decreases for odd D and increases for even D."""
    return endpoint_rule(ratio(c, lo), ratio(c, hi), wp.static(D % 2 == 0))


def domain(c: Real, lo: Real, hi: Real) -> Real:
    """A region meeting x <= 0 makes the center NaN; the region contains c."""
    if lo > Real(0):
        return c
    return Real(wp.nan)


def native(c: Real):
    """(p0, p1, p2) = native JAX log, its JVP and half its second JVP at c.

    JAX's log JVP is 1/x; its JVP is -1 * integer_pow(x, -2), which XLA lowers
    to 1/(x*x). Halving and negation are exact.
    """
    return (
        wp.log(c),
        native_div(Real(1), c),
        native_mul(-native_div(Real(1), native_mul(c, c)), Real(0.5)),
    )


def setup(dtype, degree):
    np_dtype = numpy_dtype(dtype)
    info = np.finfo(np_dtype)
    # R has the sign of L_D; overflow proves |R| >= max*(1 - K*eps).
    sign = -1 if degree == 2 else 1
    # Integer classification survives GPU flushing: 0 = invalid,
    # 1 = positive subnormal, 2 = positive normal.
    if dtype == wp.float32:
        classification = """
            union { float f; unsigned int u; } bits;
            bits.f = x;
            if (bits.u == 0 || bits.u >= 0x7f800000u) return 0;
            return bits.u < 0x00800000u ? 1 : 2;
        """
    else:
        classification = """
            union { double f; unsigned long long u; } bits;
            bits.f = x;
            if (bits.u == 0 || bits.u >= 0x7ff0000000000000ull) return 0;
            return bits.u < 0x0010000000000000ull ? 1 : 2;
        """

    @wp.func_native(classification)
    def input_kind(x: dtype) -> wp.int32: ...

    native_mul, _, native_div, _ = native_jax(dtype)
    return {
        "atanh_series": atanh_series_function(dtype, 1 if degree == 1 else 3),
        "OVERFLOW": float(sign * info.max * (1 - np_dtype.type(source._K_LOG) * info.eps)),
        "SIGN_ONLY": (-float("inf"), 0.0) if sign < 0 else (0.0, float("inf")),
        "input_kind": input_kind,
        "native_mul": native_mul,
        "native_div": native_div,
    }


LOG = WarpPrimitive(
    "log", (1, 2, 3), ratio=ratio, native=native, top=top, domain=domain, setup=setup
)


@cache
def value_range(dtype):
    """Monotone image through the existing padded secant, matching JAX's rule."""
    from ...common.interval_arithmetic import (
        corrected_interval_arithmetic,
        normal_interval_arithmetic,
    )
    from ...common.types import dtype_to_vec2_map

    interval = dtype_to_vec2_map[dtype]
    linear_ratio = LOG.ratio(dtype, 1)
    add = corrected_interval_arithmetic(dtype)[0]
    multiply = normal_interval_arithmetic(dtype)[4]

    @wp.func
    def endpoint(x: dtype) -> interval:
        delta = add(interval(x, x), interval(dtype(-1), dtype(-1)))
        return multiply(linear_ratio(dtype(1), x), delta)

    @wp.func
    def image(region: interval) -> interval:
        lo, hi = endpoint(region[0]), endpoint(region[1])
        return interval(lo[0], hi[1])

    return image
