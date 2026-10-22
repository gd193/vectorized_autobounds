"""Log scalar device functions; numerics mirror ``jax_enclosures.primitives.log.enclosures``.

Series tables, thresholds, term counts and padding come from
``primitive_constants.log``, so both backends share one numerical source. Real
branches replace the JAX selects, so unused arms need no benign arguments.
Fixed coefficients repeat the native JAX JVP chain of log with XLA's GPU
rounding (``common.native_jax``). Off the domain every output is NaN.
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import log as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.scalar_enclosures import enclosure_from, numpy_dtype
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types


@cache
def log_ratio_function(dtype: type, degree: int) -> wp.Function:
    """ratio(c, x) -> vec2: outward bound for the degree-d remainder ratio.

    Matches ``jax_enclosures.primitives.log.enclosures._ratio_bounds``.
    """
    if degree not in (1, 2, 3):
        raise ValueError("Warp log ratios support degrees 1, 2, 3")
    np_dtype = numpy_dtype(dtype)
    info = np.finfo(np_dtype)
    relative_padding = float(source._K_LOG * info.eps)
    absolute_padding = float(8 * info.tiny)
    smallest_normal = float(info.tiny)
    largest_finite = float(info.max)
    # R has the sign of L_d; overflow proves |R| >= max*(1 - K*eps).
    sign = -1 if degree == 2 else 1
    overflow_bound = float(sign * info.max * (1 - np_dtype.type(source._K_LOG) * info.eps))
    sign_only_bounds = (-float("inf"), 0.0) if sign < 0 else (0.0, float("inf"))
    series_coeffs = source._series(1 if degree == 1 else 3, np_dtype)
    interval = dtype_to_vec2_map[dtype]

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

    @wp.func
    def ratio(c: dtype, x: dtype) -> interval:
        center_kind = input_kind(c)
        x_kind = input_kind(x)
        if center_kind == 0 or x_kind == 0:
            return interval(dtype(wp.nan), dtype(wp.nan))
        if center_kind == 1 or x_kind == 1:
            return interval(
                dtype(wp.static(sign_only_bounds[0])), dtype(wp.static(sign_only_bounds[1]))
            )
        # The difference can be subnormal even when both inputs are normal.
        t = x / c - dtype(1)
        value = dtype(0)
        scale = dtype(0)
        if t >= dtype(wp.static(source._LOG_T_LOW)) and t <= dtype(wp.static(source._LOG_T_HIGH)):
            m = dtype(1) / (dtype(2) + t)
            s = t * m
            w = s * s
            series = dtype(wp.static(series_coeffs[-1]))
            for i in range(wp.static(len(series_coeffs) - 1)):
                series = series * w + dtype(wp.static(series_coeffs[len(series_coeffs) - 2 - i]))
            if wp.static(degree == 1):
                value = dtype(2) * m * series
                scale = value
            else:
                tail = dtype(2) * (m * m * m) * series
                if wp.static(degree == 2):
                    value = t * tail - m
                    scale = wp.abs(t) * tail + m
                else:
                    value = m / dtype(2) + tail
                    scale = value
            for _k in range(wp.static(degree)):
                value = value / c
                scale = scale / c
        else:
            input_ratio = x / c
            log_ratio = dtype(0)
            log_scale = dtype(0)
            if input_ratio >= dtype(wp.static(smallest_normal)) and input_ratio <= dtype(
                wp.static(largest_finite)
            ):
                log_ratio = wp.log(input_ratio)
                log_scale = wp.abs(log_ratio)
            else:
                log_x = wp.log(x)
                log_center = wp.log(c)
                log_ratio = log_x - log_center
                log_scale = wp.abs(log_x) + wp.abs(log_center)
            delta = x - c
            abs_delta = wp.abs(delta)
            inverse_center = dtype(1) / c
            value = log_ratio / delta
            scale = log_scale / abs_delta
            if wp.static(degree >= 2):
                value = (value - inverse_center) / delta
                scale = (scale + inverse_center) / abs_delta
            if wp.static(degree == 3):
                cubic_correction = (inverse_center / delta) * (inverse_center / dtype(2))
                value = value / delta + cubic_correction
                scale = scale / abs_delta + wp.abs(cubic_correction)
        if wp.isnan(value):
            return interval(
                dtype(wp.static(sign_only_bounds[0])), dtype(wp.static(sign_only_bounds[1]))
            )
        if wp.isinf(value):
            if value > dtype(0):
                return interval(dtype(wp.static(overflow_bound)), value)
            return interval(value, dtype(wp.static(overflow_bound)))
        # The absolute guard is the smallest NORMAL value: arithmetic may flush.
        pad = dtype(wp.static(relative_padding)) * scale + dtype(wp.static(absolute_padding))
        return interval(value - pad, value + pad)

    return ratio


@cache
def log_native_coefficients(dtype: type) -> wp.Function:
    """(p0, p1, p2) = native JAX log, its JVP and half its second JVP at c.

    JAX's log JVP is 1/x; its JVP is -1 * integer_pow(x, -2), which XLA lowers
    to 1/(x*x). Halving and negation are exact.
    """
    mul, _, div, _ = native_jax(dtype)

    @wp.func
    def coefficients(c: dtype):
        return wp.log(c), div(dtype(1), c), mul(-div(dtype(1), mul(c, c)), dtype(0.5))

    return coefficients


@cache
def log_enclosure_function(dtype: type, degree: int) -> wp.Function:
    """enclose(c, lo, hi) -> degree struct from ``get_enclosure_types(dtype)``.

    The top coefficient is [ratio(c, hi)[0], ratio(c, lo)[1]] for odd degrees and
    [ratio(c, lo)[0], ratio(c, hi)[1]] for even ones (Theorem 1, Table 1). A
    region with lo <= 0 or c <= 0 makes c NaN, so every output is NaN.
    """
    ratio = log_ratio_function(dtype, degree)
    coefficients = log_native_coefficients(dtype)
    enclosure = get_enclosure_types(dtype)[degree - 1]
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def checked(c: dtype, lo: dtype) -> dtype:
        if lo > dtype(0) and c > dtype(0):
            return c
        return dtype(wp.nan)

    @wp.func
    def top(c: dtype, lo: dtype, hi: dtype) -> interval:
        if wp.static(degree % 2 == 1):
            return interval(ratio(c, hi)[0], ratio(c, lo)[1])
        return interval(ratio(c, lo)[0], ratio(c, hi)[1])

    assemble = enclosure_from(dtype, degree, coefficients, top)

    @wp.func
    def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
        return assemble(checked(c, lo), lo, hi)

    return enclose
