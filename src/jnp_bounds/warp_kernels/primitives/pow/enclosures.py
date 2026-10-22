"""Pow scalar device functions; numerics mirror ``jax_enclosures.primitives.pow.enclosures``.

Exponent classes, series tables, domains and padding come from
``primitive_constants.pow``, so both backends share one numerical source. Real
branches replace the JAX selects. Fixed coefficients repeat the native JAX JVP
chain of the bound primitive as XLA's GPU code generator emits it after
algebraic simplification (``common.native_jax``):

* sqrt: (s, 0.5*rsqrt(c), ((-(0.5/s)*0.5)*(1/(s*s)))*0.5) with s = sqrt(c);
* rsqrt: q = (r/c)*-0.5 with r = rsqrt(c), (r, q, (q/c + (r*-1)*(1/(c*c)))*-0.25);
* cbrt: f1 = (1/(u*u))*fl(1/3), (u, f1, (f1*((1/(u*(u*u)))*-2))*fl(fl(1/3)/2));
* pow: (P(c, p), P(c, p1)*p, P(c, p2)*fl(p*p1)/2) with p1 = fl(p - 1), p2 = fl(p1 - 1)
  and P(x, e) = 1, x, x*x, x*(x*x) or 1/x for e = 0, 1, 2, 3, -1, else pow(x, e).
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import pow as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax, native_roots
from jnp_bounds.warp_kernels.common.scalar_enclosures import (
    enclosure_from,
    numpy_dtype,
)
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map


def _plan(dtype: type, degree: int, exponent: float, native: str) -> source.PowPlan:
    return source.plan(exponent, native, degree, numpy_dtype(dtype))


@cache
def _padded_function(dtype: type) -> wp.Function:
    """[value - pad, value + pad], or [-inf, inf] where either is not finite."""
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def padded(value: dtype, pad: dtype) -> interval:
        if wp.isfinite(value) and wp.isfinite(pad):
            return interval(value - pad, value + pad)
        return interval(dtype(-wp.inf), dtype(wp.inf))

    return padded


def _root_ratio(dtype: type, plan: source.PowPlan) -> wp.Function:
    """Cancellation-free quotients, as ``enclosures._root_ratio``."""
    sqrt, _, cbrt, _ = native_roots(dtype)
    padded = _padded_function(dtype)
    interval = dtype_to_vec2_map[dtype]
    info = np.finfo(numpy_dtype(dtype))
    k, tiny = float(source._K_ROOT * info.eps), float(8 * info.tiny)
    kind, d = plan.kind, plan.degree

    if kind == "reciprocal":

        @wp.func
        def quotient(c: dtype, x: dtype) -> dtype:
            b = dtype(1) / c
            a = dtype(1) / x
            if wp.static(d == 1):
                return -a * b
            if wp.static(d == 2):
                return b * b * a
            return -(b * b) * b * a

    elif kind == "cbrt":

        @wp.func
        def quotient(c: dtype, x: dtype) -> dtype:
            u = cbrt(x)
            v = cbrt(c)
            r = dtype(1) / (u * (u + v) + v * v)
            b = dtype(1) / v
            if wp.static(d == 1):
                return r
            if wp.static(d == 2):
                return -((u + dtype(2) * v) * r) * (r * b * b) / dtype(3)
            numerator = ((u + dtype(3) * v) * u + dtype(6) * (v * v)) * u + dtype(5) * (v * v) * v
            return (numerator * r) * (r * b) * (r * b) * (b * b * b) / dtype(9)

    elif kind == "sqrt":

        @wp.func
        def quotient(c: dtype, x: dtype) -> dtype:
            u = sqrt(x)
            v = sqrt(c)
            r = dtype(1) / (u + v)
            b = dtype(1) / v
            if wp.static(d == 1):
                return r
            if wp.static(d == 2):
                return -(r * (r * b)) / dtype(2)
            return ((u + dtype(3) * v) * r) * (r * b) * (r * b) * b / dtype(8)

    else:  # rsqrt

        @wp.func
        def quotient(c: dtype, x: dtype) -> dtype:
            u = sqrt(x)
            v = sqrt(c)
            r = dtype(1) / (u + v)
            b = dtype(1) / v
            g = (dtype(1) / u * b) * r
            if wp.static(d == 1):
                return -g
            if wp.static(d == 2):
                return ((u + dtype(2) * v) * r) * g * (b * b) / dtype(2)
            numerator = (dtype(3) * u + dtype(9) * v) * u + dtype(8) * (v * v)
            return -(numerator * r * r) * g * ((b * b) * (b * b)) / dtype(8)

    @wp.func
    def ratio(c: dtype, x: dtype) -> interval:
        value = quotient(c, x)
        return padded(value, dtype(wp.static(k)) * wp.abs(value) + dtype(wp.static(tiny)))

    return ratio


def _polynomial_ratio(dtype: type, plan: source.PowPlan) -> wp.Function:
    """sum_j binom(n, d + j) c**(n-d-j) z**j, as ``enclosures._polynomial_ratio``."""
    padded = _padded_function(dtype)
    interval = dtype_to_vec2_map[dtype]
    info = np.finfo(numpy_dtype(dtype))
    count = len(plan.series)
    # Include the whole table in Warp's declaration-time function identity.
    # A Python tuple indexed by the unrolled loop is only resolved later;
    # tables with the same length/last entry could otherwise share a function.
    series = wp.types.vector(length=count, dtype=dtype)(*plan.series)
    k, tiny = float(source._K_SERIES * count * info.eps), float(8 * info.tiny)

    @wp.func
    def ratio(c: dtype, x: dtype) -> interval:
        z = x - c
        center_power = dtype(1)
        value = dtype(wp.static(series[-1]))
        scale = wp.abs(value)
        for i in range(wp.static(count - 1)):
            center_power = center_power * c
            coefficient = dtype(wp.static(series[count - 2 - i])) * center_power
            value = value * z + coefficient
            scale = scale * wp.abs(z) + wp.abs(coefficient)
        return padded(value, dtype(wp.static(k)) * scale + dtype(wp.static(tiny)))

    return ratio


def _general_ratio(dtype: type, plan: source.PowPlan) -> wp.Function:
    """Series near the center, expm1(p*log(x/c)) away, as ``enclosures._general_ratio``."""
    _, expm1 = transcendentals(dtype)
    _, _, _, power = native_roots(dtype)
    padded = _padded_function(dtype)
    interval = dtype_to_vec2_map[dtype]
    info = np.finfo(numpy_dtype(dtype))
    eps, tiny = float(info.eps), float(8 * info.tiny)
    p, d = plan.exponent, plan.degree
    series, weights, lower = plan.series, plan.weights, plan.lower
    count = len(series)
    # Away from the center, (1 + 2d + i)*|binom(p, i)| weights the term t**i.
    lower_weights = [(2 + 2 * d + i) * abs(coefficient) for i, coefficient in enumerate(lower)]

    @wp.func
    def ratio(c: dtype, x: dtype) -> interval:
        t = (x - c) / c
        factor = dtype(0)
        pad = dtype(0)
        if wp.abs(t) <= dtype(wp.static(plan.t_series)):
            abs_t = wp.abs(t)
            factor = dtype(wp.static(series[-1]))
            weight = dtype(wp.static(weights[-1]))
            for i in range(wp.static(count - 1)):
                factor = factor * t + dtype(wp.static(series[count - 2 - i]))
                weight = weight * abs_t + dtype(wp.static(weights[count - 2 - i]))
            pad = dtype(wp.static(source._K_SERIES * eps)) * weight + dtype(wp.static(plan.tail))
        else:
            log_ratio = wp.log(x / c)
            expm1_value = expm1(dtype(wp.static(p)) * log_ratio)
            factor = expm1_value
            magnitude = dtype(wp.static(1 + 2 * d)) * wp.abs(expm1_value)
            term = dtype(1)
            for i in range(wp.static(d - 1)):
                term = term * t
                factor = factor - dtype(wp.static(lower[i])) * term
                magnitude = magnitude + dtype(wp.static(lower_weights[i])) * wp.abs(term)
            magnitude = magnitude + (expm1_value + dtype(1)) * dtype(wp.static(abs(p))) * (
                dtype(1) + dtype(2) * wp.abs(log_ratio)
            )
            pad = dtype(wp.static(source._K_AWAY * eps)) * magnitude
            for _ in range(wp.static(d)):
                factor = factor / t
                pad = pad / wp.abs(t)
        scale = power(c, dtype(wp.static(p - d)))
        value = scale * factor
        pad = (
            wp.abs(scale) * pad
            + dtype(wp.static(source._K_SCALE * eps)) * wp.abs(value)
            + dtype(wp.static(tiny))
        )
        return padded(value, pad)

    return ratio


@cache
def pow_ratio_function(dtype: type, degree: int, *, exponent: float, native: str) -> wp.Function:
    """ratio(c, x) -> vec2: outward bound for the degree-d remainder ratio, [-inf, inf]
    where it is not finite. Same classes, constants and padding as the JAX helper."""
    plan = _plan(dtype, degree, exponent, native)
    interval = dtype_to_vec2_map[dtype]
    if plan.kind == "constant":
        top = plan.top

        @wp.func
        def ratio(c: dtype, x: dtype) -> interval:
            return interval(dtype(wp.static(top)), dtype(wp.static(top)))

        return ratio
    if plan.kind == "polynomial":
        return _polynomial_ratio(dtype, plan)
    if plan.kind == "general":
        return _general_ratio(dtype, plan)
    return _root_ratio(dtype, plan)


def _domain_function(dtype: type, domain: str) -> wp.Function:
    """valid(c, lo, hi): the plan's domain contract on the hull of the region and c,
    as ``enclosures.valid_region``."""

    @wp.func
    def valid(c: dtype, region_lo: dtype, region_hi: dtype) -> bool:
        if not (wp.isfinite(c) and wp.isfinite(region_lo) and wp.isfinite(region_hi)):
            return False
        lo = wp.min(region_lo, c)
        hi = wp.max(region_hi, c)
        if wp.static(domain == "all"):
            return True
        if wp.static(domain == "nonnegative_or_nonpositive"):
            return lo >= dtype(0) or hi <= dtype(0)
        if wp.static(domain == "sign_consistent"):
            return lo > dtype(0) or hi < dtype(0)
        if wp.static(domain == "sqrt"):
            return lo >= dtype(0) and c > dtype(0)
        return lo > dtype(0)

    return valid


def _top_function(dtype: type, plan: source.PowPlan, ratio: wp.Function) -> wp.Function:
    """Theorem 1 endpoints in the order of f^(d+1)'s sign; NaN for invalid lanes."""
    valid = _domain_function(dtype, plan.domain)
    interval = dtype_to_vec2_map[dtype]
    increasing = plan.increasing
    flips_on_negative = (
        plan.negative_increasing is not None and plan.negative_increasing != increasing
    )

    @wp.func
    def top(c: dtype, lo: dtype, hi: dtype) -> interval:
        if not valid(c, lo, hi):
            return interval(dtype(wp.nan), dtype(wp.nan))
        at_lo = ratio(c, lo)
        at_hi = ratio(c, hi)
        is_increasing = wp.static(increasing)
        # x**(p - d - 1) has an odd power on x < 0: the order reverses there.
        if wp.static(flips_on_negative) and wp.max(hi, c) <= dtype(0) and wp.min(lo, c) < dtype(0):
            is_increasing = not is_increasing
        if is_increasing:
            return interval(at_lo[0], at_hi[1])
        return interval(at_hi[0], at_lo[1])

    return top


def _native_power(dtype: type, e: float) -> wp.Function:
    """P(x, e): XLA's simplified lax.pow with a literal exponent."""
    mul, _, div, _ = native_jax(dtype)
    _, _, _, power = native_roots(dtype)

    @wp.func
    def native_power(x: dtype) -> dtype:
        if wp.static(e == 0):
            return dtype(1)
        if wp.static(e == 1):
            return x
        if wp.static(e == 2):
            return mul(x, x)
        if wp.static(e == 3):
            return mul(x, mul(x, x))
        if wp.static(e == -1):
            return div(dtype(1), x)
        return power(x, dtype(wp.static(e)))

    return native_power


@cache
def pow_native_coefficients(dtype: type, exponent: float, native: str) -> wp.Function:
    """(p0, p1, p2): native JAX f, its JVP and half its second JVP at c (module docstring)."""
    mul, add, div, _ = native_jax(dtype)
    sqrt, rsqrt, cbrt, _ = native_roots(dtype)
    numpy = numpy_dtype(dtype).type

    if native == "sqrt":

        @wp.func
        def coefficients(c: dtype):
            s = sqrt(c)
            half = dtype(0.5)
            p2 = mul(mul(mul(-div(half, s), half), div(dtype(1), mul(s, s))), half)
            return s, mul(half, rsqrt(c)), p2

    elif native == "rsqrt":

        @wp.func
        def coefficients(c: dtype):
            r = rsqrt(c)
            q = mul(div(r, c), dtype(-0.5))
            p2 = mul(add(div(q, c), mul(mul(r, dtype(-1)), div(dtype(1), mul(c, c)))), dtype(-0.25))
            return r, q, p2

    elif native == "cbrt":
        third = float(numpy(1 / 3))
        sixth = float(numpy(third) * numpy(0.5))

        @wp.func
        def coefficients(c: dtype):
            u = cbrt(c)
            uu = mul(u, u)
            p1 = mul(div(dtype(1), uu), dtype(wp.static(third)))
            p2 = mul(mul(p1, mul(div(dtype(1), mul(u, uu)), dtype(-2))), dtype(wp.static(sixth)))
            return u, p1, p2

    else:
        p = numpy(exponent)
        p1 = p - numpy(1)
        p2 = p1 - numpy(1)
        k1, k2 = float(p), float((p * p1) * numpy(0.5))
        power0 = _native_power(dtype, float(p))
        power1 = _native_power(dtype, float(p1))
        power2 = _native_power(dtype, float(p2))

        @wp.func
        def coefficients(c: dtype):
            return (
                power0(c),
                mul(power1(c), dtype(wp.static(k1))),
                mul(power2(c), dtype(wp.static(k2))),
            )

    return coefficients


@cache
def pow_enclosure_function(
    dtype: type, degree: int, *, exponent: float, native: str
) -> wp.Function:
    """enclose(c, lo, hi) -> degree struct from ``get_enclosure_types(dtype)``."""
    plan = _plan(dtype, degree, exponent, native)
    ratio = pow_ratio_function(dtype, degree, exponent=exponent, native=native)
    top = _top_function(dtype, plan, ratio)
    coefficients = pow_native_coefficients(dtype, plan.exponent, plan.native)
    return enclosure_from(dtype, degree, coefficients, top)
