"""Small device functions shared by the scalar primitive enclosures."""

from functools import cache
from typing import Any

import warp as wp


FAST_DIVIDE_F32_BODY = """
    #ifdef __CUDA_ARCH__
    return __fdividef(a, b);
    #else
    return a / b;
    #endif
"""


@wp.func_native(FAST_DIVIDE_F32_BODY)
def fast_divide_f32(a: wp.float32, b: wp.float32) -> wp.float32: ...


@cache
def fused_multiply_add(dtype: type):
    """Round a scalar multiply-add once on CUDA and the host."""
    cuda, host = ("__fmaf_rn", "fmaf") if dtype == wp.float32 else ("__fma_rn", "fma")

    @wp.func_native(f"""
        #ifdef __CUDA_ARCH__
        return {cuda}(a, b, c);
        #else
        return {host}(a, b, c);
        #endif
    """)
    def multiply_add(a: dtype, b: dtype, c: dtype) -> dtype: ...

    return multiply_add


def horner_function(dtype: type, table) -> wp.Function:
    """p(t) = sum_j table[j]*t**j by Horner's rule, coefficients rounded to dtype.

    The table is a Warp vector constant, so its values are part of the
    function's declaration-time identity: distinct tables never share code.
    """
    return _horner_function(dtype, tuple(float(value) for value in table))


@cache
def _horner_function(dtype: type, table: tuple[float, ...]) -> wp.Function:
    n = len(table)
    coefficients = wp.types.vector(length=n, dtype=dtype)(*table)

    @wp.func
    def horner(t: dtype) -> dtype:
        value = dtype(wp.static(coefficients[n - 1]))
        for i in range(wp.static(n - 1)):
            value = value * t + dtype(wp.static(coefficients[n - 2 - i]))
        return value

    return horner


@wp.func
def reflect(x0: Any, x: Any):
    """(c, endpoint, flip): the pair reflected to c <= 0 for odd-symmetric primitives."""
    flip = x0 > type(x0)(0)
    c = x0
    endpoint = x
    if flip:
        c = -x0
        endpoint = -x
    return c, endpoint, flip


@wp.func
def logistic_tail(x: Any):
    """(sigma(-|x|), exp(-|x|)), from the tail so neither side cancels."""
    e = wp.exp(-wp.abs(x))
    return e / (type(x)(1) + e), e


@wp.func
def endpoint_rule(at_lo: Any, at_hi: Any, increasing: bool):
    """Theorem 1: the ratio is monotone in x, so its hull comes from the endpoints.

    at_lo, at_hi bound R(c, lo) and R(c, hi); ``increasing`` is f^(D)'s direction.
    """
    if increasing:
        return wp.vector(at_lo[0], at_hi[1])
    return wp.vector(at_hi[0], at_lo[1])


@cache
def inverse_extent_scale(dtype: type):
    """Exact power-of-two scale for a normal, positive extent.

    Multiplying extents by a common factor preserves weighted score ordering
    in real arithmetic. Power-of-two scaling avoids one division per axis and
    keeps normalized extents below one. Zero signals the caller to divide
    directly when either the input bin or its inverse cannot use a normal
    floating-point exponent. Near score ties the rounding can differ from
    normalization by the exact maximum extent.
    """
    scalar, unsigned, mantissa, bias = (
        ("float", "uint32_t", 23, 127) if dtype == wp.float32 else ("double", "uint64_t", 52, 1023)
    )
    inverse_bias = 2 * bias - 1
    native = f"""
        union {{ {scalar} value; {unsigned} bits; }} bits;
        bits.value = scale;
        unsigned exp = bits.bits >> {mantissa};
        if (!exp || exp >= {inverse_bias}) return 0;
        bits.bits = {unsigned}({inverse_bias} - exp) << {mantissa};
        return bits.value;
    """

    @wp.func_native(native)
    def reciprocal_scale(scale: dtype) -> dtype: ...

    return reciprocal_scale


@cache
def binary_scaling_functions(dtype: type):
    """Binary fraction, exponent, and power-of-two scaling (frexp/ldexp)."""
    suffix = "f" if dtype == wp.float32 else ""

    @wp.func_native(f"""
        int e;
        #ifdef __CUDA_ARCH__
        return frexp{suffix}(x, &e);
        #else
        return __builtin_frexp{suffix}(x, &e);
        #endif
    """)
    def fraction(x: dtype) -> dtype: ...

    @wp.func_native(f"""
        int e;
        #ifdef __CUDA_ARCH__
        frexp{suffix}(x, &e);
        #else
        __builtin_frexp{suffix}(x, &e);
        #endif
        return e;
    """)
    def exponent(x: dtype) -> int: ...

    @wp.func_native(f"""
        #ifdef __CUDA_ARCH__
        return ldexp{suffix}(x, e);
        #else
        return __builtin_ldexp{suffix}(x, e);
        #endif
    """)
    def scale(x: dtype, e: int) -> dtype: ...

    return fraction, exponent, scale
