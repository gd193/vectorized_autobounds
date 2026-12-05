"""Small device functions shared by the scalar primitive enclosures.

Each is the exact expression the primitives wrote inline, so using it changes
no rounding: Warp inlines device functions and the arithmetic is unchanged.
"""

from functools import cache
from typing import Any

import warp as wp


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


@wp.func_native("""
    // Clip geometry uses binary64 products of binary32 inputs. The
    // nonzero input and the reciprocal scale are normal doubles.
    #ifdef __CUDA_ARCH__
    const auto exponent = (__double_as_longlong(value) >> 52) & 2047;
    const double scale = __longlong_as_double((2045LL - exponent) << 52);
    const float reciprocal = __frcp_rn(static_cast<float>(value * scale));
    #else
    int exponent;
    frexp(value, &exponent);
    const double scale = ldexp(1.0, -exponent);
    const float reciprocal = 1.0f / static_cast<float>(value * scale);
    #endif
    return static_cast<double>(reciprocal) * scale;
""")
def reciprocal_f32_scaled(value: wp.float64) -> wp.float64: ...


@wp.func_native("""
    // Keep the exponent of the wide discriminant outside the binary32
    // square root. Nonzero discriminants are normal in binary64.
    if (value == 0.0) return 0.0;
    #ifdef __CUDA_ARCH__
    const auto exponent = (__double_as_longlong(value) >> 52) & 2047;
    const auto half = (exponent - 1023LL) >> 1;
    const double scale = __longlong_as_double((1023LL - 2 * half) << 52);
    const double restore = __longlong_as_double((1023LL + half) << 52);
    const float root = __fsqrt_rn(static_cast<float>(value * scale));
    #else
    int exponent;
    frexp(value, &exponent);
    const int half = (exponent - 1) >> 1;
    const double scale = ldexp(1.0, -2 * half);
    const double restore = ldexp(1.0, half);
    const float root = sqrtf(static_cast<float>(value * scale));
    #endif
    return static_cast<double>(root) * restore;
""")
def sqrt_f32_scaled(value: wp.float64) -> wp.float64: ...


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
