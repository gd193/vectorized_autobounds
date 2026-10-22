"""Exact-GELU scalar device functions; numerics mirror ``jax_enclosures.primitives.gelu.enclosures``.

R_gelu,d(x0, x) = x0*R_Phi,d(x0, x) + R_Phi,d-1(x0, x), with the Gaussian-CDF
ratios from the same reflected series/direct split, error propagation and
budgets (``primitive_constants.gelu``). Real branches replace the JAX selects.
Tails use XLA's erfc, reproduced by ``native_erfc``, so the error budgets
measured for jax.lax.erfc apply. Fixed coefficients repeat the native JAX JVP
chain of 0.5*x*erfc(-x*sqrt(1/2)) as XLA's GPU code generator simplifies it.
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import gelu as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.scalar_enclosures import (
    enclosure_from,
    numpy_dtype,
    slope_extrema_function,
    turning_point_range_function,
)
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map

# XLA's erfc decomposition (ErfcImpl32/ErfcImpl64), read from its optimized GPU
# HLO: Horner chains as separate products and sums, 1/|y| and 1/y**2 as float32
# divisions, an exp(-y**2) underflow cut, and erfc(y) = 2 - erfc(-y) for y < 0.
# These are XLA implementation details; the shared fixed-coefficient test
# compares the result with native JAX.
_ERFC_F32 = """
    #ifdef __CUDA_ARCH__
    #define NJ_MUL(a, b) __fmul_rn(a, b)
    #define NJ_ADD(a, b) __fadd_rn(a, b)
    #define NJ_DIV(a, b) __fdividef(a, b)
    #else
    #define NJ_MUL(a, b) ((a) * (b))
    #define NJ_ADD(a, b) ((a) + (b))
    #define NJ_DIV(a, b) ((a) / (b))
    #endif
    float a = fabsf(y);
    float x2 = NJ_MUL(y, y);
    float p = NJ_ADD(NJ_MUL(x2, 7.85386146e-05f), -0.000801019371f);
    p = NJ_ADD(NJ_MUL(p, x2), 0.00518832775f);
    p = NJ_ADD(NJ_MUL(p, x2), -0.0268538129f);
    p = NJ_ADD(NJ_MUL(p, x2), 0.112835854f);
    p = NJ_ADD(NJ_MUL(p, x2), -0.37612626f);
    p = NJ_ADD(NJ_MUL(p, x2), 1.12837911f);
    float small = NJ_ADD(1.0f, -NJ_MUL(y, p));
    float n = -x2;
    float ea = NJ_MUL(expf(n), NJ_DIV(1.0f, a));
    float q = NJ_DIV(1.0f, x2);
    float r;
    if (a < 2.0f) {
        r = NJ_ADD(NJ_MUL(q, 0.0232682f), -0.138703942f);
        r = NJ_ADD(NJ_MUL(r, q), 0.368742466f);
        r = NJ_ADD(NJ_MUL(r, q), -0.582473278f);
        r = NJ_ADD(NJ_MUL(r, q), 0.621000469f);
        r = NJ_ADD(NJ_MUL(r, q), -0.494451523f);
        r = NJ_ADD(NJ_MUL(r, q), 0.340488f);
        r = NJ_ADD(NJ_MUL(r, q), -0.274112701f);
        r = NJ_ADD(NJ_MUL(r, q), 0.563825965f);
    } else {
        r = NJ_ADD(NJ_MUL(q, -10.477664f), 12.9772f);
        r = NJ_ADD(NJ_MUL(r, q), -7.49551868f);
        r = NJ_ADD(NJ_MUL(r, q), 2.92101908f);
        r = NJ_ADD(NJ_MUL(r, q), -1.01526523f);
        r = NJ_ADD(NJ_MUL(r, q), 0.42184633f);
        r = NJ_ADD(NJ_MUL(r, q), -0.282076746f);
        r = NJ_ADD(NJ_MUL(r, q), 0.564189494f);
    }
    r = NJ_MUL(ea, r);
    r = n < -88.7228394f ? 0.0f : r;
    r = y < 0.0f ? NJ_ADD(2.0f, -r) : r;
    #undef NJ_MUL
    #undef NJ_ADD
    #undef NJ_DIV
    return a < 1.0f ? small : r;
"""

_ERFC_F64 = """
    #ifdef __CUDA_ARCH__
    #define NJ_MUL(a, b) __dmul_rn(a, b)
    #define NJ_ADD(a, b) __dadd_rn(a, b)
    #else
    #define NJ_MUL(a, b) ((a) * (b))
    #define NJ_ADD(a, b) ((a) + (b))
    #endif
    double a = fabs(y);
    double x2 = NJ_MUL(y, y);
    double p = NJ_ADD(NJ_MUL(x2, 9.6049737398705162), 90.026019720384269);
    p = NJ_ADD(NJ_MUL(p, x2), 2232.0053459468431);
    p = NJ_ADD(NJ_MUL(p, x2), 7003.3251411280507);
    p = NJ_ADD(NJ_MUL(p, x2), 55592.301301039493);
    double d = NJ_MUL(NJ_ADD(x2, 33.561714164750313), x2);
    d = NJ_MUL(NJ_ADD(d, 521.35794978015269), x2);
    d = NJ_MUL(NJ_ADD(d, 4594.3238297098014), x2);
    d = NJ_MUL(NJ_ADD(d, 22629.000061389095), x2);
    d = NJ_ADD(d, 49267.394260863592);
    double small = NJ_ADD(1.0, -(NJ_MUL(y, p) / d));
    double n = -x2;
    double e = exp(n);
    double r;
    if (a < 8.0) {
        double u = NJ_ADD(NJ_MUL(a, 2.4619698147353052e-10), 0.56418956483106886);
        u = NJ_ADD(NJ_MUL(u, a), 7.4632105644226989);
        u = NJ_ADD(NJ_MUL(u, a), 48.637197098568137);
        u = NJ_ADD(NJ_MUL(u, a), 196.5208329560771);
        u = NJ_ADD(NJ_MUL(u, a), 526.44519499547732);
        u = NJ_ADD(NJ_MUL(u, a), 934.52852717195765);
        u = NJ_ADD(NJ_MUL(u, a), 1027.5518868951572);
        u = NJ_ADD(NJ_MUL(u, a), 557.53533536939938);
        double v = NJ_MUL(NJ_ADD(a, 13.228195115474499), a);
        v = NJ_MUL(NJ_ADD(v, 86.707214088598974), a);
        v = NJ_MUL(NJ_ADD(v, 354.93777888781989), a);
        v = NJ_MUL(NJ_ADD(v, 975.70850174320549), a);
        v = NJ_MUL(NJ_ADD(v, 1823.9091668790973), a);
        v = NJ_MUL(NJ_ADD(v, 2246.3376081871097), a);
        v = NJ_MUL(NJ_ADD(v, 1656.6630919416134), a);
        v = NJ_ADD(v, 557.53534081772773);
        r = NJ_MUL(e, u) / v;
    } else {
        double u = NJ_ADD(NJ_MUL(a, 0.56418958354775506), 1.275366707599781);
        u = NJ_ADD(NJ_MUL(u, a), 5.0190504225118051);
        u = NJ_ADD(NJ_MUL(u, a), 6.160210979930536);
        u = NJ_ADD(NJ_MUL(u, a), 7.4097426995044895);
        u = NJ_ADD(NJ_MUL(u, a), 2.9788666537210022);
        double v = NJ_MUL(NJ_ADD(a, 2.2605286322011726), a);
        v = NJ_MUL(NJ_ADD(v, 9.3960352493800148), a);
        v = NJ_MUL(NJ_ADD(v, 12.048953980809666), a);
        v = NJ_MUL(NJ_ADD(v, 17.081445074756591), a);
        v = NJ_MUL(NJ_ADD(v, 9.6089680906328585), a);
        v = NJ_ADD(v, 3.3690764510008151);
        r = NJ_MUL(e, u) / v;
    }
    r = n < -709.782712893384 ? 0.0 : r;
    r = y < 0.0 ? NJ_ADD(2.0, -r) : r;
    #undef NJ_MUL
    #undef NJ_ADD
    return a < 1.0 ? small : r;
"""


@cache
def native_erfc(dtype: type) -> wp.Function:
    """erfc(y) as native JAX computes it on the GPU (XLA's decomposition)."""
    if dtype == wp.float32:

        @wp.func_native(_ERFC_F32)
        def erfc(y: wp.float32) -> wp.float32: ...

        return erfc
    if dtype != wp.float64:
        raise ValueError("Native erfc requires float32/float64")

    @wp.func_native(_ERFC_F64)
    def erfc64(y: wp.float64) -> wp.float64: ...

    return erfc64


@cache
def _tail_function(dtype: type) -> wp.Function:
    """(Phi(-|y|), absolute error bound), as the JAX _tail."""
    erfc = native_erfc(dtype)
    mul, _, _, _ = native_jax(dtype)
    info = np.finfo(numpy_dtype(dtype))
    eps, guard = float(info.eps), float(8 * info.tiny)
    half = float(numpy_dtype(dtype).type(np.sqrt(0.5)))

    @wp.func
    def tail(y: dtype):
        a = wp.abs(y)
        q = erfc(mul(a, dtype(half))) / dtype(2)
        m = wp.min(a, dtype(source._GELU_CLAMP))
        k = dtype(source._K_GELU_ERFC) + dtype(source._K_GELU_ERFC_ARG) * m * m
        return q, k * dtype(eps) * q + dtype(guard)

    return tail


@cache
def gelu_ratio_function(dtype: type, degree: int = 2) -> wp.Function:
    """ratio(c, x) -> vec2: outward bound for the degree-d GELU remainder ratio."""
    if degree not in (1, 2, 3):
        raise ValueError("Warp gelu ratios support degrees 1, 2, 3")
    tail = _tail_function(dtype)
    info = np.finfo(numpy_dtype(dtype))
    eps, guard = float(info.eps), float(8 * info.tiny)
    terms = source._GELU_SERIES_TERMS_F32 if dtype == wp.float32 else source._GELU_SERIES_TERMS_F64
    inv_sqrt_2pi = float(1 / np.sqrt(2 * np.pi))
    previous_degree_scale = 1 / max(degree - 1, 1)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def ratio(x0: dtype, x: dtype) -> interval:
        flip = x0 > dtype(0)
        c = x0
        endpoint = x
        if flip:
            c = -x0
            endpoint = -x
        t = endpoint - c
        m = wp.min(-c, dtype(source._GELU_CLAMP))
        density = wp.exp(-(m * m) / dtype(2)) * dtype(inv_sqrt_2pi)
        density_error = (dtype(source._K_GELU_DENSITY) + m * m) * dtype(eps) * density + dtype(
            guard
        )
        top = dtype(0)
        top_error = dtype(0)
        below = dtype(0)
        below_error = dtype(0)
        if wp.abs(t) * wp.max(m, dtype(1)) <= dtype(source._GELU_T_SERIES):
            # Gaussian-density coefficients b and their magnitude bounds u.
            # Advance to b_(d-1), then accumulate the degree-d ratio forward.
            b = dtype(1)
            b_prev = dtype(0)
            u = dtype(1)
            u_prev = dtype(0)
            for k in range(1, wp.static(degree)):
                b_next = (m * b - b_prev) * (dtype(1) / dtype(k))
                u_next = (m * u + u_prev) * (dtype(1) / dtype(k))
                b_prev = b
                u_prev = u
                b = b_next
                u = u_next
            series_value = b * dtype(wp.static(1.0 / degree))
            series_scale = u * dtype(wp.static(1.0 / degree))
            first_value = b_prev * dtype(wp.static(previous_degree_scale))
            first_scale = u_prev * dtype(wp.static(previous_degree_scale))
            power = dtype(1)
            absolute_power = dtype(1)
            for k in range(wp.static(degree), wp.static(terms)):
                b_next = (m * b - b_prev) * (dtype(1) / dtype(k))
                u_next = (m * u + u_prev) * (dtype(1) / dtype(k))
                b_prev = b
                u_prev = u
                b = b_next
                u = u_next
                power = power * t
                absolute_power = absolute_power * wp.abs(t)
                series_value = series_value + b * (dtype(1) / dtype(k + 1)) * power
                series_scale = series_scale + u * (dtype(1) / dtype(k + 1)) * absolute_power
            series_error_scale = (
                density_error + dtype(wp.static(source._K_GELU_SERIES * eps)) * density
            )
            top = density * series_value
            top_error = series_error_scale * series_scale
            if wp.static(degree > 1):
                below = density * (first_value + t * series_value)
                below_error = series_error_scale * (first_scale + wp.abs(t) * series_scale)
        else:
            qx, ex = tail(endpoint)
            qc, ec = tail(c)
            difference = qx - qc
            error = ex + ec + dtype(eps) * wp.abs(difference)
            if endpoint > dtype(0):
                difference = (dtype(1) - qx) - qc
                error = ex + ec + dtype(eps) * (wp.abs(difference) + dtype(1))
            # Separate divisions avoid overflowing t**d.
            span = wp.abs(t)
            direct_value = difference / t
            direct_error = error / span + dtype(eps) * wp.abs(direct_value)
            # Retain the previous order for R_Phi,d-1 in the GELU identity.
            previous_value = dtype(0)
            previous_error = dtype(0)
            if wp.static(degree >= 2):
                previous_value = direct_value
                previous_error = direct_error
                direct_value = (previous_value - density) / t
                direct_error = (
                    previous_error + density_error + dtype(eps) * (wp.abs(previous_value) + density)
                ) / span
                direct_error = direct_error + dtype(eps) * wp.abs(direct_value)
            if wp.static(degree == 3):
                correction = c * density / dtype(2)
                correction_error = m * density_error / dtype(2) + dtype(eps) * wp.abs(correction)
                previous_value = direct_value
                previous_error = direct_error
                direct_value = (previous_value + correction) / t
                direct_error = (
                    previous_error
                    + correction_error
                    + dtype(eps) * (wp.abs(previous_value) + wp.abs(correction))
                ) / span
                direct_error = direct_error + dtype(eps) * wp.abs(direct_value)
            top = direct_value
            top_error = dtype(source._K_GELU_DIRECT) * direct_error
            below = previous_value
            below_error = dtype(source._K_GELU_DIRECT) * previous_error
        # R_Phi,k(-x0, -x) = (-1)**(k+1)*R_Phi,k(x0, x): even orders change sign.
        if flip:
            if wp.static(degree % 2 == 0):
                top = -top
            else:
                below = -below
        if wp.static(degree == 1):
            # R_Phi,0 = Phi(x), unreflected, from the tail on x's side.
            q, error = tail(x)
            below = q
            below_error = error
            if x > dtype(0):
                below = dtype(1) - q
                below_error = error + dtype(eps) * below
        scaled_top = x0 * top
        value = scaled_top + below
        pad = (
            wp.abs(x0) * top_error
            + below_error
            + dtype(wp.static(source._K_GELU_COMBINE * eps)) * (wp.abs(scaled_top) + wp.abs(below))
            + dtype(guard)
        )
        return interval(value - pad, value + pad)

    return ratio


@cache
def gelu_coefficient_function(dtype: type, degree: int) -> wp.Function:
    """top(c, lower, upper) -> vec2: the JAX gelu*_coefficient_bounds rule."""
    ratio = gelu_ratio_function(dtype, degree)
    if degree == 1:
        return slope_extrema_function(
            dtype,
            ratio,
            source._GELU_A,
            source._GELU_SLOPE_PEAK,
            source._GELU_SLOPE_TROUGH,
        )
    if degree == 2:
        # The window edge 2 is exact in both dtypes, so the closed window is used.
        return turning_point_range_function(
            dtype,
            ratio,
            (
                (-source._GELU_B, source._GELU_HESSIAN_TROUGH),
                (0.0, source._GELU_HESSIAN_PEAK),
                (source._GELU_B, source._GELU_HESSIAN_TROUGH),
            ),
            symmetric_window=source._GELU_B,
        )
    if degree != 3:
        raise ValueError("Warp gelu enclosures support degrees 1, 2, 3")
    return turning_point_range_function(
        dtype,
        ratio,
        (
            (-source._GELU_C2, -source._GELU_CUBIC_C2),
            (-source._GELU_C1, source._GELU_CUBIC_C1),
            (source._GELU_C1, -source._GELU_CUBIC_C1),
            (source._GELU_C2, source._GELU_CUBIC_C2),
        ),
    )


@cache
def gelu_native_coefficients(dtype: type) -> wp.Function:
    """(p0, p1, p2) = native JAX exact gelu, its JVP and half its second JVP at c.

    jax.nn.gelu(approximate=False) is h*erfc(y) with h = 0.5*c, y = -c*s and
    s = sqrt(1/2) rounded; erfc's JVP is -2/sqrt(pi)*exp(-y**2). XLA folds the
    constant chain: with e = exp(-y*y), p1 = 0.5*erfc + h*(e*k1) and
    2*p2 = g + (g + h*((-(-c*k3))*e*k1)) with g = e*k2, where k1 = 2*s/sqrt(pi),
    k2 = s*k1 and k3 = -2*s*s, each rounded as the optimized HLO prints them.
    """
    mul, add, _, _ = native_jax(dtype)
    erfc = native_erfc(dtype)
    if dtype == wp.float32:
        s, k1, k2, k3 = 0.707106769, 0.797884583, 0.398942292, -0.99999994
    else:
        s, k1, k2, k3 = (
            0.70710678118654757,
            0.79788456080286541,
            0.3989422804014327,
            -1.0000000000000002,
        )

    @wp.func
    def coefficients(c: dtype):
        n = -c
        y = mul(n, dtype(s))
        h = mul(c, dtype(0.5))
        value = erfc(y)
        e = wp.exp(-mul(y, y))
        p1 = add(mul(value, dtype(0.5)), mul(h, mul(e, dtype(k1))))
        g = mul(e, dtype(k2))
        inner = mul(h, mul(mul(-mul(n, dtype(k3)), e), dtype(k1)))
        return mul(h, value), p1, mul(add(g, add(g, inner)), dtype(0.5))

    return coefficients


@cache
def gelu_enclosure_function(dtype: type, degree: int) -> wp.Function:
    """enclose(c, lo, hi) -> degree struct from ``get_enclosure_types(dtype)``."""
    top = gelu_coefficient_function(dtype, degree)
    return enclosure_from(dtype, degree, gelu_native_coefficients(dtype), top)
