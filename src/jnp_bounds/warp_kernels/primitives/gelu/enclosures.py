"""Exact-GELU scalar device functions; numerics mirror ``jax_enclosures.primitives.gelu.enclosures``.

R_gelu,d(x0, x) = x0*R_Phi,d(x0, x) + R_Phi,d-1(x0, x), with the Gaussian-CDF
ratios from the same reflected series/direct split, error propagation and
budgets (``primitive_constants.gelu``). Real branches replace the JAX selects.
Tails use XLA's erfc, reproduced by ``native_erfc``, so the error budgets
measured for jax.lax.erfc apply. Fixed coefficients repeat the native JAX JVP
chain of 0.5*x*erfc(-x*sqrt(1/2)) as XLA's GPU code generator simplifies it.
See ``common.primitive`` for ``Real``, ``Interval`` and the bound names.
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import gelu as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.primitive import (
    EPS,
    GUARD,
    D,
    Interval,
    Real,
    WarpPrimitive,
    bound_in_setup,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import (
    numpy_dtype,
    slope_extrema_function,
    turning_point_range_function,
)
from jnp_bounds.warp_kernels.common.scalar_math import reflect
from jnp_bounds.warp_kernels.protocols import as_warp_dtype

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
// Keep the XLA polynomial temporaries local across the three image/prefix calls.
struct NativeErfc {
  static WP_NOINLINE float eval(float y) {
    float a = fabsf(y);
    float x2 = NJ_MUL(y, y);
    if (a < 1.f) {
      float p = NJ_ADD(NJ_MUL(x2, 7.85386146e-05f), -0.000801019371f);
      p = NJ_ADD(NJ_MUL(p, x2), 0.00518832775f);
      p = NJ_ADD(NJ_MUL(p, x2), -0.0268538129f);
      p = NJ_ADD(NJ_MUL(p, x2), 0.112835854f);
      p = NJ_ADD(NJ_MUL(p, x2), -0.37612626f);
      p = NJ_ADD(NJ_MUL(p, x2), 1.12837911f);
      return NJ_ADD(1.0f, -NJ_MUL(y, p));
    }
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
    return r;
  }
};
return NativeErfc::eval(y);
    #undef NJ_MUL
    #undef NJ_ADD
    #undef NJ_DIV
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


TERMS = bound_in_setup("TERMS")
HALF_SQRT = bound_in_setup("HALF_SQRT")
NATIVE = bound_in_setup("NATIVE")
TOP = bound_in_setup("TOP")
erfc = bound_in_setup("erfc")
native_mul = bound_in_setup("native_mul")
native_add = bound_in_setup("native_add")

_INV_SQRT_2PI = float(1 / np.sqrt(2 * np.pi))


def tail(y: Real):
    """(Phi(-|y|), absolute error bound), as the JAX _tail."""
    a = wp.abs(y)
    q = erfc(native_mul(a, Real(HALF_SQRT))) / Real(2)
    m = wp.min(a, Real(source._GELU_CLAMP))
    # Products round separately (no FMA contraction), as when the budget was measured.
    k = Real(source._K_GELU_ERFC) + native_mul(native_mul(Real(source._K_GELU_ERFC_ARG), m), m)
    return q, native_mul(native_mul(k, Real(EPS)), q) + Real(GUARD)


def ratio(x0: Real, x: Real) -> Interval:
    """Outward bound for the degree-D GELU remainder ratio (JAX ``_gelu_ratio``)."""
    c, endpoint, flip = reflect(x0, x)
    t = endpoint - c
    m = wp.min(-c, Real(source._GELU_CLAMP))
    density = wp.exp(-(m * m) / Real(2)) * Real(_INV_SQRT_2PI)
    density_error = (Real(source._K_GELU_DENSITY) + m * m) * Real(EPS) * density + Real(
        wp.static(GUARD)
    )
    top = Real(0)
    top_error = Real(0)
    below = Real(0)
    below_error = Real(0)
    if wp.abs(t) * wp.max(m, Real(1)) <= Real(source._GELU_T_SERIES):
        # Gaussian-density coefficients b and their magnitude bounds u.
        # Advance to b_(D-1), then accumulate the degree-D ratio forward.
        b = Real(1)
        b_prev = Real(0)
        u = Real(1)
        u_prev = Real(0)
        for k in range(1, wp.static(D)):
            b_next = (m * b - b_prev) * (Real(1) / Real(k))
            u_next = (m * u + u_prev) * (Real(1) / Real(k))
            b_prev = b
            u_prev = u
            b = b_next
            u = u_next
        series_value = b * Real(wp.static(1.0 / D))
        series_scale = u * Real(wp.static(1.0 / D))
        first_value = b_prev * Real(wp.static(1 / max(D - 1, 1)))
        first_scale = u_prev * Real(wp.static(1 / max(D - 1, 1)))
        power = Real(1)
        absolute_power = Real(1)
        for k in range(wp.static(D), wp.static(TERMS)):
            b_next = (m * b - b_prev) * (Real(1) / Real(k))
            u_next = (m * u + u_prev) * (Real(1) / Real(k))
            b_prev = b
            u_prev = u
            b = b_next
            u = u_next
            power = power * t
            absolute_power = absolute_power * wp.abs(t)
            series_value = series_value + b * (Real(1) / Real(k + 1)) * power
            series_scale = series_scale + u * (Real(1) / Real(k + 1)) * absolute_power
        series_error_scale = density_error + Real(wp.static(source._K_GELU_SERIES * EPS)) * density
        top = density * series_value
        top_error = series_error_scale * series_scale
        if wp.static(D > 1):
            below = density * (first_value + t * series_value)
            below_error = series_error_scale * (first_scale + wp.abs(t) * series_scale)
    else:
        qx, ex = tail(endpoint)
        qc, ec = tail(c)
        difference = qx - qc
        error = ex + ec + Real(EPS) * wp.abs(difference)
        if endpoint > Real(0):
            difference = (Real(1) - qx) - qc
            error = ex + ec + Real(EPS) * (wp.abs(difference) + Real(1))
        # Separate divisions avoid overflowing t**D.
        span = wp.abs(t)
        direct_value = difference / t
        direct_error = error / span + Real(EPS) * wp.abs(direct_value)
        # Retain the previous order for R_Phi,D-1 in the GELU identity.
        previous_value = Real(0)
        previous_error = Real(0)
        if wp.static(D >= 2):
            previous_value = direct_value
            previous_error = direct_error
            direct_value = (previous_value - density) / t
            direct_error = (
                previous_error + density_error + Real(EPS) * (wp.abs(previous_value) + density)
            ) / span
            direct_error = direct_error + Real(EPS) * wp.abs(direct_value)
        if wp.static(D == 3):
            correction = c * density / Real(2)
            correction_error = m * density_error / Real(2) + Real(EPS) * wp.abs(correction)
            previous_value = direct_value
            previous_error = direct_error
            direct_value = (previous_value + correction) / t
            direct_error = (
                previous_error
                + correction_error
                + Real(EPS) * (wp.abs(previous_value) + wp.abs(correction))
            ) / span
            direct_error = direct_error + Real(EPS) * wp.abs(direct_value)
        top = direct_value
        top_error = Real(source._K_GELU_DIRECT) * direct_error
        below = previous_value
        below_error = Real(source._K_GELU_DIRECT) * previous_error
    # R_Phi,k(-x0, -x) = (-1)**(k+1)*R_Phi,k(x0, x): even orders change sign.
    if flip:
        if wp.static(D % 2 == 0):
            top = -top
        else:
            below = -below
    if wp.static(D == 1):
        # R_Phi,0 = Phi(x), unreflected, from the tail on x's side.
        q, error = tail(x)
        below = q
        below_error = error
        if x > Real(0):
            below = Real(1) - q
            below_error = error + Real(EPS) * below
    scaled_top = x0 * top
    value = scaled_top + below
    pad = (
        wp.abs(x0) * top_error
        + below_error
        + Real(wp.static(source._K_GELU_COMBINE * EPS)) * (wp.abs(scaled_top) + wp.abs(below))
        + Real(GUARD)
    )
    return Interval(value - pad, value + pad)


def native(c: Real):
    """(p0, p1, p2) = native JAX exact gelu, its JVP and half its second JVP at c.

    jax.nn.gelu(approximate=False) is h*erfc(y) with h = 0.5*c, y = -c*s and
    s = sqrt(1/2) rounded; erfc's JVP is -2/sqrt(pi)*exp(-y**2). XLA folds the
    constant chain: with e = exp(-y*y), p1 = 0.5*erfc + h*(e*k1) and
    2*p2 = g + (g + h*((-(-c*k3))*e*k1)) with g = e*k2, where k1 = 2*s/sqrt(pi),
    k2 = s*k1 and k3 = -2*s*s, each rounded as the optimized HLO prints them.
    NATIVE holds (s, k1, k2, k3).
    """
    s, k1, k2, k3 = (
        Real(wp.static(NATIVE[0])),
        Real(wp.static(NATIVE[1])),
        Real(wp.static(NATIVE[2])),
        Real(wp.static(NATIVE[3])),
    )
    n = -c
    y = native_mul(n, s)
    h = native_mul(c, Real(0.5))
    value = erfc(y)
    e = wp.exp(-native_mul(y, y))
    p1 = native_add(native_mul(value, Real(0.5)), native_mul(h, native_mul(e, k1)))
    g = native_mul(e, k2)
    inner = native_mul(h, native_mul(native_mul(-native_mul(n, k3), e), k1))
    return native_mul(h, value), p1, native_mul(native_add(g, native_add(g, inner)), Real(0.5))


def top(c: Real, lo: Real, hi: Real) -> Interval:
    """The JAX gelu*_coefficient_bounds rule for degree D (TOP, built in rules).

    D = 1: secant hull with slope extrema at +/-sqrt(2) (split rule).
    D = 2: Theorem 2 on the closed window [-2, 2], else endpoints/Corollary 1.
    D = 3: endpoints/Corollary 1 over the turning points of f'''.
    """
    return TOP(c, lo, hi)


def setup(dtype, degree):
    native_mul, native_add, _, _ = native_jax(dtype)
    single = dtype == wp.float32
    return {
        "TERMS": source._GELU_SERIES_TERMS_F32 if single else source._GELU_SERIES_TERMS_F64,
        "HALF_SQRT": float(numpy_dtype(dtype).type(np.sqrt(0.5))),
        "NATIVE": (0.707106769, 0.797884583, 0.398942292, -0.99999994)
        if single
        else (0.70710678118654757, 0.79788456080286541, 0.3989422804014327, -1.0000000000000002),
        "erfc": native_erfc(dtype),
        "native_mul": native_mul,
        "native_add": native_add,
    }


def rules(dtype, degree, functions):
    ratio = functions["ratio"]
    if degree == 1:
        rule = slope_extrema_function(
            dtype, ratio, source._GELU_A, source._GELU_SLOPE_PEAK, source._GELU_SLOPE_TROUGH
        )
    elif degree == 2:
        # The window edge 2 is exact in both dtypes, so the closed window is used.
        rule = turning_point_range_function(
            dtype,
            ratio,
            source.HESSIAN_TURNS,
            symmetric_window=source._GELU_B,
        )
    else:
        rule = turning_point_range_function(
            dtype,
            ratio,
            source.CUBIC_TURNS,
        )
    return {"TOP": rule}


GELU = WarpPrimitive(
    "gelu",
    (1, 2, 3),
    ratio=ratio,
    native=native,
    top=top,
    helpers=(tail,),
    setup=setup,
    rules=rules,
)


def derivative_range_function(dtype: type) -> wp.Function:
    """Outward f' range for composition, from stable coincident degree-1 ratios."""
    from ...common.scalar_enclosures import derivative_range_function as from_endpoints

    return from_endpoints(
        dtype,
        GELU.ratio(dtype, 1),
        source.SLOPE_TURNS,
    )


def secant_range_function(dtype: type) -> wp.Function:
    """Gate-structure bound on the secant between full and linear paths."""
    from ...composition.hooks import bounded_gate_secant_range_function

    # The shared peak constant is above Phi'(0) in both supported dtypes.
    return bounded_gate_secant_range_function(dtype, source._GELU_HESSIAN_PEAK)


def value_range(dtype):
    """Image of exact GELU on the admitted interval, including its unique minimum."""
    return _value_range(as_warp_dtype(dtype))


@cache
def _value_range(dtype):
    from ...common.scalar_enclosures import stored_neighbors
    from ...common.types import dtype_to_vec2_map

    info = np.finfo(numpy_dtype(dtype))
    roundoff, tiny = float(2 * info.eps), float(info.tiny)
    interval = dtype_to_vec2_map[dtype]
    tail_bound = GELU.functions(dtype, 1)["tail"]
    minimum_lo, minimum_hi = stored_neighbors(source._GELU_MINIMUM, dtype)
    minimum_value, _ = stored_neighbors(source._GELU_MINIMUM_VALUE, dtype)

    @wp.func
    def endpoint(x: dtype):
        if wp.isinf(x):
            return interval(wp.max(x, dtype(0)))
        q, err = tail_bound(x)
        v = x * wp.where(x > dtype(0), dtype(1) - q, q)
        pad = wp.abs(x) * err + dtype(roundoff) * wp.abs(v) + dtype(tiny)
        return interval(v - pad, v + pad)

    @wp.func
    def image(y: interval):
        left, right = endpoint(y[0]), endpoint(y[1])
        low = wp.min(left[0], right[0])
        if y[0] <= dtype(minimum_hi) and y[1] >= dtype(minimum_lo):
            low = wp.min(low, dtype(minimum_value))
        return interval(low, wp.max(left[1], right[1]))

    return image
