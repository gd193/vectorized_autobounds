"""Softplus scalar device functions for degrees 1-3.

Remainder ratios: D = 1 bounds the secant slope; D = 2 evaluates the quadratic
remainder ratio on its reflected form (``numerics.q_on_form``); D = 3 divides
that form once more, or uses its own series near the center. Fixed coefficients
are JAX's softplus and its repeated JVPs. See ``common.primitive`` for ``Real``,
``Interval`` and the bound names.
"""

from functools import cache
from math import factorial

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import softplus as source
from jnp_bounds.warp_kernels.common.primitive import (
    EPS,
    TINY,
    D,
    Interval,
    Real,
    WarpPrimitive,
    bound_in_setup,
    lower,
    upper,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.common.scalar_math import endpoint_rule, horner_function, logistic_tail
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals

from .numerics import _softplus_quadratic_core, softplus_secant_function

exp_tail = bound_in_setup("exp_tail")  # sum_i t**i/(i + 4)!, the cubic series
log_tail = bound_in_setup("log_tail")  # cubic log-series table, Horner
FITTING = bound_in_setup("FITTING")  # cubic series fitting error, relative
PEAK_SMALL = bound_in_setup("PEAK_SMALL")  # |c| below which q_c(-c) <= 1/8 is used
PEAK_K = bound_in_setup("PEAK_K")  # tanh/division/addition budget in eps
ALPHA_LO = bound_in_setup("ALPHA_LO")  # stored neighbors of the f''' turning point
ALPHA_HI = bound_in_setup("ALPHA_HI")
log1p = bound_in_setup("log1p")
secant = bound_in_setup("secant")
q_on_form = bound_in_setup("q_on_form")


def linear_ratio(c: Real, x: Real) -> Interval:
    """Secant slope of softplus, inside [0, 1]."""
    value = secant(c, x)
    pad = Real(wp.static(source._K_LINEAR * EPS)) * wp.abs(value) + Real(wp.static(8 * TINY))
    return Interval(wp.max(Real(0), value - pad), wp.min(Real(1), value + pad))


def quadratic_ratio(c: Real, x: Real) -> Interval:
    """Quadratic remainder ratio on the reflected form; it is nonnegative."""
    s, e = logistic_tail(c)
    t, endpoint = x - c, x
    if c > Real(0):
        t, endpoint = -t, -x
    value, k = q_on_form(s, log1p(e), t, endpoint)
    pad = k * Real(EPS) * wp.abs(value) + Real(wp.static(8 * TINY))
    return Interval(wp.max(value - pad, Real(0)), value + pad)


def cubic_ratio(c: Real, x: Real) -> Interval:
    """Cubic remainder ratio: (q - f''(c)/2)/t away from c, its own series near c."""
    s, e = logistic_tail(c)
    t, endpoint = x - c, x
    if c > Real(0):
        t, endpoint = -t, -x
    k = s * (Real(1) - s) / Real(2)
    value, pad = Real(0), Real(0)
    if wp.abs(t) > Real(source._CUBIC_T_SERIES):
        q, budget = q_on_form(s, log1p(e), t, endpoint)
        value = (q - k) / t
        pad = Real(EPS) * ((budget + Real(4)) * wp.abs(q) + Real(4) * wp.abs(k)) / wp.abs(t)
    else:
        a4 = exp_tail(t)
        a3 = Real(wp.static(1.0 / 6.0)) + t * a4
        et = Real(0.5) + t * a3
        h = Real(1) + t * et
        v = s * t * h
        b4 = log_tail(v)
        k3 = (k / Real(3)) * wp.tanh(wp.abs(c) / Real(2))
        b = -s * (Real(2) * a3 + et * et) / Real(2)
        cc = s * s * et * (h * h + h + Real(1)) / Real(3)
        d = s * s * s * h * h * h * h * b4
        value = k3 + t * s * (a4 + b + cc + d)
        scale = wp.abs(k3) + wp.abs(t * s) * (wp.abs(a4) + wp.abs(b) + wp.abs(cc) + wp.abs(d))
        pad = Real(wp.static(24 * EPS)) * scale + Real(FITTING) * wp.abs(
            t * s * s * s * s * h * h * h * h
        )
    if c > Real(0):
        value = -value
    pad += Real(wp.static(16 * TINY))
    return Interval(value - pad, value + pad)


def ratio(c: Real, x: Real) -> Interval:
    """Outward bound for the degree-D softplus remainder ratio."""
    if wp.static(D == 1):
        return linear_ratio(c, x)
    elif wp.static(D == 2):
        return quadratic_ratio(c, x)
    else:
        return cubic_ratio(c, x)


def peak_upper(c: Real) -> Real:
    """Upper bound on q_c(-c) = tanh(c/2)/(4*c), the quadratic ratio's maximum."""
    # The constant branch is an upper bound with excess <= c*c/96 (<= 1/6 ULP
    # at either threshold).
    a = wp.abs(c)
    if a <= Real(wp.static(PEAK_SMALL)):
        return Real(0.125)
    # Standard CUDA tanhf/tanh, NOT __tanhf; requires fast_math=False.
    # Published errors vs RN are 2/1 ULP. Including reference rounding,
    # division and final addition gives conservative 4/3 eps budgets.
    # Divide before scaling to avoid overflow in 4*a.
    value = (wp.tanh(a * Real(0.5)) / a) * Real(0.25)
    k = Real(wp.static(PEAK_K))
    high = value + (k * Real(EPS)) * value
    # A normal floor covers underflow/FTZ at extreme finite centers.
    return wp.min(Real(0.125), wp.max(Real(TINY), high))


def derivative_ratio(x: Real) -> Real:
    """f'''(x)/6 = -(s(1-s)/6)*tanh(x/2)."""
    s, _ = logistic_tail(x)
    return -(s * (Real(1) - s) / Real(6)) * wp.tanh(x / Real(2))


def top(c: Real, lo: Real, hi: Real) -> Interval:
    """Theorem 1 for D = 1; the quadratic ratio's single peak at -c for D = 2;
    endpoints or the range of f'''/6 around its turning points for D = 3."""
    left, right = ratio(c, lo), ratio(c, hi)
    if wp.static(D == 1):
        return endpoint_rule(left, right, True)
    elif wp.static(D == 2):
        high = upper(left)
        if -c >= hi:
            high = upper(right)
        elif -c > lo:
            high = peak_upper(c)
        return Interval(wp.min(lower(left), lower(right)), high)
    else:
        bounds = Interval(lower(left), upper(right))
        if lo >= Real(-ALPHA_LO) and hi <= Real(ALPHA_LO):
            bounds = Interval(lower(right), upper(left))
        elif not (hi <= Real(-ALPHA_HI) or lo >= Real(ALPHA_HI)):
            dl, du = derivative_ratio(lo), derivative_ratio(hi)
            low, high = wp.min(dl, du), wp.max(dl, du)
            if lo <= Real(ALPHA_HI) and hi >= Real(ALPHA_LO):
                low = -Real(0.016037507477489603)
            if lo <= Real(-ALPHA_LO) and hi >= Real(-ALPHA_HI):
                high = Real(0.016037507477489603)
            pl = Real(wp.static(32 * EPS)) * wp.abs(low) + Real(wp.static(8 * TINY))
            pu = Real(wp.static(32 * EPS)) * wp.abs(high) + Real(wp.static(8 * TINY))
            bounds = Interval(low - pl, high + pu)
        return bounds


def native(c: Real):
    """softplus(c) = max(c, 0) + log1p(exp(-|c|)), exp(c - p0), and (1 - p1)*p1/2.

    The last matches JAX's repeated JVP of softplus, (1 - p1)*p1, not the stable
    sigmoid product: the enclosed function is JAX's softplus.
    """
    e = wp.exp(-wp.abs(c))
    normalizer = log1p(e)
    p0 = wp.max(c, Real(0)) + normalizer
    p1 = wp.exp(c - p0)
    return p0, p1, (Real(1) - p1) * p1 / Real(2)


def setup(dtype, degree):
    np_dtype = numpy_dtype(dtype)
    single = dtype == wp.float32
    alpha = np_dtype.type(1.3169578969248167)
    return {
        "exp_tail": horner_function(
            dtype, tuple(1 / factorial(i) for i in range(4, 13 if single else 19))
        ),
        "log_tail": horner_function(dtype, source._B4_F32 if single else source._B4_F64),
        "FITTING": 2e-11 if single else 2e-22,
        "PEAK_SMALL": 2.0 ** (-12 if single else -26),
        "PEAK_K": 4 if single else 3,
        "ALPHA_LO": float(np.nextafter(alpha, np_dtype.type(-np.inf))),
        "ALPHA_HI": float(np.nextafter(alpha, np_dtype.type(np.inf))),
        "log1p": transcendentals(dtype)[0],
        "secant": softplus_secant_function(dtype),
        "q_on_form": _softplus_quadratic_core(dtype),
    }


SOFTPLUS = WarpPrimitive(
    "softplus",
    (1, 2, 3),
    ratio=ratio,
    native=native,
    top=top,
    helpers=(linear_ratio, quadratic_ratio, cubic_ratio, peak_upper, derivative_ratio),
    setup=setup,
)


@cache
def value_range(dtype):
    """Softplus image of the admitted range, the same rule as the JAX provider."""
    from jnp_bounds.warp_kernels.common.interval_arithmetic import outward_step_function
    from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map

    interval = dtype_to_vec2_map[dtype]
    native = SOFTPLUS.functions(dtype, 1)["native"]
    outward = outward_step_function(dtype)

    @wp.func
    def image(region: interval) -> interval:
        lo, _, _ = native(region[0])
        hi, _, _ = native(region[1])
        bounds = outward(interval(lo, hi))
        return interval(wp.max(dtype(0), bounds[0]), bounds[1])

    return image
