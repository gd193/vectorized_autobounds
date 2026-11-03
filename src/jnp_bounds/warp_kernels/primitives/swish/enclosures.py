"""Swish scalar device functions; numerics mirror ``jax_enclosures.primitives.swish.enclosures``.

R_swish,d(x0, x) = x0*R_sigmoid,d(x0, x) + R_sigmoid,d-1(x0, x), from the
sigmoid ratio functions, with R_sigmoid,0(x0, x) = sigmoid(x). Turning points,
their values and padding come from ``primitive_constants.swish``. Real branches
replace the JAX selects. Fixed coefficients repeat the native JAX JVP chain of
x*sigmoid(x) with XLA's GPU rounding (``common.native_jax``).
See ``common.primitive`` for ``Real``, ``Interval`` and the bound names.
"""

import warp as wp

from jnp_bounds.primitive_constants import swish as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.primitive import (
    EPS,
    GUARD,
    D,
    Interval,
    Real,
    WarpPrimitive,
    bound_in_setup,
    lower,
    upper,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import (
    slope_extrema_function,
    stored_neighbors,
    turning_point_range_function,
)
from jnp_bounds.warp_kernels.common.scalar_math import logistic_tail
from jnp_bounds.warp_kernels.primitives.sigmoid.enclosures import SIGMOID

sigmoid_ratio = bound_in_setup("sigmoid_ratio")  # R_sigmoid,D
sigmoid_below = bound_in_setup("sigmoid_below")  # R_sigmoid,D-1 for D > 1
sigmoid_native = bound_in_setup("sigmoid_native")
TOP = bound_in_setup("TOP")
native_mul = bound_in_setup("native_mul")
native_add = bound_in_setup("native_add")


def sigmoid_value(x0: Real, x: Real) -> Interval:
    """R_sigmoid,0 = sigmoid(x), from exp(-|x|) so neither tail cancels."""
    s, e = logistic_tail(x)
    if x >= Real(0):
        s = Real(1) / (Real(1) + e)
    pad = Real(wp.static(source._K_SWISH_SIGMOID * EPS)) * s + Real(wp.static(GUARD))
    return Interval(s - pad, s + pad)


def ratio(x0: Real, x: Real) -> Interval:
    """Outward bound for x0*R_sigmoid,D + R_sigmoid,D-1."""
    t = sigmoid_ratio(x0, x)
    if wp.static(D == 1):
        b = sigmoid_value(x0, x)
    else:
        b = sigmoid_below(x0, x)
    p = x0 * lower(t)
    q = x0 * upper(t)
    scale = wp.max(wp.abs(p), wp.abs(q)) + wp.max(wp.abs(lower(b)), wp.abs(upper(b)))
    pad = Real(wp.static(source._K_SWISH_COMBINE * EPS)) * scale + Real(wp.static(GUARD))
    return Interval(wp.min(p, q) + lower(b) - pad, wp.max(p, q) + upper(b) + pad)


def top(c: Real, lo: Real, hi: Real) -> Interval:
    """The JAX swish*_coefficient_bounds rule for degree D (TOP, built in rules).

    D = 1: secant hull with slope extrema at +/-alpha (split rule).
    D = 2: Theorem 2 inside (-beta, beta), else endpoints/Corollary 1.
    D = 3: endpoints/Corollary 1 over the turning points of f'''.
    """
    return TOP(c, lo, hi)


def native(c: Real):
    """(p0, p1, p2) = native JAX silu, its JVP and half its second JVP at c.

    silu(x) = x*s(x). JAX's product rule adds xdot*y + x*ydot in that order and
    the logistic JVP is s*(1 - s), so with s' = s*(1 - s) and
    s'' = s'*(1 - s) + s*(-s'): p1 = s + c*s' and 2*p2 = s' + (s' + c*s'').
    """
    s, d, _ = sigmoid_native(c)
    q = Real(1) - s
    dd = native_add(native_mul(d, q), native_mul(s, -d))
    return (
        native_mul(c, s),
        native_add(s, native_mul(c, d)),
        native_mul(native_add(d, native_add(d, native_mul(c, dd))), Real(0.5)),
    )


def setup(dtype, degree):
    native_mul, native_add, _, _ = native_jax(dtype)
    sigmoid = SIGMOID.functions(dtype, degree)
    return {
        "sigmoid_ratio": sigmoid["ratio"],
        # Bound for every degree; D = 1 uses sigmoid_value instead.
        "sigmoid_below": SIGMOID.ratio(dtype, max(degree - 1, 1)),
        "sigmoid_native": sigmoid["native"],
        "native_mul": native_mul,
        "native_add": native_add,
    }


def rules(dtype, degree, functions):
    ratio = functions["ratio"]
    if degree == 1:
        rule = slope_extrema_function(
            dtype, ratio, source._SWISH_A, source._SWISH_SLOPE_PEAK, source._SWISH_SLOPE_TROUGH
        )
    elif degree == 2:
        inner, _ = stored_neighbors(source._SWISH_B, dtype)
        rule = turning_point_range_function(
            dtype,
            ratio,
            (
                (-source._SWISH_B, source._SWISH_HESSIAN_TROUGH),
                (0.0, source._SWISH_HESSIAN_PEAK),
                (source._SWISH_B, source._SWISH_HESSIAN_TROUGH),
            ),
            symmetric_window=inner,
        )
    else:
        rule = turning_point_range_function(
            dtype,
            ratio,
            (
                (-source._SWISH_C2, -source._SWISH_CUBIC_C2),
                (-source._SWISH_C1, source._SWISH_CUBIC_C1),
                (source._SWISH_C1, -source._SWISH_CUBIC_C1),
                (source._SWISH_C2, source._SWISH_CUBIC_C2),
            ),
        )
    return {"TOP": rule}


SWISH = WarpPrimitive(
    "swish",
    (1, 2, 3),
    ratio=ratio,
    native=native,
    top=top,
    helpers=(sigmoid_value,),
    setup=setup,
    rules=rules,
)


def derivative_range_function(dtype: type) -> wp.Function:
    """Outward f' range for composition, from stable coincident degree-1 ratios."""
    from ...common.scalar_enclosures import derivative_range_function as from_endpoints

    return from_endpoints(
        dtype,
        SWISH.ratio(dtype, 1),
        (
            (-source._SWISH_A, source._SWISH_SLOPE_TROUGH),
            (source._SWISH_A, source._SWISH_SLOPE_PEAK),
        ),
    )


def secant_range_function(dtype: type) -> wp.Function:
    """Gate-structure bound on the secant between full and linear paths."""
    from ...common.composition import bounded_gate_secant_range_function

    return bounded_gate_secant_range_function(dtype, 0.25)
