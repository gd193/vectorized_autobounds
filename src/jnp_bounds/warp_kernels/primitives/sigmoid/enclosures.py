"""Sigmoid scalar device functions: tanh at halved arguments, as in JAX.

sigmoid(x) = (1 + tanh(x/2))/2 gives R_sigmoid(x0, x) = R_tanh(x0/2, x/2) /
2**(d+1); see ``jax_enclosures.primitives.sigmoid.enclosures``. Fixed coefficients repeat
native JAX: s = 1/(1 + exp(-c)), s*(1 - s), and the product rule.
See ``common.primitive`` for ``Real``, ``Interval`` and the bound names.
"""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.primitive import (
    TINY,
    D,
    Interval,
    Real,
    WarpPrimitive,
    bound_in_setup,
    lower,
    upper,
)
from jnp_bounds.warp_kernels.primitives.tanh.enclosures import TANH

tanh_ratio = bound_in_setup("tanh_ratio")
tanh_top = bound_in_setup("tanh_top")
native_mul = bound_in_setup("native_mul")
native_add = bound_in_setup("native_add")
native_div = bound_in_setup("native_div")


def ratio(c: Real, x: Real) -> Interval:
    """R_tanh at halved arguments, scaled by 2**-(D+1) and widened by TINY."""
    r = tanh_ratio(c / Real(2), x / Real(2))
    factor = Real(wp.static(float(2 ** (D + 1))))
    return Interval(lower(r) / factor - Real(TINY), upper(r) / factor + Real(TINY))


def top(c: Real, lo: Real, hi: Real) -> Interval:
    """The tanh top-coefficient rule at halved arguments, scaled as ratio."""
    r = tanh_top(c / Real(2), lo / Real(2), hi / Real(2))
    factor = Real(wp.static(float(2 ** (D + 1))))
    return Interval(lower(r) / factor - Real(TINY), upper(r) / factor + Real(TINY))


def native(c: Real):
    """(p0, p1, p2) = native JAX sigmoid, its JVP and half its second JVP at c."""
    s = native_div(Real(1), native_add(Real(1), wp.exp(-c)))
    q = Real(1) - s
    p1 = native_mul(s, q)
    return s, p1, native_mul(native_add(native_mul(p1, q), native_mul(s, -p1)), Real(0.5))


def setup(dtype, degree):
    native_mul, native_add, native_div, _ = native_jax(dtype)
    tanh = TANH.functions(dtype, degree)
    return {
        "tanh_ratio": tanh["ratio"],
        "tanh_top": tanh["top"],
        "native_mul": native_mul,
        "native_add": native_add,
        "native_div": native_div,
    }


SIGMOID = WarpPrimitive("sigmoid", (1, 2, 3), ratio=ratio, native=native, top=top, setup=setup)


def derivative_range_function(dtype: type) -> wp.Function:
    """Outward f' range for composition, from stable coincident degree-1 ratios."""
    from ...common.scalar_enclosures import derivative_range_function as from_endpoints

    return from_endpoints(dtype, SIGMOID.ratio(dtype, 1), ((0.0, 0.25),), 0.0, 0.25)


@cache
def value_range(dtype):
    """Outward endpoint image of the admitted argument interval."""
    from jnp_bounds.warp_kernels.common.interval_arithmetic import outward_step_function
    from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map

    interval = dtype_to_vec2_map[dtype]
    evaluate = SIGMOID.functions(dtype, 1)["native"]
    outward = outward_step_function(dtype)

    @wp.func
    def image(region: interval) -> interval:
        lower, _, _ = evaluate(region[0])
        upper, _, _ = evaluate(region[1])
        return outward(interval(lower, upper))

    return image
