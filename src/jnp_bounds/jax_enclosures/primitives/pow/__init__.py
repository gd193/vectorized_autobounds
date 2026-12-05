"""Static-exponent pow enclosures for JAX: x**p, sqrt, rsqrt and the real cube root."""

from functools import partial

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition.parts import quadratic_value
from jnp_bounds.jax_enclosures.composition.sharp_scalar import StationaryHooks, relative_levels
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.pow.candidates import (
    endpoint_curvature,
    inverse_map,
    power_centered,
    reciprocal_extrema,
    reciprocal_valid,
)
from jnp_bounds.jax_enclosures.primitives.pow.enclosures import (
    degree1,
    degree2,
    degree3,
    integer_image,
    native_function,
    pow_cubic_ratio_bounds,
    pow_linear_ratio_bounds,
    pow_ratio_bounds,
    valid_region,
    value_range,
)
from jnp_bounds.jax_enclosures.protocols import (
    CompositionHooks,
    JaxEnclosureSpec,
    JaxImplementation,
)
from jnp_bounds.primitive_constants.pow import plan
from jnp_bounds.types import Interval

PARAMS = ("exponent", "native")


def _fixed(c, degree, *, exponent, native):
    return native_coefficients(native_function(exponent, native), c, degree)


def _reciprocal_offsets(c, g, a):
    # R'(t) has the sign of (a*t+g)*(2*c*a-g²-g*a*t)/q(t)².
    safe = jnp.where(a != 0, a, 1)
    first = jnp.where(a != 0, -g / safe, jnp.nan)
    second = jnp.where((a != 0) & (g != 0), 2 * c / jnp.where(g != 0, g, 1) - g / safe, jnp.nan)
    return jnp.stack((first, second))


def _reciprocal_quadratic(c, g, a, t, lo, hi):
    point = ia.from_point
    q = ia.intersect(quadratic_value(point(c), point(g), point(a), point(t)), Interval(lo, hi))
    numerator = ia.add(
        ia.multiply_points(g, g), ia.multiply(ia.subtract(ia.multiply_points(g, t), c), a)
    )
    inv = ia.reciprocal(point(c))
    return ia.multiply(ia.multiply(ia.multiply(numerator, inv), inv), ia.reciprocal(q))


def _stationary(*, exponent, native):
    p = 1 / 3 if native == "cbrt" else exponent
    fun = native_function(exponent, native)

    def first(y):
        return (fun(y) / y) * p

    def jets(y):
        inverse = 1 / y
        second = first(y) * ((p - 1) * inverse)
        third = second * ((p - 2) * inverse)
        return second, third

    def valid(prepared, fixed_native, real):
        c, admitted = prepared.c, prepared.U
        domain = valid_region(plan(exponent, native, 2, c.dtype), c, admitted.lower, admitted.upper)
        if p > 0:
            return domain & (admitted.lower <= c) & (c <= admitted.upper)
        return domain & reciprocal_valid(prepared, fixed_native, real, exponent, native=native)

    return StationaryHooks(
        relative_levels(p - 2),
        jets,
        lambda c, d: jnp.abs(d) <= 0.125 * jnp.abs(c),
        lambda c, y: first(y) - first(c),
        lambda c: pow_linear_ratio_bounds(c, c, exponent=exponent, native=native),
        valid=valid,
        offsets=_reciprocal_offsets if p == -1 else None,
        quadratic=_reciprocal_quadratic if p == -1 else None,
    )


_HOOKS = CompositionHooks(
    _fixed,
    centered=power_centered,
    reciprocal_valid=reciprocal_valid,
    stationary=_stationary,
    candidates=(
        ("inverse_map", inverse_map),
        ("endpoint_curvature", endpoint_curvature),
        ("reciprocal_extrema", reciprocal_extrema),
    ),
)


IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, params=PARAMS, ratio=pow_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, params=PARAMS, ratio=pow_ratio_bounds),
        JaxEnclosureSpec(3, degree3, params=PARAMS, ratio=pow_cubic_ratio_bounds),
    ),
    hooks=_HOOKS,
    value_range=value_range,
)

INTEGER_IMPLEMENTATION = JaxImplementation(
    enclosures=tuple(
        JaxEnclosureSpec(
            degree,
            partial(enclose, native="ipow"),
            params=("exponent",),
            ratio=partial(ratio, native="ipow"),
        )
        for degree, enclose, ratio in (
            (1, degree1, pow_linear_ratio_bounds),
            (2, degree2, pow_ratio_bounds),
            (3, degree3, pow_cubic_ratio_bounds),
        )
    ),
    hooks=CompositionHooks(
        partial(_fixed, native="ipow"),
        centered=partial(power_centered, native="ipow"),
        reciprocal_valid=reciprocal_valid,
        candidates=(("reciprocal_extrema", reciprocal_extrema),),
    ),
    value_range=integer_image,
)
