"""Stable scalar log enclosures for JAX, on the positive real axis."""

from functools import partial

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition.nodes import (
    CenteredHooks,
    centered,
    monotone_fixed_valid,
    monotone_path,
)
from jnp_bounds.jax_enclosures.composition.sharp_scalar import StationaryHooks, relative_levels
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.log.enclosures import (
    degree1,
    degree2,
    degree3,
    log_coefficient_bounds,
    log_cubic_ratio_bounds,
    log_linear_ratio_bounds,
    log_ratio_bounds,
    value_range,
)
from jnp_bounds.jax_enclosures.protocols import (
    CompositionHooks,
    JaxEnclosureSpec,
    JaxImplementation,
)


def _slope(V, U, *, like):
    left = log_linear_ratio_bounds(V.lower, U.lower)
    right = log_linear_ratio_bounds(V.upper, U.upper)
    return ia.from_endpoints(right.lower, left.upper, like=like)


def _domain_valid(V, U):
    return (V.lower > 0) & (U.lower > 0)


def _centered_ratios(c, U):
    return (
        log_coefficient_bounds(c, U.lower, U.upper, 2),
        log_coefficient_bounds(c, U.lower, U.upper, 1),
    )


def _centered_valid(p, native, real, curve):
    return (
        monotone_fixed_valid(p, native, real)
        & (p.c > 0)
        & (p.U.lower > 0)
        & (p.U.lower <= p.c)
        & (p.c <= p.U.upper)
    )


_CENTERED = CenteredHooks(
    _centered_ratios,
    lambda p: p.offset,
    ia.multiply_finite_normal,
    ia.add_finite_normal,
    lambda p, quadratic, factor, secant: (quadratic, ia.multiply_finite_normal(factor, p.a)),
    _centered_valid,
)


def _centered_candidate(p, native, real):
    top, _ = centered(_CENTERED, p, native, real)
    return top


def _jets(y):
    inverse = 1 / y
    square = inverse * inverse
    return -square, 2 * square * inverse


def _stationary_valid(p, native, real):
    return monotone_fixed_valid(p, native, real) & (p.c > 0) & (p.U.lower > 0)


def _stationary():
    return StationaryHooks(
        relative_levels(-2),
        _jets,
        lambda c, d: jnp.abs(d) <= 0.125 * c,
        lambda c, y: ((c - y) / jnp.maximum(c, y)) / jnp.minimum(c, y),
        lambda c: ia.reciprocal(ia.from_point(c)),
        valid=_stationary_valid,
    )


IMPLEMENTATION = JaxImplementation(
    hooks=CompositionHooks(
        partial(native_coefficients, jnp.log),
        path=monotone_path(log_coefficient_bounds, _slope, _domain_valid),
        candidates=(("centered", _centered_candidate),),
        stationary=_stationary,
    ),
    value_range=value_range,
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=log_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=log_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=log_cubic_ratio_bounds),
    ),
)
