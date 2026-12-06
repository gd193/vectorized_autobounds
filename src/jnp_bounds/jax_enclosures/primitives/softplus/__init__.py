"""Stable scalar Softplus enclosures for JAX."""

from functools import partial

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition.sharp_scalar import StationaryHooks, curvature_levels
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.softplus.candidates import (
    PATH,
    softplus_convex,
)
from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import (
    SPECS,
    _reflect,
    degree0,
    quadratic_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import (
    CompositionHooks,
    JaxEnclosureSpec,
    JaxImplementation,
)
from jnp_bounds.types import Interval


def _jets(y):
    s, _, _ = _reflect(y)
    curve = s * (1 - s)
    return curve, -curve * jnp.tanh(y / 2)


def _slope_change(c, y):
    """Difference of slopes using S'(x) = 1 - S'(-x) in both tails."""
    left = _reflect(-jnp.abs(c))[0]
    right = _reflect(-jnp.abs(y))[0]
    return jnp.where(
        c >= 0,
        jnp.where(y >= 0, left - right, (left + right) - 1),
        jnp.where(y >= 0, 1 - (left + right), right - left),
    )


def _slope(c):
    small, _, flip = _reflect(c)
    info = jnp.finfo(c.dtype)
    # Work in the nonsaturating sigmoid tail. The complement is directed
    # rounded so padding of a tiny tail does not become padding of one.
    pad = 4 * info.eps * small + info.tiny
    tail = Interval(jnp.maximum(0, small - pad), small + pad)
    one = jnp.ones_like(c)
    complement = ia.subtract(one, tail)
    lower = jnp.where(flip, jnp.minimum(complement.lower, jnp.nextafter(one, 0)), tail.lower)
    upper = jnp.where(flip, jnp.minimum(complement.upper, one), tail.upper)
    return Interval(jnp.where(c == 0, 0.5, lower), jnp.where(c == 0, 0.5, upper))


def _ratio(c, y, d):
    bounds = quadratic_ratio_bounds(c, y, d)
    upper = jnp.minimum(bounds.upper, 0.125)
    lower = jnp.where((c == 0) & (d == 0), 0.125, bounds.lower)
    return Interval(lower, upper)


def _stationary():
    return StationaryHooks(
        curvature_levels(lambda y: -jnp.tanh(y / 2)),
        _jets,
        lambda c, d: jnp.abs(d) <= 0.125,
        _slope_change,
        _slope,
        _ratio,
    )


def _value_range(region):
    lo, hi = map(jax.nn.softplus, ia.endpoints(region))
    return Interval(jnp.maximum(0, jnp.nextafter(lo, -jnp.inf)), jnp.nextafter(hi, jnp.inf))


IMPLEMENTATION = JaxImplementation(
    enclosures=(JaxEnclosureSpec(0, degree0), *SPECS),
    hooks=CompositionHooks(
        partial(native_coefficients, jax.nn.softplus),
        path=PATH,
        candidates=(("softplus_convex", softplus_convex),),
        stationary=_stationary,
    ),
    value_range=_value_range,
)
