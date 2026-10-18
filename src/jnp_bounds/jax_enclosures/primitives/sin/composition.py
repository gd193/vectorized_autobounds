"""Quadratic sin/cos composition without generic expansion and degree reduction.

For a quadratic inner enclosure u = c + l + q, with l = g.z linear and
q = sum_{i<=j} A_ij z_i z_j, and v = c + l, exact reals give

    f(u) = f(c) + f'(c)*l + Q*l**2 + D*q,
    Q = (f(v) - f(c) - f'(c)*l)/l**2,   D = (f(u) - f(v))/q,

with derivative limits at l = 0 or q = 0. Hence the packed top coefficients

    B_ij = gamma_ij*Q*g_i*g_j + D*A_ij,   gamma_ii = 1, gamma_ij = 2 (i < j).

Q lies in the degree-2 scalar enclosure over hull({c}, L), L the range of v;
by the mean value theorem D lies in the range of f' over hull(L, Y), Y the
range of u. Both are bounded by 1/2 and 1 in exact reals, so
|B_ij| <= gamma_ij*|g_i*g_j|/2 + max|A_ij| independently of the radius for
fixed inner coefficients: no A**2*r**2 terms appear. The same transfer covers
affine inputs (A = 0). This is the decomposition of the Softplus secant
composer without its convexity refinements, which sin/cos do not satisfy.

Fixed coefficients are native JAX: f(c) and f'(c)*g. Interval operations keep
the floating-point limitations documented in interval_arithmetic.
"""

import functools

import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives._composition import (
    _elemental,
    _hull,
    _point,
    _quadratic_parts,
)
from jnp_bounds.jax_enclosures.primitives.sin import sin_enclosure
from jnp_bounds.jax_enclosures.primitives.sin.enclosures import _derivative_range
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, CompositionSpec
from jnp_bounds.types import MixedIntervalPolynomial


def compose_transfer(order: int, inner, region, elemental_provider):
    """Multivariate quadratic transfer for f = sin^(order), affine or quadratic input."""
    c, g, a, linear, full, pairs = _quadratic_parts(inner, region)
    outer = _elemental(c, _hull(_point(c, like=inner.interval_coeffs), linear), elemental_provider)
    span = _hull(linear, full)
    lo, hi = ia.lower(span), ia.upper(span)
    slope = _derivative_range(order, 1, lo, hi, jnp.sin(lo), jnp.cos(lo), jnp.sin(hi), jnp.cos(hi))
    d = ia.from_endpoints(slope.lower, slope.upper, like=a)
    i, j = (jnp.asarray(x) for x in zip(*pairs, strict=False))
    curve = ia.multiply_interval_by_point(
        ia.multiply_interval_by_point(outer.interval_coeffs[0], g[i]), g[j]
    )
    factor = jnp.where(i == j, 1, 2).reshape((-1,) + (1,) * c.ndim)
    top = ia.add(ia.multiply_interval_by_point(curve, factor), ia.multiply(d, a))
    fixed = jnp.concatenate((outer.real_coeffs[:1], outer.real_coeffs[1] * inner.real_coeffs[1:]))
    return MixedIntervalPolynomial.create(fixed, top, dim=region.shape[0])


def compose(order, inner, region, *, degree, dim, supplied_range=None, elemental_provider):
    """Return the transfer enclosure, or None for the generic polynomial path.

    supplied_range is not needed: Q and D use the linear and full input ranges.
    """
    if (
        inner.basis != "monomial"
        or degree != 2
        or inner.num_real_coeffs != dim + 1
        or inner.num_interval_coeffs not in (0, dim * (dim + 1) // 2)
    ):
        return None
    return compose_transfer(order, inner, region, elemental_provider)


_FLOATS = (np.dtype("float32"), np.dtype("float64"))
COMPOSITION = CompositionSpec(
    "sin",
    "standard",
    ((2, ANY_DIMENSION),),
    functools.partial(compose, 0, elemental_provider=sin_enclosure),
    _FLOATS,
)
