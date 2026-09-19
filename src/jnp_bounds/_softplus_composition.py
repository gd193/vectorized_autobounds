"""Root-free univariate quadratic Softplus composition.

For ``u(z) = c + g*z + [aL,aU]*z**2`` and ``s = sigmoid(c)``, one
elemental Softplus remainder interval ``[m,M]`` over a domain containing the
center, linear path, and full path gives

``L  = s*aL + m*inf_Z(g + aL*z)**2``
``UT = s*aU + M*sup_Z(g + aU*z)**2``
``UC = M*g**2 + max(aU, 0)``
``U  = min(UT, UC)``.

The cap follows from ``0 <= softplus' <= 1``. Convexity and
``softplus'' <= 1/4`` justify intersecting the elemental normalized
remainder with ``[0, 1/8]``. These are exact-real statements; the interval
operations retain the native floating-point limitations documented in
``interval_arithmetic``.
"""

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval, MixedIntervalPolynomial


def _point(x):
    return Interval(x, x)


def _hull(a: Interval, b: Interval) -> Interval:
    return Interval(jnp.minimum(a.lower, b.lower), jnp.maximum(a.upper, b.upper))


def softplus_cheap_argument_range(
    inner: MixedIntervalPolynomial,
    region: Interval,
    supplied_range: Interval | None = None,
) -> Interval:
    """Absolute elemental domain containing center, linear, and full paths."""
    c, g = inner.real_coeffs[:2]
    z = Interval(region.lower[0], region.upper[0])
    linear = ia.add(_point(c), ia.multiply_interval_by_point(z, g))
    quadratic = ia.multiply(inner.interval_coeffs[0], ia.power(z, 2))
    full = ia.add(linear, quadratic)
    domain = _hull(_hull(_point(c), linear), full)
    return domain if supplied_range is None else _hull(domain, supplied_range)


def compose_softplus_cheap(outer, inner, region):
    """Compose degree-two enclosures, coefficient axis first, arbitrary batch.

    ``outer`` must be the elemental Softplus enclosure evaluated on the range
    returned by :func:`softplus_cheap_argument_range`.
    """
    _, g = inner.real_coeffs[:2]
    a_lower = inner.interval_coeffs.lower[0]
    a_upper = inner.interval_coeffs.upper[0]
    s = outer.real_coeffs[1]
    p = outer.interval_coeffs[0]
    p = ia.intersect(
        p,
        Interval(jnp.zeros_like(p.lower), jnp.full_like(p.upper, 0.125)),
    )
    m, M = p.lower, p.upper
    z = Interval(region.lower[0], region.upper[0])

    # Batch independent endpoint operations so JAX traces one fixed scalar
    # program rather than duplicating identical correction graphs.
    a = jnp.stack((a_lower, a_upper))
    z_pair = Interval(jnp.broadcast_to(z.lower, a.shape), jnp.broadcast_to(z.upper, a.shape))
    affine = ia.add(_point(jnp.stack((g, g))), ia.multiply_interval_by_point(z_pair, a))
    affine_squares = ia.power(affine, 2)
    point_products = ia.multiply_points(
        jnp.stack((s, m, s, M, M)),
        jnp.stack((a_lower, affine_squares.lower[0], a_upper, affine_squares.upper[1], g)),
    )
    lower = ia.add(point_products[0], point_products[1]).lower
    taylor_upper = ia.add(point_products[2], point_products[3]).upper

    # Apply M before the second factor of g. This avoids a needless g**2
    # intermediate overflow when the final M*g**2 is representable.
    cap_quadratic = ia.multiply_interval_by_point(point_products[4], g)
    cap_upper = ia.add(cap_quadratic, _point(jnp.maximum(a_upper, 0))).upper
    upper = jnp.minimum(taylor_upper, cap_upper)

    return MixedIntervalPolynomial.create(
        real_coeffs=jnp.stack((outer.real_coeffs[0], s * g)),
        interval_coeffs=Interval(lower[None], upper[None]),
        dim=1,
    )
