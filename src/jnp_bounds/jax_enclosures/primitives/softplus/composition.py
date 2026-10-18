"""Softplus composition: the softplus_cheap algorithm and its layout selection.

Root-free Softplus composition (quadratic and JAX-only 1D cubic).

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

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives.softplus import softplus_enclosure
from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import softplus_secant
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, CompositionSpec
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.types import (
    ElementwiseEnclosureGeneratingFunction,
    IntervalRep,
    MixedIntervalPolynomial,
)


def _point(x, *, like=None):
    return ia.from_point(x, like=like)


def _hull(a: IntervalRep, b: IntervalRep) -> IntervalRep:
    return ia.from_endpoints(
        jnp.minimum(ia.lower(a), ia.lower(b)), jnp.maximum(ia.upper(a), ia.upper(b)), like=a
    )


def softplus_cheap_argument_range(
    inner: MixedIntervalPolynomial,
    region: IntervalRep,
    supplied_range: IntervalRep | None = None,
) -> IntervalRep:
    """Absolute elemental domain containing center, linear, and full paths."""
    c, g = inner.real_coeffs[:2]
    z = region[0]
    linear = ia.add(_point(c, like=inner.interval_coeffs), ia.multiply_interval_by_point(z, g))
    quadratic = ia.multiply(inner.interval_coeffs[0], ia.power(z, 2))
    full = ia.add(linear, quadratic)
    domain = _hull(_hull(_point(c, like=inner.interval_coeffs), linear), full)
    return domain if supplied_range is None else _hull(domain, supplied_range)


def compose_softplus_cheap(outer, inner, region):
    """Compose degree-two enclosures, coefficient axis first, arbitrary batch.

    ``outer`` must be the elemental Softplus enclosure evaluated on the range
    returned by :func:`softplus_cheap_argument_range`.
    """
    _, g = inner.real_coeffs[:2]
    a_lower = ia.lower(inner.interval_coeffs)[0]
    a_upper = ia.upper(inner.interval_coeffs)[0]
    s = outer.real_coeffs[1]
    p = outer.interval_coeffs[0]
    p = ia.intersect(
        p,
        ia.from_endpoints(jnp.zeros(p.shape, p.dtype), jnp.full(p.shape, 0.125, p.dtype), like=p),
    )
    m, M = ia.lower(p), ia.upper(p)
    z = region[0]

    # Batch independent endpoint operations so JAX traces one fixed scalar
    # program rather than duplicating identical correction graphs.
    a = jnp.stack((a_lower, a_upper))
    z_pair = ia.map_structure(lambda x: jnp.broadcast_to(x, a.shape), z)
    affine = ia.add(_point(jnp.stack((g, g)), like=z), ia.multiply_interval_by_point(z_pair, a))
    affine_squares = ia.power(affine, 2)
    point_products = ia.multiply_points(
        jnp.stack((s, m, s, M, M)),
        jnp.stack((a_lower, ia.lower(affine_squares)[0], a_upper, ia.upper(affine_squares)[1], g)),
        like=p,
    )
    lower = ia.lower(ia.add(point_products[0], point_products[1]))
    taylor_upper = ia.upper(ia.add(point_products[2], point_products[3]))

    # Apply M before the second factor of g. This avoids a needless g**2
    # intermediate overflow when the final M*g**2 is representable.
    cap_quadratic = ia.multiply_interval_by_point(point_products[4], g)
    cap_upper = ia.upper(ia.add(cap_quadratic, _point(jnp.maximum(a_upper, 0), like=p)))
    upper = jnp.minimum(taylor_upper, cap_upper)

    return MixedIntervalPolynomial.create(
        real_coeffs=jnp.stack((outer.real_coeffs[0], s * g)),
        interval_coeffs=ia.from_endpoints(lower[None], upper[None], like=inner.interval_coeffs),
        dim=1,
    )


def _quadratic_parts(inner, region):
    dim = region.shape[0]
    axes, pairs = quadratic_layout(dim)
    if inner.basis != "monomial" or inner.num_real_coeffs != dim + 1:
        raise ValueError("Requires fixed constant/linear monomial coefficients")
    if inner.num_interval_coeffs not in (0, len(pairs)):
        raise ValueError("Requires affine or mixed quadratic input")
    c = inner.real_coeffs[0]
    # Shared box or per-output boxes, broadcast only across trailing batch axes.
    shape = (dim,) + (1,) * (c.ndim + 1 - region.ndim) + region.shape[1:]
    z = ia.map_structure(lambda x: x.reshape(shape), region)
    g = jnp.stack([inner.real_coeffs[1 + axes.index(i)] for i in range(dim)])
    a = (
        inner.interval_coeffs
        if inner.num_interval_coeffs
        else ia.zeros((len(pairs), *c.shape), dtype=c.dtype, like=inner.interval_coeffs)
    )
    linear = ia.add(
        _point(c, like=inner.interval_coeffs), ia.sum(ia.multiply_interval_by_point(z, g), axis=0)
    )
    i, j = (jnp.asarray(x) for x in zip(*pairs, strict=False))
    cross, squares = ia.multiply(z[i], z[j]), ia.power(z[i], 2)
    diagonal = (i == j).reshape((-1,) + (1,) * c.ndim)
    monomial = ia.map_structure(lambda sq, cr: jnp.where(diagonal, sq, cr), squares, cross)
    full = ia.add(linear, ia.sum(ia.multiply(a, monomial), axis=0))
    return c, g, a, linear, full, pairs


def _elemental(c, domain, softplus_enclosure, degree=2):
    # Reuse production scalar primitive over arbitrary trailing batch shapes.
    def one(x, lo, hi):
        return softplus_enclosure(x, ia.from_endpoints(lo, hi, like=domain), degree)

    out = jax.vmap(one, out_axes=1)(
        c.reshape(-1), ia.lower(domain).reshape(-1), ia.upper(domain).reshape(-1)
    )
    return MixedIntervalPolynomial.create(
        out.real_coeffs.reshape(degree, *c.shape),
        ia.map_structure(lambda x: x.reshape(1, *c.shape), out.interval_coeffs),
        dim=1,
    )


def compose_softplus_cubic(
    inner: MixedIntervalPolynomial,
    region: IntervalRep,
    softplus_enclosure: ElementwiseEnclosureGeneratingFunction,
    supplied_range: IntervalRep | None = None,
) -> MixedIntervalPolynomial:
    """1D u=c+g*z+h*z²+A*z³, with fixed c/g/h and interval A.

    In exact arithmetic the cubic quotient is
    s*A + k*(2*g*w + z*w²) + R3(c,u)*v³, where w=h+A*z and
    v=g+z*w. All signs of z/A/v are allowed. Floating-point fixed
    coefficients retain the same limitations as quadratic composition.
    """
    c, g, h = inner.real_coeffs[:3]
    z = region[0]
    a = (
        inner.interval_coeffs[0]
        if inner.num_interval_coeffs
        else ia.zeros(c.shape, dtype=c.dtype, like=inner.interval_coeffs)
    )
    domain = ia.add(
        _point(c, like=a),
        ia.add(
            ia.multiply_interval_by_point(z, g),
            ia.add(
                ia.multiply_interval_by_point(ia.power(z, 2), h), ia.multiply(a, ia.power(z, 3))
            ),
        ),
    )
    domain = _hull(domain, _point(c, like=a))
    if supplied_range is not None:
        domain = _hull(domain, supplied_range)
    outer = _elemental(c, domain, softplus_enclosure, degree=3)
    s, k = outer.real_coeffs[1:3]
    w = ia.add(_point(h, like=a), ia.multiply(a, z))
    v = ia.add(_point(g, like=a), ia.multiply(z, w))
    cross = ia.add(ia.multiply_interval_by_point(w, 2 * g), ia.multiply(z, ia.power(w, 2)))
    top = ia.add(
        ia.add(ia.multiply_interval_by_point(a, s), ia.multiply_interval_by_point(cross, k)),
        ia.multiply(outer.interval_coeffs[0], ia.power(v, 3)),
    )
    return MixedIntervalPolynomial.create(
        real_coeffs=jnp.stack((outer.real_coeffs[0], s * g, s * h + k * g * g)),
        interval_coeffs=ia.map_structure(lambda x: x[None], top),
        dim=1,
    )


def compose_softplus_secant(inner, region, softplus_enclosure):
    """Multivariate quadratic transfer; fixed coefficients remain native JAX.

    For u=c+l+q, sp(u)=sp(c)+s*l+P*l*l+D*q in exact reals.
    P bounds the remainder on c+l; monotonicity of the secant in both
    arguments bounds D. Native secants are not directed-rounded: the usual
    elemental/underflow limitations remain, with no extra ULP padding.
    """
    c, g, a, linear, full, pairs = _quadratic_parts(inner, region)
    outer = _elemental(c, _hull(_point(c, like=inner.interval_coeffs), linear), softplus_enclosure)
    p = ia.intersect(
        outer.interval_coeffs[0],
        ia.from_endpoints(jnp.zeros_like(c), jnp.full_like(c, 0.125), like=outer.interval_coeffs),
    )
    d = ia.from_endpoints(
        softplus_secant(ia.lower(linear), ia.lower(full)),
        softplus_secant(ia.upper(linear), ia.upper(full)),
        like=a,
    )
    i, j = (jnp.asarray(x) for x in zip(*pairs, strict=False))
    curve = ia.multiply_interval_by_point(ia.multiply_interval_by_point(p, g[i]), g[j])
    factor = jnp.where(i == j, 1, 2).reshape((-1,) + (1,) * c.ndim)
    top = ia.add(ia.multiply_interval_by_point(curve, factor), ia.multiply(d, a))
    # Convexity gives R >= s*q. Hull signed cross terms, retaining the
    # transfer upper bound on squares. These are alternative whole boxes,
    # not coefficientwise intersections of unrelated representations.
    base = ia.multiply_interval_by_point(a, outer.real_coeffs[1])
    diag = (i == j).reshape((-1,) + (1,) * c.ndim)
    alternative = ia.from_endpoints(
        jnp.where(
            diag,
            jnp.minimum(ia.lower(base), ia.upper(top)),
            jnp.minimum(ia.lower(base), ia.lower(top)),
        ),
        jnp.where(diag, ia.upper(top), jnp.maximum(ia.upper(base), ia.upper(top))),
        like=top,
    )
    # One decision per scalar output, never independent coefficient clipping.
    extent = jnp.maximum(jnp.abs(ia.lower(region)), jnp.abs(ia.upper(region)))
    extent = extent.reshape(
        (region.shape[0],) + (1,) * (c.ndim + 1 - region.ndim) + region.shape[1:]
    )
    scale = jnp.max(extent, axis=0)
    extent = extent / jnp.where(scale == 0, 1, scale)
    weight = extent[i] * extent[j]
    choose = jnp.sum((ia.upper(alternative) - ia.lower(alternative)) * weight, axis=0) < jnp.sum(
        (ia.upper(top) - ia.lower(top)) * weight, axis=0
    )
    top = ia.map_structure(lambda new, old: jnp.where(choose, new, old), alternative, top)
    fixed = jnp.concatenate((outer.real_coeffs[:1], outer.real_coeffs[1] * inner.real_coeffs[1:]))
    return MixedIntervalPolynomial.create(fixed, top, dim=region.shape[0])


def compose_softplus(
    inner, region, *, degree, dim, supplied_range=None, elemental_provider=softplus_enclosure
):
    """Return a specialized enclosure, or None for the generic polynomial path."""
    if inner.basis != "monomial":
        return None
    match degree, dim, inner.num_real_coeffs, inner.num_interval_coeffs:
        case 3, 1, 3, 0 | 1:
            return compose_softplus_cubic(inner, region, elemental_provider, supplied_range)
        case 2, 1, 2, 1:
            elemental_region = softplus_cheap_argument_range(inner, region, supplied_range)
            outer = jax.vmap(elemental_provider, in_axes=(0, 0, None), out_axes=1)(
                inner.real_coeffs[0], elemental_region, degree
            )
            return compose_softplus_cheap(outer, inner, region)
        case 2, dimensions, fixed, top if (
            dimensions > 1
            and fixed == dimensions + 1
            and top in (0, dimensions * (dimensions + 1) // 2)
        ):
            return compose_softplus_secant(inner, region, elemental_provider)
        case _:
            return None


COMPOSITION = CompositionSpec(
    "softplus",
    "softplus_cheap",
    ((2, ANY_DIMENSION), (3, 1)),
    compose_softplus,
    (np.dtype("float32"), np.dtype("float64")),
)
