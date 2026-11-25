"""Prepared polynomial data and interval representation handling."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.primitives.composition import (
    range_rule,
    supports_coefficient_layout,
    working_coefficient_layout,
)
from jnp_bounds.types import (
    Interval,
    IntervalRep,
    MidpointRadius,
    MixedIntervalPolynomial,
    ScalarRadius,
)


def _point(x, *, like=None):
    return ia.from_point(x, like=like)


def _hull(a: IntervalRep, b: IntervalRep) -> IntervalRep:
    return ia.from_endpoints(
        jnp.minimum(ia.lower(a), ia.lower(b)), jnp.maximum(ia.upper(a), ia.upper(b)), like=a
    )


def quadratic_value(c, g, a, z):
    """Finite-normal evaluation of a point-coefficient quadratic."""
    add, mul = ia.add_finite_normal, ia.multiply_finite_normal
    return add(c, add(mul(g, z), mul(a, ia.square_finite_normal(z))))


def quadratic_range(c, g, a, z):
    """Outward hull of a scalar quadratic family from endpoints and vertices."""
    al, au = ia.endpoints(a)
    zl, zu = map(_point, ia.endpoints(z))
    a = _point(jnp.stack((al, au)))
    c, g = _point(c), _point(g)
    add, mul = ia.add_finite_normal, ia.multiply_finite_normal

    boundary = _hull(quadratic_value(c, g, a, zl), quadratic_value(c, g, a, zu))
    two_a = mul(a, _point(jnp.full_like(a.lower, 2)))
    dl, du = add(g, mul(two_a, zl)), add(g, mul(two_a, zu))
    possible = ((dl.lower <= 0) & (du.upper >= 0)) | ((dl.upper >= 0) & (du.lower <= 0))
    active = jnp.stack((al > 0, au < 0))
    safe_a = _point(jnp.where(active, a.lower, 1))
    divisor = mul(_point(jnp.full_like(a.lower, 4)), safe_a)
    vertex = add(
        c, ia.negative(mul(ia.square_finite_normal(g), ia.reciprocal_finite_normal(divisor)))
    )
    lo = jnp.where(
        active & possible & (a.lower > 0), jnp.minimum(boundary.lower, vertex.lower), boundary.lower
    )
    hi = jnp.where(
        active & possible & (a.upper < 0), jnp.maximum(boundary.upper, vertex.upper), boundary.upper
    )
    resolved = jnp.all(
        jnp.isfinite(boundary.lower)
        & jnp.isfinite(boundary.upper)
        & (
            ~active
            | (
                jnp.isfinite(dl.lower)
                & jnp.isfinite(dl.upper)
                & jnp.isfinite(du.lower)
                & jnp.isfinite(du.upper)
            )
        )
        & (~(active & possible) | (jnp.isfinite(vertex.lower) & jnp.isfinite(vertex.upper))),
        axis=0,
    )
    # The vertex computation can overflow even when direct box evaluation
    # remains finite. Use the checked termwise enclosure on unresolved lanes.
    vertex_range = Interval(lo[0], hi[1])

    def recover(_):
        z = Interval(zl.lower, zu.upper)
        box = ia.add(
            c,
            ia.add(
                ia.multiply_interval_by_point(z, g.lower),
                ia.multiply(Interval(al, au), ia.power(z, 2)),
            ),
        )
        return Interval(
            jnp.where(resolved, vertex_range.lower, box.lower),
            jnp.where(resolved, vertex_range.upper, box.upper),
        )

    return jax.lax.cond(jnp.all(resolved), lambda _: vertex_range, recover, operand=None)


def _normalize(inner, degree, representation):
    """Read the canonical fixed and interval blocks from stored coefficients."""
    dim = inner.dim
    fixed, count = working_coefficient_layout(dim, degree)
    stored = inner.num_real_coeffs, inner.num_interval_coeffs
    if not supports_coefficient_layout(stored, (fixed, count)):
        raise ValueError("Unsupported stored coefficient layout")
    real, top = inner.real_coeffs, inner.interval_coeffs
    if not stored[1]:
        real = jnp.pad(real, ((0, fixed + count - stored[0]),) + ((0, 0),) * len(inner.data_shape))
        real, top = real[:fixed], _point(real[fixed:], like=top)
    if representation is not None:
        top = ia.convert(top, representation)
    return MixedIntervalPolynomial.create(real, top, dim=dim)


def restore_storage(top, storage):
    """Restore compact radii using the original vector axis exactly once."""
    if isinstance(storage, ScalarRadius):
        if isinstance(top, ScalarRadius) and top.vector_axis == storage.vector_axis:
            return top
        aligned = (
            ia.scalar_radius_expand(top)
            if isinstance(top, ScalarRadius)
            else ia.convert(top, MidpointRadius)
        )
        return ia.scalar_radius_compact(aligned, vector_axis=storage.vector_axis)
    return ia.convert(top, type(storage))


@dataclass(frozen=True)
class Parts:
    inner: MixedIntervalPolynomial
    region: IntervalRep
    c: jax.Array
    g: jax.Array | None
    a: IntervalRep
    V: IntervalRep | None
    U: IntervalRep
    natural_range: IntervalRep
    offset: IntervalRep | None
    i: jax.Array | None
    j: jax.Array | None
    diagonal: jax.Array | None
    weights: jax.Array | None


def _broadcast_region(region, center, dim):
    shape = (dim,) + (1,) * (center.ndim + 1 - region.ndim) + region.shape[1:]
    return ia.map_structure(lambda x: x.reshape(shape), region)


def _shared_range(inner, region, c, g, offset, V, i, j, diagonal):
    degree, dim = inner.degree, inner.dim
    a = inner.interval_coeffs
    z = _broadcast_region(region, c, dim)
    rule = range_rule(dim, degree)
    if rule == "quadratic_extrema":
        return restore_storage(quadratic_range(c, g[0], a[0], z[0]), a[0])
    if rule == "quadratic_box":
        cross, squares = ia.multiply(z[i], z[j]), ia.power(z[i], 2)
        monomial = ia.map_structure(lambda sq, cr: jnp.where(diagonal, sq, cr), squares, cross)
        return ia.add(V, ia.sum(ia.multiply(a, monomial), axis=0))
    if rule == "scalar_cubic":
        return ia.add(
            _point(c, like=a),
            ia.add(
                offset,
                ia.add(
                    ia.multiply_interval_by_point(ia.power(z[0], 2), inner.real_coeffs[2]),
                    ia.multiply(a[0], ia.power(z[0], 3)),
                ),
            ),
        )
    # Independent monomial hulls, as in the Warp polynomial reader.
    return ipoly.enclose_in_trust_region(inner, region, 0).interval_coeffs[0]


def parts(inner, region, supplied_range, *, degree, transfer, representation=None):
    """Normalize the working layout and evaluate its admitted range once."""
    dim = inner.dim
    if region.ndim < 1 or region.shape[0] != dim:
        raise ValueError("Polynomial and region dimensions must match")
    if transfer != "generic" and degree != 2 and (degree, dim) != (3, 1):
        raise ValueError("Specialized parts require degree 2 or degree 3 in dimension 1")
    stored = inner.num_real_coeffs, inner.num_interval_coeffs
    target = working_coefficient_layout(dim, degree)
    normalized = inner.basis == "monomial" and supports_coefficient_layout(stored, target)
    if not normalized and transfer != "generic":
        raise ValueError("Unsupported stored coefficient layout")
    if normalized:
        inner = _normalize(inner, degree, representation if transfer != "generic" else None)
    if transfer == "generic":
        storage = inner.interval_coeffs
        if isinstance(storage, ScalarRadius):
            inner = MixedIntervalPolynomial(
                inner.real_coeffs,
                ia.scalar_radius_expand(storage),
                dim=dim,
                basis=inner.basis,
            )
        if isinstance(region, ScalarRadius):
            region = ia.scalar_radius_expand(region)
        if isinstance(supplied_range, ScalarRadius):
            supplied_range = ia.scalar_radius_expand(supplied_range)
    elif representation is not None:
        region = ia.convert(region, representation)

    c = inner[0]
    if ia.is_interval(c):
        c = ia.lower(c)
    a = inner.interval_coeffs
    g = V = offset = i = j = diagonal = weights = None
    if normalized and range_rule(dim, degree) != "monomial_box":
        z = _broadcast_region(region, c, dim)
        axes, pairs = quadratic_layout(dim)
        g = jnp.stack([inner.real_coeffs[1 + axes.index(axis)] for axis in range(dim)])
        i, j = (jnp.asarray(indices) for indices in zip(*pairs, strict=True))
        diagonal = (i == j).reshape((-1,) + (1,) * c.ndim)
        offset = (
            ia.multiply_interval_by_point(z[0], g[0])
            if dim == 1
            else ia.sum(ia.multiply_interval_by_point(z, g), axis=0)
        )
        V = ia.add(_point(c, like=a), offset)
        if transfer != "generic":
            extent = jnp.maximum(jnp.abs(ia.lower(z)), jnp.abs(ia.upper(z)))
            scale = jnp.max(extent, axis=0)
            # A common positive scale leaves ordering invariant and prevents score overflow.
            scale = jnp.where(scale == 0, 1, scale)
            _, exponent = jnp.frexp(scale)
            limits = jnp.finfo(scale.dtype)
            normal = (scale >= limits.tiny) & (exponent <= -limits.minexp)
            factor = jnp.ldexp(jnp.ones_like(scale), -jnp.where(normal, exponent, 0))
            extent = jnp.where(normal, extent * factor, extent / scale)
            weights = extent**3 if degree == 3 else extent[i] * extent[j]
        natural = _shared_range(inner, region, c, g, offset, V, i, j, diagonal)
    else:
        natural = ipoly.enclose_in_trust_region(inner, region, 0).interval_coeffs[0]
    U = (
        natural
        if supplied_range is None
        else ia.intersect(natural, ia.convert(supplied_range, type(natural)))
    )
    return Parts(inner, region, c, g, a, V, U, natural, offset, i, j, diagonal, weights)
