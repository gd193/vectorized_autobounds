"""Prepared polynomial data and interval representation handling."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.polynomial_layout import quadratic_layout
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


def _normalize_quadratic(inner):
    """Move fixed quadratic terms into point intervals and pad lower degrees."""
    dim = inner.dim
    n = dim * (dim + 1) // 2
    converted = MixedIntervalPolynomial.create(
        inner.real_coeffs, ia.convert(inner.interval_coeffs, Interval), dim=dim
    )
    if converted.num_interval_coeffs:
        return converted
    padded = jnp.pad(
        converted.real_coeffs,
        ((0, dim + 1 + n - converted.num_real_coeffs),) + ((0, 0),) * len(converted.data_shape),
    )
    return MixedIntervalPolynomial.create(padded[: dim + 1], _point(padded[dim + 1 :]), dim=dim)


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
    offset: IntervalRep | None
    i: jax.Array | None
    j: jax.Array | None
    diagonal: jax.Array | None
    weights: jax.Array | None


def _broadcast_region(region, center, dim):
    shape = (dim,) + (1,) * (center.ndim + 1 - region.ndim) + region.shape[1:]
    return ia.map_structure(lambda x: x.reshape(shape), region)


def parts(inner, region, supplied_range, *, degree, transfer, endpoints=False):
    """Normalize stored coefficients and admit the supplied range exactly once."""
    if region.ndim < 1 or region.shape[0] != inner.dim:
        raise ValueError("Polynomial and region dimensions must match")
    if transfer == "generic":
        storage = inner.interval_coeffs
        if isinstance(storage, ScalarRadius):
            inner = MixedIntervalPolynomial(
                inner.real_coeffs,
                ia.scalar_radius_expand(storage),
                dim=inner.dim,
                basis=inner.basis,
            )
        if isinstance(region, ScalarRadius):
            region = ia.scalar_radius_expand(region)
        if isinstance(supplied_range, ScalarRadius):
            supplied_range = ia.scalar_radius_expand(supplied_range)
        c = inner[0]
        if ia.is_interval(c):
            c = ia.lower(c)
        U = ipoly.enclose_in_trust_region(inner, region, 0).interval_coeffs[0]
        if supplied_range is not None:
            U = ia.intersect(U, ia.convert(supplied_range, type(U)))
        return Parts(
            inner,
            region,
            c,
            None,
            inner.interval_coeffs,
            None,
            U,
            None,
            None,
            None,
            None,
            None,
        )

    if degree != 2 and (degree, inner.dim) != (3, 1):
        raise ValueError("Specialized parts require degree 2 or degree 3 in dimension 1")
    if endpoints:
        inner = _normalize_quadratic(inner)
        region = ia.convert(region, Interval)
    dim = inner.dim
    c = inner.real_coeffs[0]
    z = _broadcast_region(region, c, dim)
    axes, pairs = quadratic_layout(dim)
    g = jnp.stack([inner.real_coeffs[1 + axes.index(i)] for i in range(dim)])
    a = inner.interval_coeffs
    i, j = (jnp.asarray(indices) for indices in zip(*pairs, strict=True))
    diagonal = (i == j).reshape((-1,) + (1,) * c.ndim)
    extent = jnp.maximum(jnp.abs(ia.lower(z)), jnp.abs(ia.upper(z)))
    scale = jnp.max(extent, axis=0)
    # Normalizing every extent by the same scale leaves ordering invariant in
    # exact arithmetic and avoids overflow in the score. Match Phase 1 ordering.
    extent = extent / jnp.where(scale == 0, 1, scale)
    if degree == 3:
        h = inner.real_coeffs[2]
        if not inner.num_interval_coeffs:
            a = ia.zeros((1, *c.shape), dtype=c.dtype, like=a)
        offset = ia.multiply_interval_by_point(z[0], g[0])
        V = ia.add(_point(c, like=a), offset)
        U = ia.add(
            _point(c, like=a),
            ia.add(
                offset,
                ia.add(
                    ia.multiply_interval_by_point(ia.power(z[0], 2), h),
                    ia.multiply(a[0], ia.power(z[0], 3)),
                ),
            ),
        )
        weights = extent**3
    else:
        if not inner.num_interval_coeffs:
            a = ia.zeros((len(pairs), *c.shape), dtype=c.dtype, like=a)
        offset = ia.sum(ia.multiply_interval_by_point(z, g), axis=0)
        V = ia.add(_point(c, like=a), offset)
        cross, squares = ia.multiply(z[i], z[j]), ia.power(z[i], 2)
        monomial = ia.map_structure(lambda sq, cr: jnp.where(diagonal, sq, cr), squares, cross)
        U = ia.add(V, ia.sum(ia.multiply(a, monomial), axis=0))
        weights = extent[i] * extent[j]
    if supplied_range is not None:
        U = ia.intersect(U, ia.convert(supplied_range, type(U)))
    return Parts(inner, region, c, g, a, V, U, offset, i, j, diagonal, weights)
