"""Shared JAX quadratic transfer, registration, layouts and elemental evaluation."""

import functools

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, JaxComposition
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


def _check_dimensions(inner, region, dim):
    if inner.dim != dim or region.ndim < 1 or region.shape[0] != dim:
        raise ValueError("Polynomial, composition and region dimensions must match")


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


def _restore_quadratic_storage(top, storage):
    """Restore compact radii using the original vector axis exactly once."""
    if isinstance(storage, ScalarRadius):
        return ia.scalar_radius_compact(
            ia.convert(top, MidpointRadius), vector_axis=storage.vector_axis
        )
    return ia.convert(top, type(storage))


def _quadratic_parts(inner, region):
    """Center, linear and packed quadratic coefficients, and the linear/full input ranges."""
    dim = inner.dim
    _check_dimensions(inner, region, dim)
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


def _elemental(c, domain, enclosure, degree=2):
    """Production scalar enclosure at centers c over domain, any trailing batch shape."""

    def one(x, lo, hi):
        return enclosure(x, ia.from_endpoints(lo, hi, like=domain), degree)

    out = jax.vmap(one, out_axes=1)(
        c.reshape(-1), ia.lower(domain).reshape(-1), ia.upper(domain).reshape(-1)
    )
    if out.dim != 1:
        raise ValueError("Elemental providers must return a polynomial with dim=1")
    top = ia.map_structure(lambda x: x.reshape(1, *c.shape), out.interval_coeffs)
    if isinstance(top, ScalarRadius):
        top = ia.scalar_radius_compact(
            ia.scalar_radius_expand(top), vector_axis=-1 if c.ndim else None
        )
    return MixedIntervalPolynomial.create(
        out.real_coeffs.reshape(degree, *c.shape),
        top,
        dim=1,
    )


def compose_quadratic_transfer(
    inner,
    region,
    *,
    degree,
    dim,
    supplied_range=None,
    elemental_provider,
    derivative_range,
    secant_range=None,
):
    """Transfer a scalar quadratic enclosure through u=c+l+q.

    In exact reals, f(u)=f(c)+f'(c)*l+Q*l²+D*q. Q is enclosed on
    hull({c}, range(c+l)); D is a derivative range on hull(range(c+l),
    range(u)). Packing l² gives B_ij=gamma_ij*Q*g_i*g_j+D*A_ij.
    The derivative callback takes absolute lower/upper endpoints and returns
    an Interval. An optional secant_range(linear, full) callback bounds the
    same D using both path ranges, and is intersected with the derivative
    bound. supplied_range independently encloses the actual argument; intersect it
    with the polynomial range (AutoBound Definitions 4 and 10).
    Unsupported coefficient layouts decline to generic composition.
    """
    _check_dimensions(inner, region, dim)
    if (
        inner.basis != "monomial"
        or degree != 2
        or inner.num_real_coeffs != dim + 1
        or inner.num_interval_coeffs not in (0, dim * (dim + 1) // 2)
    ):
        return None
    c, g, a, linear, full, pairs = _quadratic_parts(inner, region)
    if supplied_range is not None:
        full = ia.intersect(full, ia.convert(supplied_range, type(full)))
    outer = _elemental(c, _hull(_point(c, like=inner.interval_coeffs), linear), elemental_provider)
    span = _hull(linear, full)
    slope = derivative_range(ia.lower(span), ia.upper(span))
    d = ia.from_endpoints(slope.lower, slope.upper, like=a)
    if secant_range is not None:
        d = ia.intersect(d, secant_range(linear, full))
    i, j = (jnp.asarray(x) for x in zip(*pairs, strict=False))
    curve = ia.multiply_interval_by_point(
        ia.multiply_interval_by_point(outer.interval_coeffs[0], g[i]), g[j]
    )
    factor = jnp.where(i == j, 1, 2).reshape((-1,) + (1,) * c.ndim)
    top = ia.add(ia.multiply_interval_by_point(curve, factor), ia.multiply(d, a))
    fixed = jnp.concatenate((outer.real_coeffs[:1], outer.real_coeffs[1] * inner.real_coeffs[1:]))
    return MixedIntervalPolynomial.create(fixed, top, dim=inner.dim)


def bounded_gate_secant_range(linear, full, *, derivative_upper):
    """Bound secants of f(x)=x*h(x) when 0<=h<=1 and 0<=h'<=K.

    For v on the linear path and u on the full path,
    (f(u)-f(v))/(u-v) = h(u)+v*(h(u)-h(v))/(u-v).
    Thus [0,1]+linear*[0,K] encloses the secant, including its derivative
    limit at u=v. The full range is unrestricted. derivative_upper must be
    an upper bound after conversion to the working dtype.
    """
    lo = ia.lower(linear)
    zero, one = jnp.zeros_like(lo), jnp.ones_like(lo)
    gate = ia.from_endpoints(zero, one, like=linear)
    slope = ia.from_endpoints(zero, jnp.full_like(lo, derivative_upper), like=linear)
    # Constant last avoids an observed XLA simplification of the add residual.
    return ia.add(ia.multiply(linear, slope), gate)


def quadratic_compositions(
    derivative_range, *, gate_derivative_upper: float | None = None
) -> tuple[JaxComposition, ...]:
    """Register the shared transfer under each activation composition selector."""
    secant_range = (
        None
        if gate_derivative_upper is None
        else functools.partial(bounded_gate_secant_range, derivative_upper=gate_derivative_upper)
    )
    compose = functools.partial(
        compose_quadratic_transfer, derivative_range=derivative_range, secant_range=secant_range
    )
    return tuple(
        JaxComposition(algorithm, ((2, ANY_DIMENSION),), compose)
        for algorithm in ("standard", "softplus_cheap", "specialized")
    )


def compose_monotone_quadratic(
    inner,
    region,
    *,
    degree,
    dim,
    supplied_range=None,
    elemental_provider,
    function,
    coefficient_bounds,
    secant_bounds,
    positive_domain=False,
):
    """Degree-two exp/log transfer with fixed native constant and gradient.

    Actual u lies in both its polynomial and supplied_range; the latter need
    not enclose fictitious members of the coefficient box. Bound curvature on
    c+l and the secant on (c+l,u), then assemble Q*l²+S*q. Log additionally
    requires the auxiliary linear path to be positive. Finite-normal helpers
    preserve the prototype's arithmetic restrictions, not a rounding proof.
    """
    from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients

    _check_dimensions(inner, region, dim)
    if degree != 2 or inner.basis != "monomial" or inner.degree > 2:
        return None
    if inner.num_interval_coeffs and inner.num_real_coeffs != dim + 1:
        return None
    storage = inner.interval_coeffs
    inner = _normalize_quadratic(inner)
    region = ia.convert(region, Interval)
    if supplied_range is not None:
        supplied_range = ia.convert(supplied_range, Interval)
    c, g, a, linear, full, pairs = _quadratic_parts(inner, region)
    if supplied_range is not None:
        full = ia.intersect(full, ia.convert(supplied_range, type(full)))
    full = _hull(full, _point(c, like=full))
    native = native_coefficients(function, c, 2)
    fixed = jnp.concatenate((native[:1], native[1] * inner.real_coeffs[1:]))
    q0 = coefficient_bounds(c, ia.lower(linear), ia.upper(linear), 2)
    q = ia.from_endpoints(q0.lower, q0.upper, like=a)
    left = secant_bounds(ia.lower(linear), ia.lower(full))
    right = secant_bounds(ia.upper(linear), ia.upper(full))
    slope = ia.from_endpoints(
        right.lower if positive_domain else left.lower,
        left.upper if positive_domain else right.upper,
        like=a,
    )
    i, j = (jnp.asarray(x) for x in zip(*pairs, strict=False))
    mul, add = ia.multiply_finite_normal, ia.add_finite_normal
    curve = mul(mul(q, _point(g[i], like=a)), _point(g[j], like=a))
    factor = jnp.where(i == j, 1, 2).astype(c.dtype).reshape((-1,) + (1,) * c.ndim)
    top = add(mul(curve, _point(factor, like=a)), mul(slope, a))
    # Zero gradient needs only the center-to-actual secant.
    center_slope = coefficient_bounds(c, ia.lower(full), ia.upper(full), 1)
    zero_top = mul(ia.from_endpoints(center_slope.lower, center_slope.upper, like=a), a)
    top = ia.map_structure(lambda x, y: jnp.where(jnp.all(g == 0, axis=0), y, x), top, zero_top)
    normal = ia.is_normal_or_zero
    valid = jnp.all(normal(inner.real_coeffs), axis=0) & jnp.all(normal(fixed), axis=0)
    valid &= (native[1] > 0) & normal(native[1])
    valid &= jnp.all((g == 0) | (jnp.abs(native[1] * g) >= jnp.finfo(c.dtype).tiny), axis=0)
    valid &= jnp.all(
        normal(ia.lower(a)) & normal(ia.upper(a)) & (ia.lower(a) <= ia.upper(a)), axis=0
    )
    zl, zu = ia.endpoints(region)
    box_valid = jnp.all(normal(zl) & normal(zu) & (zl <= 0) & (zu >= 0), axis=0)
    box_valid = box_valid.reshape((1,) * (c.ndim - box_valid.ndim) + box_valid.shape)
    valid &= box_valid & jnp.isfinite(ia.lower(full)) & jnp.isfinite(ia.upper(full))
    valid &= ia.lower(full) <= ia.upper(full)
    if positive_domain:
        valid &= (ia.lower(full) > 0) & (ia.lower(linear) > 0)
    top = ia.map_structure(lambda x: jnp.where(valid, x, jnp.nan), top)
    top = _restore_quadratic_storage(top, storage)
    return MixedIntervalPolynomial.create(fixed, top, dim=dim)


def monotone_quadratic_compositions(
    function, coefficient_bounds, secant_bounds, *, positive_domain=False
):
    return (
        JaxComposition(
            "specialized",
            ((2, ANY_DIMENSION),),
            functools.partial(
                compose_monotone_quadratic,
                function=function,
                coefficient_bounds=coefficient_bounds,
                secant_bounds=secant_bounds,
                positive_domain=positive_domain,
            ),
        ),
    )
