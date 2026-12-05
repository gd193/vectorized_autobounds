"""Warp entry points used by the rest of jnp_bounds."""

from math import prod

import jax.numpy as jnp
import warp as wp

from jnp_bounds.primitives.composition import (
    supports_coefficient_layout,
    working_coefficient_layout,
)
from jnp_bounds.types import Interval
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

from .common.io.enclosures import value_range_layout
from .common.io.intervals import interval_codec
from .orchestration import build_composition_kernel as build_composition_kernel
from .orchestration import build_cubic_bound_kernel as build_cubic_bound_kernel
from .orchestration import build_enclosure_kernel as build_enclosure_kernel
from .orchestration import build_quadratic_distance_kernel as build_quadratic_distance_kernel
from .orchestration import build_ray_roots_kernel as build_ray_roots_kernel
from .orchestration import build_stage_kernel as build_stage_kernel
from .registry import get_enclosure as get_enclosure


def _region_columns(lower, upper, shape):
    """(outputs per region column, lower, upper) as [D, columns] buffers.

    A region shared by every output stays one column; otherwise it is
    broadcast over the coefficient data shape.
    """
    dim, batch = lower.shape[0], prod(shape)
    if prod(lower.shape[1:]) == 1:
        return batch, lower.reshape(dim, 1), upper.reshape(dim, 1)
    if shape and lower.shape[1:] == (*shape[:-1], 1):
        return shape[-1], lower.reshape(dim, -1), upper.reshape(dim, -1)
    region_shape = (dim,) + (1,) * (len(shape) + 1 - lower.ndim) + lower.shape[1:]
    return 1, *(
        jnp.broadcast_to(z.reshape(region_shape), (dim, *shape)).reshape(dim, batch)
        for z in (lower, upper)
    )


STAGE_DIMENSIONS = (1, 2, 3)
PRODUCT_DEGREES = (1, 2)
RANGE_DEGREES = (1, 2, 3)


def _degree(poly):
    try:
        return poly.degree
    except KeyError, ValueError:
        return None


def _readable(poly, degree: int) -> bool:
    """Whether stage readers load poly in the layout of degree: a monomial f32/f64
    non-point of at most that degree, with intervals exactly in the top block or none."""
    fixed = dim_degree_to_coeff_len_cache[(poly.dim, degree - 1)]
    layout = (fixed, dim_degree_to_coeff_len_cache[(poly.dim, degree)] - fixed)
    own = _degree(poly)
    return (
        poly.basis == "monomial"
        and poly.dtype in (jnp.dtype("float32"), jnp.dtype("float64"))
        and own is not None
        and 0 < own <= degree
        and supports_coefficient_layout((poly.num_real_coeffs, poly.num_interval_coeffs), layout)
    )


def _operand(poly, codec, width: int):
    """Coefficient buffers as [coefficients, width], and their stored layout."""
    layout = (poly.num_real_coeffs, poly.num_interval_coeffs)
    if not layout[1]:
        return (poly.real_coeffs.reshape(layout[0], width),), layout
    arrays = (poly.real_coeffs, *codec.components(poly.interval_coeffs))
    return tuple(v.reshape(v.shape[0], width) for v in arrays), layout


def _region_components(codec, region):
    if type(region) is not codec.representation:
        raise TypeError("Region must use the coefficient interval representation")
    return codec.components(region)


def _region_storage(codec, region, shape, *, batched=False):
    """Align the region buffers with their query columns."""
    lo, hi = _region_components(codec, region)
    if batched:
        return prod(shape[1:]), lo.T, hi.T
    return _region_columns(lo, hi, shape)


def supported_product(a, b, degree: int) -> bool:
    """Whether multiply_enclosures accepts the operands. Data shapes must match,
    or one operand is a single column shared by every output."""
    if degree not in PRODUCT_DEGREES or a.dim not in STAGE_DIMENSIONS or a.dim != b.dim:
        return False
    if a.dtype != b.dtype or type(a.interval_coeffs) is not type(b.interval_coeffs):
        return False
    shape = a.data_shape if prod(b.data_shape) == 1 else b.data_shape
    return all(
        _readable(x, degree) and (x.data_shape == shape or prod(x.data_shape) == 1) for x in (a, b)
    )


def multiply_enclosures(a, b, region, *, degree):
    """Elementwise product of two enclosures over an offset region; JAX only reshapes.

    Operands stay in their stored layouts and one-column operands are shared,
    so no normalized or broadcast operand copy is materialized.
    """
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.types import MixedIntervalPolynomial

    from .common.composition import product_stage

    dim = a.dim
    if b.dim != dim or region.ndim < 1 or region.shape[0] != dim:
        raise ValueError("Polynomial and region dimensions must match")
    if not supported_product(a, b, degree):
        raise ValueError("Unsupported Warp product operands; check supported_product first")
    ia.validate(region)
    if region.dtype != a.dtype:
        raise TypeError("Coefficients and region must share a dtype")
    shape = jnp.broadcast_shapes(a.data_shape, b.data_shape)
    batch = prod(shape)
    codec = interval_codec(type(a.interval_coeffs))
    region_features, zl, zu = _region_storage(codec, region, shape)
    (arrays_a, layout_a), (arrays_b, layout_b) = (
        _operand(x, codec, prod(x.data_shape)) for x in (a, b)
    )
    kernel = build_stage_kernel(
        product_stage(wp.dtype_from_jax(a.dtype), dim, degree),
        a.dtype,
        dim,
        batch,
        (layout_a, layout_b),
        (("shared", batch // prod(a.data_shape)), ("shared", batch // prod(b.data_shape))),
        ("shared", region_features),
        interval_representation=codec.representation,
    )
    r, lo, hi = kernel(zl, zu, *arrays_a, *arrays_b)
    return MixedIntervalPolynomial(
        r.reshape(r.shape[0], *shape),
        codec.rebuild(lo.reshape(lo.shape[0], *shape), hi.reshape(hi.shape[0], *shape)),
        dim=dim,
    )


def supported_range(poly) -> bool:
    """Whether polynomial_range accepts poly, at its own degree."""
    degree = _degree(poly)
    return poly.dim in STAGE_DIMENSIONS and degree in RANGE_DEGREES and _readable(poly, degree)


def polynomial_range(poly, lower, upper, *, batched=False):
    """Interval range of each coefficient column over an offset box; JAX only reshapes.

    Box endpoints are [D] (or [D, ...] broadcasting over the data shape), or
    [B, D] with batched=True: every column over every box, [B, *data_shape],
    without broadcasting the polynomial.
    """
    from .common.degree_reduction import range_stage

    if lower.shape != upper.shape or lower.ndim < 1 or (batched and lower.ndim != 2):
        raise ValueError("Box endpoints must match, as [B, D] when batched")
    dim = poly.dim
    if (lower.shape[-1] if batched else lower.shape[0]) != dim:
        raise ValueError("Polynomial and box dimensions must match")
    if not supported_range(poly):
        raise ValueError("Unsupported Warp range polynomial; check supported_range first")
    if lower.dtype != poly.dtype or upper.dtype != poly.dtype:
        raise TypeError("Coefficients and box must share a dtype")
    shape, columns = poly.data_shape, prod(poly.data_shape)
    codec = interval_codec(type(poly.interval_coeffs))
    if batched:
        batch, poly_columns, region = (
            lower.shape[0] * columns,
            ("tiled", columns),
            ("shared", columns),
        )
        zl, zu = lower.T, upper.T
    else:
        region_features, zl, zu = _region_columns(lower, upper, shape)
        batch, poly_columns, region = columns, ("shared", 1), ("shared", region_features)
    arrays, layout = _operand(poly, codec, columns)
    kernel = build_stage_kernel(
        range_stage(wp.dtype_from_jax(poly.dtype), dim, _degree(poly)),
        poly.dtype,
        dim,
        batch,
        (layout,),
        (poly_columns,),
        region,
        interval_representation=codec.representation,
        region_representation=Interval,
    )
    lo, hi = kernel(zl, zu, *arrays)
    out_shape = (lower.shape[0], *shape) if batched else shape
    return codec.rebuild(lo.reshape(out_shape), hi.reshape(out_shape))


def compose_enclosure(
    plan,
    inner,
    region,
    *,
    batched=False,
    bias=None,
    supplied_range=None,
    return_value_range=False,
):
    """Launch the plan using coefficient-major input buffers and the input codec."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
    from jnp_bounds.types import MixedIntervalPolynomial

    composition = plan.composition
    degree = composition.degree
    # Metadata-only checks run while constructing/tracing the call. No validation
    # kernels or device-side dispatch are introduced at the FFI boundary.
    if inner.basis != "monomial":
        raise NotImplementedError("Warp composition requires monomial coefficients")
    ia.validate(inner.interval_coeffs)
    ia.validate(region)
    if inner.real_coeffs.ndim < 1 or inner.interval_coeffs.ndim < 1:
        raise ValueError("Polynomial coefficients require a leading coefficient axis")
    if inner.real_coeffs.shape[1:] != inner.interval_coeffs.shape[1:]:
        raise ValueError("Fixed and interval coefficients must have the same data shape")
    if inner.real_coeffs.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError("Warp composition requires float32 or float64 coefficients")
    if inner.interval_coeffs.dtype != inner.real_coeffs.dtype or region.dtype != inner.dtype:
        raise TypeError("Coefficients and region must share a dtype")
    if (batched and region.ndim != 2) or (not batched and region.ndim < 1):
        raise ValueError("Regions must be [B,D] when batched, or [D,...] otherwise")
    dtype = inner.real_coeffs.dtype
    dim = inner.dim
    shape = inner.real_coeffs.shape[1:]
    if (region.shape[1] if batched else region.shape[0]) != dim:
        raise ValueError("Polynomial and region dimensions must match")
    if batched and (not shape or region.shape[0] != shape[0]):
        raise ValueError("Query regions must be [B,D] for coefficients [C,B,...]")
    if (
        not batched
        and prod(region.shape[1:]) != 1
        and jnp.broadcast_shapes(region.shape[1:], shape) != shape
    ):
        raise ValueError("Region trailing dimensions must broadcast to coefficient data")
    num_real, n = working_coefficient_layout(dim, degree)
    stored = (inner.num_real_coeffs, inner.num_interval_coeffs)
    if (stored, dim, dtype) != (composition.stored, composition.dim, composition.dtype):
        raise ValueError("Plan must match coefficient metadata")
    if type(inner.interval_coeffs) is not plan.representation:
        raise ValueError("Plan must match coefficient representation")
    batch = prod(shape)
    codec = interval_codec(type(inner.interval_coeffs))
    region_features, zl, zu = _region_storage(codec, region, shape, batched=batched)
    shared_inputs = (zl, zu)
    bias_size = 0
    # Feature-only bias repeats across queries.
    if bias is not None:
        feature_shape = shape[1:] if batched else shape
        if bias.dtype != dtype:
            raise TypeError("Bias must have the coefficient dtype")
        bias = (bias if bias.ndim == 0 else jnp.broadcast_to(bias, feature_shape)).reshape(-1)
        bias_size = bias.size
        if bias_size:
            shared_inputs += (bias,)
    range_layout = None
    if supplied_range is not None:
        ia.validate(supplied_range)
        if supplied_range.dtype != dtype:
            raise TypeError("Supplied value range must have the coefficient dtype")
        range_layout = value_range_layout(supplied_range.shape, shape)
        if type(supplied_range) is not codec.representation:
            raise TypeError("Supplied range must use the coefficient interval representation")
        shared_inputs += tuple(component.reshape(1, -1) for component in codec.components(supplied_range))
    real = inner.real_coeffs.reshape(stored[0], batch)
    coeff_inputs = (real,)
    if stored[1]:
        lower, upper = codec.components(inner.interval_coeffs)
        coeff_inputs += (
            lower.reshape(stored[1], batch),
            upper.reshape(stored[1], batch),
        )
    contraction = plan.contraction
    query_shape = shape[:1] if batched else ()
    if contraction is not None and contraction.data_shape != shape[len(query_shape):]:
        raise ValueError("Prepared contraction shape must match the polynomial data")
    packed = contraction is not None and codec.packed_prepared
    launch = build_composition_kernel(
        plan,
        batch,
        region_features=region_features,
        bias_size=bias_size,
        range_layout=range_layout,
        return_value_range=return_value_range,
    )
    result = launch(*shared_inputs, *coeff_inputs)
    r = result[0]
    output_count = 2 if packed else 3
    image = codec.rebuild(*(x.reshape(shape) for x in result[output_count:])) if return_value_range else None
    if contraction is not None:
        backend = ia.get_interval_backend(codec.representation)
        if packed:
            width = codec.prepared_components * contraction.size
            coefficient_contraction = ia.ContractionSpec(
                (n, *contraction.data_shape), tuple(axis + 1 for axis in contraction.axes)
            )
            components = (
                result[1].reshape(n, *query_shape, *contraction.outer_shape, width),
                coefficient_contraction,
            )
        else:
            components = (*(x.reshape(n, *shape) for x in result[1:3]), contraction.size)
        output = PreparedMatmulPolynomial(
            r.reshape(num_real, *shape),
            backend.prepared_operand_type(*components),
            dim=inner.dim,
            representation=codec.representation,
        )
    else:
        output = MixedIntervalPolynomial(
            r.reshape(num_real, *shape),
            codec.rebuild(*(x.reshape(n, *shape) for x in result[1:3])),
            dim=dim,
        )
    return output, image


def ray_envelope_roots(poly, direction, *, side, domain, lower_open, level):
    """Fused degree 1/2/3 ray restriction and roots, with no coefficient intermediates."""
    from jnp_bounds.polynomial_roots import RootResult

    direction = jnp.asarray(direction)
    if direction.ndim < 1 or direction.dtype != poly.dtype:
        raise TypeError("Direction must have a dimension axis and match coefficient dtype")
    dim = poly.dim
    if direction.shape[0] != dim:
        raise ValueError("Polynomial and direction dimensions must match")
    degree = _degree(poly)
    if degree not in (1, 2, 3) or not _readable(poly, degree):
        raise NotImplementedError(
            "Warp ray roots require monomial degree 1/2/3 with fixed lower coefficients"
        )
    shape, batch = poly.data_shape, prod(poly.data_shape)
    features, directions, _ = _region_columns(direction, direction, shape)
    codec = interval_codec(type(poly.interval_coeffs))
    arrays, stored = _operand(poly, codec, batch)
    queries = jnp.stack(
        [jnp.broadcast_to(jnp.asarray(x, poly.dtype), shape) for x in (side, *domain, level)]
    ).reshape(4, batch)
    kernel = build_ray_roots_kernel(
        poly.dtype,
        dim,
        degree,
        batch,
        stored,
        features,
        codec.representation,
        lower_open,
    )
    roots, status = kernel(*arrays, directions, queries)
    roots = roots.reshape(3, *shape)
    return RootResult(roots, jnp.isfinite(roots), status.reshape(shape))


def solve_3rd_order_bound(k0, k1, k2, k3, *, steps):
    """Launch the register-local cubic radius solver on broadcast scalar inputs."""
    shape, batch = k0.shape, prod(k0.shape)
    coefficients = jnp.stack([k0, k1, k2, k3]).reshape(4, batch)
    kernel = build_cubic_bound_kernel(coefficients.dtype, batch, steps)
    (radius,) = kernel(coefficients)
    return radius.reshape(shape)


def quadratic_distance_root(constant, gradient, eigenvalues, error_radius, *, steps):
    """Launch the register-local quadratic distance solver on prepared [D, *batch] inputs."""
    dim, shape = gradient.shape[0], constant.shape
    if dim not in (1, 2, 3):
        raise NotImplementedError("Warp quadratic distance supports dimensions 1, 2, 3")
    batch = prod(shape)
    kernel = build_quadratic_distance_kernel(gradient.dtype, dim, batch, steps)
    parameters = jnp.stack([constant, error_radius]).reshape(2, batch)
    (radius,) = kernel(gradient.reshape(dim, batch), eigenvalues.reshape(dim, batch), parameters)
    return radius.reshape(shape)
