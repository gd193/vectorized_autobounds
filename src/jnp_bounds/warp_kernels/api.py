"""Warp entry points used by the rest of jnp_bounds."""

from functools import partial
from math import prod
from numbers import Integral

import jax.numpy as jnp
import warp as wp

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

from .common.io.intervals import interval_codec
from .orchestration import build_cubic_bound_kernel as build_cubic_bound_kernel
from .orchestration import build_enclosure_kernel as build_enclosure_kernel
from .orchestration import build_kernel as build_kernel
from .orchestration import build_quadratic_distance_kernel as build_quadratic_distance_kernel
from .orchestration import build_ray_roots_kernel as build_ray_roots_kernel
from .orchestration import build_stage_kernel as build_stage_kernel
from .registry import get_enclosure as get_enclosure
from .registry import resolve_composition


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
        and (
            not poly.num_interval_coeffs
            or (poly.num_real_coeffs, poly.num_interval_coeffs) == layout
        )
    )


def _operand(poly, codec, width: int):
    """Coefficient buffers as [coefficients, width], and their stored layout."""
    arrays = (poly.real_coeffs, *codec.components(poly.interval_coeffs))
    layout = (poly.num_real_coeffs, poly.num_interval_coeffs)
    features = _vector_features(poly.interval_coeffs, poly.data_shape) if codec.compact else 1
    return tuple(
        v.reshape(v.shape[0], width // (features if i == 2 else 1)) for i, v in enumerate(arrays)
    ), layout


def _vector_features(value, shape):
    """Number of features sharing a radius, preserving all query/coefficient axes."""
    axis = getattr(value, "vector_axis", None)
    if axis is None:
        return 1
    if axis != -1 or not shape:
        raise ValueError("Warp ScalarRadius requires a final data vector axis, or vector_axis=None")
    return shape[-1]


def _radius_shape(codec, shape, like):
    return (*shape[:-1], 1) if codec.compact and like.vector_axis is not None else shape


def _rebuild(codec, midpoint, radius, like):
    if codec.compact:
        return codec.rebuild(midpoint, radius, vector_axis=like.vector_axis)
    return codec.rebuild(midpoint, radius)


def _region_components(codec, region):
    from jnp_bounds import interval_arithmetic as ia

    return (
        ia.endpoints(region)
        if codec.compact
        else codec.components(ia.convert(region, codec.representation))
    )


def _region_storage(codec, region, shape, *, batched=False):
    """Region buffers and their radius indexing, without expanding compact axes."""
    from jnp_bounds.types import ScalarRadius

    options = {"region_representation": "endpoints" if codec.compact else codec.representation}
    if not codec.compact or not isinstance(region, ScalarRadius):
        lo, hi = _region_components(codec, region)
        if batched:
            return prod(shape[1:]), lo.T, hi.T, options
        return (*_region_columns(lo, hi, shape), options)
    options["region_representation"] = ScalarRadius
    midpoint, radius, axis = region.midpoint, region.radius, region.vector_axis
    if batched:
        if axis not in (-1, None):
            raise ValueError(
                "Batched ScalarRadius regions must group coordinates or use vector_axis=None"
            )
        options["region_radius_dim"] = 1 if axis is not None else region.shape[1]
        return prod(shape[1:]), midpoint.T, radius.T, options
    if axis not in (-region.ndim, -1, None):
        raise ValueError("Warp regions must group coordinates or the final data vector")
    rows = 1 if axis == -region.ndim else region.shape[0]
    options["region_radius_dim"] = rows
    features, midpoint, _ = _region_columns(midpoint, midpoint, shape)
    if features == prod(shape):
        return features, midpoint, radius.reshape(rows, 1), options
    target = shape
    if features > 1:
        target = (*shape[:-1], 1)
    elif axis == -1:
        target = (*shape[:-1], 1)
        options["region_radius_features"] = shape[-1]
    radius_shape = (rows,) + (1,) * (len(target) + 1 - radius.ndim) + radius.shape[1:]
    radius = jnp.broadcast_to(radius.reshape(radius_shape), (rows, *target)).reshape(rows, -1)
    return features, midpoint, radius, options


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
    like = a.interval_coeffs if a.data_shape == shape else b.interval_coeffs
    batch = prod(shape)
    codec = interval_codec(type(a.interval_coeffs))
    region_features, zl, zu, region_options = _region_storage(codec, region, shape)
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
        vector_features=_vector_features(like, shape) if codec.compact else 1,
        operand_features=tuple(
            _vector_features(x.interval_coeffs, x.data_shape) if codec.compact else 1
            for x in (a, b)
        ),
        **region_options,
    )
    r, lo, hi = kernel(zl, zu, *arrays_a, *arrays_b)
    return MixedIntervalPolynomial.create(
        r.reshape(r.shape[0], *shape),
        _rebuild(
            codec,
            lo.reshape(lo.shape[0], *shape),
            hi.reshape(hi.shape[0], *_radius_shape(codec, shape, like)),
            like,
        ),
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
    from jnp_bounds.types import Interval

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
    zl, zu = _region_components(codec, Interval(lower, upper))
    if batched:
        batch, poly_columns, region = (
            lower.shape[0] * columns,
            ("tiled", columns),
            ("shared", columns),
        )
        zl, zu = zl.T, zu.T
    else:
        region_features, zl, zu = _region_columns(zl, zu, shape)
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
        vector_features=_vector_features(poly.interval_coeffs, shape) if codec.compact else 1,
        region_representation="endpoints" if codec.compact else codec.representation,
    )
    lo, hi = kernel(zl, zu, *arrays)
    out_shape = (lower.shape[0], *shape) if batched else shape
    return _rebuild(
        codec,
        lo.reshape(out_shape),
        hi.reshape(_radius_shape(codec, out_shape, poly.interval_coeffs)),
        poly.interval_coeffs,
    )


def get_composition_functions(
    dtype, dim, degree=2, *, primitive, algorithm, provider=None, params=()
):
    return resolve_composition(primitive, dtype, dim, degree, algorithm, provider, params)


def compose_enclosure(
    inner,
    region,
    *,
    fused,
    compute_dtype=None,
    batched=False,
    bias=None,
    prepare_matmul=0,
    supplied_range=None,
    return_value_range=False,
    degree=2,
    primitive,
    algorithm,
    provider=None,
    params=(),
):
    """JAX-facing adapter; reshape/broadcast only, no duplicate device math.

    prepare_matmul returns a PreparedMatmulPolynomial for the next dot, not
    an enclosure. Its Q buffer must not be interpreted as an interval radius.
    supplied_range independently encloses the actual argument. Eligible stages
    intersect it with their full polynomial range inside the kernel.
    return_value_range also returns the primitive's interval image, computed in
    the composition launch. Without supplied_range its input range is computed
    from the polynomial in that launch. Separate endpoint buffers need no pack.
    Affine inputs carry an empty quadratic block;
    its exact-zero coefficients are constructed inside the kernel. Cubics
    similarly pad affine inputs with a zero fixed quadratic coefficient;
    linear inputs move fixed slopes into point intervals before launch.
    With batched=True, coefficients are [C,B,...] and regions [B,D]; only
    the small region buffer is transposed, never the coefficient arrays.
    """
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
    from jnp_bounds.types import Interval, MixedIntervalPolynomial

    # Metadata-only checks run while constructing/tracing the call. No validation
    # kernels or device-side dispatch are introduced at the FFI boundary.
    if not isinstance(degree, Integral) or isinstance(degree, bool) or degree < 1:
        raise ValueError("Warp composition requires a positive integer degree")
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
    if prepare_matmul and not fused:
        raise ValueError("Prepared matmul output requires fused composition")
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
    if inner.degree > degree:
        raise ValueError("Input degree exceeds the selected composition degree; reduce explicitly")
    num_real = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    n = dim_degree_to_coeff_len_cache[(dim, degree)] - num_real
    if inner.num_interval_coeffs and (
        inner.num_real_coeffs != num_real or inner.num_interval_coeffs != n
    ):
        raise ValueError(
            "Interval coefficients must occupy exactly the selected top degree; "
            "lower-degree interval terms cannot be promoted by padding"
        )
    batch = prod(shape)
    # Normalize lower-degree fixed polynomials before crossing FFI. The kernel
    # sees one layout for each degree; coefficients remain axis first.
    if inner.num_real_coeffs > num_real:
        if inner.num_interval_coeffs:
            raise ValueError(
                "Fixed coefficients above the selected split require explicit reduction"
            )
        inner = MixedIntervalPolynomial.create(
            inner.real_coeffs[:num_real],
            ia.from_point(inner.real_coeffs[num_real:], like=inner.interval_coeffs),
            dim=dim,
        )
    elif inner.num_real_coeffs < num_real:
        padding = jnp.zeros((num_real - inner.num_real_coeffs, *shape), dtype=dtype)
        inner = MixedIntervalPolynomial.create(
            jnp.concatenate((inner.real_coeffs, padding)), inner.interval_coeffs, dim=dim
        )
    # Feature-only bias repeats across queries; never materialize a [B,H] buffer.
    feature_shape = shape[1:] if batched else shape
    if bias is not None:
        if bias.dtype != dtype:
            raise TypeError("Bias must have the coefficient dtype")
        bias = (bias if bias.ndim == 0 else jnp.broadcast_to(bias, feature_shape)).reshape(-1)
    else:
        bias = jnp.empty((0,), dtype=dtype)
    real = inner.real_coeffs.reshape(num_real, batch)
    affine = inner.num_interval_coeffs == 0
    codec = interval_codec(type(inner.interval_coeffs))
    components = codec.components(inner.interval_coeffs)
    vector_features = _vector_features(inner.interval_coeffs, shape) if codec.compact else 1
    lower, upper = (
        x.reshape(0 if affine else n, batch // (vector_features if i else 1))
        for i, x in enumerate(components)
    )
    coeff_inputs = (real,) if affine else (real, lower, upper)
    if batched and (not shape or region.shape != (shape[0], dim)):
        raise ValueError("Query regions must be [B,D] for coefficients [C,B,...]")
    region_features, zl, zu, region_options = _region_storage(codec, region, shape, batched=batched)
    build = partial(
        build_kernel,
        primitive=primitive,
        algorithm=algorithm,
        provider=provider,
        params=params,
        compute_dtype=compute_dtype,
        region_features=region_features,
        affine=affine,
        bias_size=bias.size,
        prepare_matmul=prepare_matmul,
        degree=degree,
        interval_representation=codec.representation,
        vector_features=vector_features,
        **region_options,
    )
    if supplied_range is None:
        actual_l = actual_u = jnp.empty((0, batch), dtype=dtype)
    else:
        ia.validate(supplied_range)
        if supplied_range.dtype != dtype:
            raise TypeError("Supplied value range must have the coefficient dtype")
        actual_l, actual_u = (
            jnp.broadcast_to(endpoint, shape).reshape(1, batch)
            for endpoint in ia.endpoints(supplied_range)
        )
    build = partial(build, supplied_range=supplied_range is not None)
    outer = (jnp.empty((0, batch), dtype=dtype),) * 3
    if not fused:
        outer = build(shape, dtype, dim, "enclose")(
            zl, zu, bias, actual_l, actual_u, real, lower, upper
        )
    result = build(
        shape, dtype, dim, "fused" if fused else "compose", return_value_range=return_value_range
    )(zl, zu, bias, actual_l, actual_u, *outer, *coeff_inputs)
    r, lo, hi = result[:3]
    image = Interval(*(x.reshape(shape) for x in result[3:])) if return_value_range else None
    if prepare_matmul:
        output = PreparedMatmulPolynomial(
            r.reshape(num_real, *shape),
            ia.PreparedMatmulOperand(lo.reshape(n, *shape), hi.reshape(n, *shape), prepare_matmul),
            dim=inner.dim,
        )
    else:
        output = MixedIntervalPolynomial.create(
            r.reshape(num_real, *shape),
            _rebuild(
                codec,
                lo.reshape(n, *shape),
                hi.reshape(n, *_radius_shape(codec, shape, inner.interval_coeffs)),
                inner.interval_coeffs,
            ),
            dim=dim,
        )
    return (output, image) if return_value_range else output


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
        wp.dtype_from_jax(poly.dtype),
        dim,
        degree,
        batch,
        stored,
        features,
        codec.representation,
        lower_open,
        vector_features=_vector_features(poly.interval_coeffs, shape) if codec.compact else 1,
    )
    roots, status = kernel(*arrays, directions, queries)
    roots = roots.reshape(3, *shape)
    return RootResult(roots, jnp.isfinite(roots), status.reshape(shape))


def solve_3rd_order_bound(k0, k1, k2, k3, *, steps):
    """Launch the register-local cubic radius solver on broadcast scalar inputs."""
    shape, batch = k0.shape, prod(k0.shape)
    coefficients = jnp.stack([k0, k1, k2, k3]).reshape(4, batch)
    kernel = build_cubic_bound_kernel(wp.dtype_from_jax(coefficients.dtype), batch, steps)
    (radius,) = kernel(coefficients)
    return radius.reshape(shape)


def quadratic_distance_root(constant, gradient, eigenvalues, error_radius, *, steps):
    """Launch the register-local quadratic distance solver on prepared [D, *batch] inputs."""
    dim, shape = gradient.shape[0], constant.shape
    if dim not in (1, 2, 3):
        raise NotImplementedError("Warp quadratic distance supports dimensions 1, 2, 3")
    batch = prod(shape)
    kernel = build_quadratic_distance_kernel(wp.dtype_from_jax(gradient.dtype), dim, batch, steps)
    parameters = jnp.stack([constant, error_radius]).reshape(2, batch)
    (radius,) = kernel(gradient.reshape(dim, batch), eigenvalues.reshape(dim, batch), parameters)
    return radius.reshape(shape)
