"""Warp entry points used by the rest of jnp_bounds."""

from functools import partial
from math import prod
from numbers import Integral

import jax.numpy as jnp

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

from .common.io.intervals import interval_codec
from .orchestration import build_enclosure_kernel as build_enclosure_kernel
from .orchestration import build_kernel as build_kernel
from .registry import get_enclosure as get_enclosure
from .registry import resolve_composition


def supported_composition_layouts(
    dim: int,
    degree: int,
    *,
    primitive="softplus",
    provider=None,
    algorithm="softplus_cheap",
    dtype=None,
):
    """Supported coefficient counts, resolved before constructing GPU kernels."""
    from .registry import get_algorithm, get_provider

    if dtype is not None:
        import warp as wp

        if dtype not in (wp.float32, wp.float64):
            dtype = wp.dtype_from_jax(dtype)
    selected = get_provider(primitive, provider)
    if not get_algorithm(selected, algorithm).supports(dtype, dim, degree):
        return frozenset()
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    top = dim_degree_to_coeff_len_cache[(dim, degree)] - fixed
    return frozenset(((fixed, top), (fixed, 0), (dim + 1, 0)))


def get_composition_functions(
    dtype,
    dim,
    degree=2,
    *,
    primitive="softplus",
    algorithm="softplus_cheap",
    provider=None,
):
    return resolve_composition(primitive, dtype, dim, degree, algorithm, provider)


def compose_enclosure(
    inner,
    region,
    *,
    fused,
    compute_dtype=None,
    batched=False,
    bias=None,
    prepare_matmul=0,
    degree=2,
    primitive="softplus",
    algorithm="softplus_cheap",
    provider=None,
):
    """JAX-facing adapter; reshape/broadcast only, no duplicate device math.

    prepare_matmul returns a PreparedMatmulPolynomial for the next dot, not
    an enclosure. Its Q buffer must not be interpreted as an interval radius.
    Like the ND JAX algorithm, recompute the domain rather than trusting an
    optional full-range hint. Affine inputs carry an empty quadratic block;
    its exact-zero coefficients are constructed inside the kernel. Cubics
    similarly pad affine inputs with a zero fixed quadratic coefficient;
    linear inputs move fixed slopes into point intervals before launch.
    With batched=True, coefficients are [C,B,...] and regions [B,D]; only
    the small region buffer is transposed, never the coefficient arrays.
    """
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
    from jnp_bounds.polynomial_layout import layout_from_coeff_len
    from jnp_bounds.types import MixedIntervalPolynomial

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
        raise ValueError("Prepared matmul output requires fused Softplus")
    dtype = inner.real_coeffs.dtype
    dim = region.shape[1] if batched else region.shape[0]
    shape = inner.real_coeffs.shape[1:]
    if dim < 1:
        raise ValueError("Composition regions must have a positive dimension")
    if batched and (not shape or region.shape[0] != shape[0]):
        raise ValueError("Query regions must be [B,D] for coefficients [C,B,...]")
    if (
        not batched
        and prod(region.shape[1:]) != 1
        and jnp.broadcast_shapes(region.shape[1:], shape) != shape
    ):
        raise ValueError("Region trailing dimensions must broadcast to coefficient data")
    input_layout = layout_from_coeff_len(inner.basis, dim, inner.num_coeffs)
    if input_layout.degree > degree:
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
            raise TypeError("Softplus bias must have the coefficient dtype")
        bias = (bias if bias.ndim == 0 else jnp.broadcast_to(bias, feature_shape)).reshape(-1)
    else:
        bias = jnp.empty((0,), dtype=dtype)
    real = inner.real_coeffs.reshape(num_real, batch)
    affine = inner.num_interval_coeffs == 0
    codec = interval_codec(type(inner.interval_coeffs))
    region = ia.convert(region, codec.representation)
    components = codec.components(inner.interval_coeffs)
    region_lower, region_upper = codec.components(region)
    lower, upper = (x.reshape(0 if affine else n, batch) for x in components)
    coeff_inputs = (real,) if affine else (real, lower, upper)
    if batched:
        if not shape or region.shape != (shape[0], dim):
            raise ValueError("Query regions must be [B,D] for coefficients [C,B,...]")
        region_features = prod(shape[1:])
        zl, zu = region_lower.T, region_upper.T
    elif prod(region.shape[1:]) == 1:
        region_features = batch
        zl, zu = region_lower.reshape(dim, 1), region_upper.reshape(dim, 1)
    else:
        region_features = 1
        region_shape = (dim,) + (1,) * (len(shape) + 1 - region.ndim) + region.shape[1:]
        zl, zu = (
            jnp.broadcast_to(z.reshape(region_shape), (dim, *shape)).reshape(dim, batch)
            for z in (region_lower, region_upper)
        )
    build = partial(
        build_kernel,
        primitive=primitive,
        algorithm=algorithm,
        provider=provider,
        compute_dtype=compute_dtype,
        region_features=region_features,
        affine=affine,
        bias_size=bias.size,
        prepare_matmul=prepare_matmul,
        degree=degree,
        interval_representation=codec.representation,
    )
    if fused:
        result = build(shape, dtype, dim, "fused")(zl, zu, bias, *coeff_inputs)
    else:
        outer = build(shape, dtype, dim, "enclose")(zl, zu, bias, real, lower, upper)
        result = build(shape, dtype, dim, "compose")(zl, zu, bias, *outer, *coeff_inputs)
    r, lo, hi = result
    if prepare_matmul:
        return PreparedMatmulPolynomial(
            r.reshape(num_real, *shape),
            ia.PreparedMatmulOperand(lo.reshape(n, *shape), hi.reshape(n, *shape), prepare_matmul),
        )
    return MixedIntervalPolynomial.create(
        r.reshape(num_real, *shape),
        codec.rebuild(lo.reshape(n, *shape), hi.reshape(n, *shape)),
        dim=dim,
    )
