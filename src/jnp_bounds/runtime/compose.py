"""Compile and launch native composition and scalar enclosure kernels."""

from functools import cache
from math import prod
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.compiler.dot_boundary import get_dot_boundary
from jnp_bounds.primitives import registry
from jnp_bounds.primitives.registry import NativeTarget, Params
from jnp_bounds.types import Interval, IntervalRep, MidpointRadius, MixedIntervalPolynomial

from .ffi import KernelSpec, invoke_kernel

Representation = type[Interval] | type[MidpointRadius]
Addressing = tuple[tuple[int, int], ...]


def cpp_type(dtype: np.dtype) -> str:
    if dtype == np.dtype(np.float32):
        return "float"
    if dtype == np.dtype(np.float64):
        return "double"
    raise TypeError("Native composition requires float32 or float64 coefficients")


def _header(target: NativeTarget, dtype: np.dtype, representation: Representation) -> str:
    boundary = get_dot_boundary(representation)
    return f"""#include "jnp/core/launch.hpp"
#include "jnp/core/views.hpp"
#include "{boundary.header}"
#include "jnp/primitives/{target.prim_header}"

using T = {cpp_type(dtype)};
using Codec = {boundary.cpp_codec};
{target.extra_cpp}
using Prim = {target.prim_cpp};
using namespace jnp;
using namespace jnp::views;
"""


def interval_components(
    value: IntervalRep, representation: Representation
) -> tuple[jax.Array, jax.Array]:
    ia.validate(value)
    if type(value) is not representation:
        raise TypeError(
            "Region and supplied range must use the coefficient interval representation"
        )
    if isinstance(value, Interval):
        return value.lower, value.upper
    if isinstance(value, MidpointRadius):
        return value.midpoint, value.radius
    raise TypeError("Native composition supports endpoint and midpoint-radius storage")


def storage_representation(value: IntervalRep) -> Representation:
    if type(value) is Interval:
        return Interval
    if type(value) is MidpointRadius:
        return MidpointRadius
    raise TypeError("Native composition supports endpoint and midpoint-radius storage")


def region_storage(
    values: tuple[jax.Array, jax.Array], shape: tuple[int, ...], dim: int, *, batched: bool
) -> tuple[int, tuple[jax.Array, jax.Array]]:
    lo, hi = values
    if batched:
        if not shape or lo.shape != (shape[0], dim):
            raise ValueError("Query regions must be [B,D] for coefficients [C,B,...]")
        return max(1, prod(shape[1:])), (lo.T, hi.T)
    if not lo.ndim or lo.shape[0] != dim:
        raise ValueError("Polynomial and region dimensions must match")
    if prod(lo.shape[1:]) == 1:
        return max(1, prod(shape)), (lo.reshape(dim, 1), hi.reshape(dim, 1))
    if shape and lo.shape[1:] == (*shape[:-1], 1):
        columns = prod(shape[:-1])
        return max(1, shape[-1]), (lo.reshape(dim, columns), hi.reshape(dim, columns))
    if jnp.broadcast_shapes(lo.shape[1:], shape) != shape:
        raise ValueError("Region trailing dimensions must broadcast to coefficient data")
    aligned = (dim,) + (1,) * (len(shape) + 1 - lo.ndim) + lo.shape[1:]
    return 1, (
        jnp.broadcast_to(lo.reshape(aligned), (dim, *shape)).reshape(dim, prod(shape)),
        jnp.broadcast_to(hi.reshape(aligned), (dim, *shape)).reshape(dim, prod(shape)),
    )


def range_addressing(
    shape: tuple[int, ...], target: tuple[int, ...], *, mapped: bool = False
) -> Addressing:
    if jnp.broadcast_shapes(shape, target) != target:
        raise ValueError("Supplied range must broadcast to the polynomial data shape")
    padded = (1,) * (len(target) - len(shape)) + shape
    axes: list[tuple[int, int]] = []
    stride = 1
    for i in reversed(range(len(target))):
        size, extent = padded[i], target[i]
        # An explicit mapped dimension remains part of the layout for batch one.
        if size > 1 or (mapped and i == 0 and len(shape) == len(target) and size == extent):
            if axes and prod(axes[-1]) == stride:
                step, previous = axes.pop()
                axes.append((step, previous * size))
            else:
                axes.append((stride, size))
        stride *= extent
    return tuple(reversed(axes))


def traced_platform(inputs: list[jax.Array]) -> Literal["cpu", "cuda"] | None:
    # Concrete inputs let invoke_kernel detect the backend. During tracing,
    # honor the default-device context before falling back to the global backend.
    device = jax.config.jax_default_device
    if device is None or any(not isinstance(x, jax.core.Tracer) for x in inputs):
        return None
    platform = device if isinstance(device, str) else device.platform
    if platform == "cpu":
        return "cpu"
    if platform in ("gpu", "cuda"):
        return "cuda"
    raise ValueError(f"Native enclosure kernels cannot run on {platform}")


def emit_scalar_kernel(
    target: NativeTarget,
    *,
    dtype: np.dtype,
    degree: int,
    representation: Representation = Interval,
) -> KernelSpec:
    """Emit the coefficient-major launcher for a standalone scalar enclosure."""
    return _emit_scalar_kernel(target, np.dtype(dtype), int(degree), representation)


@cache
def _emit_scalar_kernel(
    target: NativeTarget, dtype: np.dtype, degree: int, representation: Representation
) -> KernelSpec:
    cpp = _header(target, dtype, representation)
    cpp += '#include "jnp/math/scalar_rules.hpp"\n'
    source = f"""{cpp}
JNP_HD JNP_FORCEINLINE void body(const LaunchArgs& args, i64 index) {{
    const auto lane = args.decode_lane(index);
    const auto* center = args.input_ptr<T>(0, args.input_vmap_offset(0, lane));
    const auto* lower = args.input_ptr<T>(1, args.input_vmap_offset(1, lane));
    const auto* upper = args.input_ptr<T>(2, args.input_vmap_offset(2, lane));
    const i64 tid = lane.tid;
    const auto dom = Codec::unpack(lower[tid], upper[tid]);
    const auto result = rules::scalar_enclosure<Prim, {degree}>(center[tid], dom);
    const auto out_lane = args.decode_lane(index);
    const CoeffWriter<T, 1, {degree}, Codec> output{{
        args.output_ptr<T>(0, args.output_vmap_offset(0, out_lane)),
        args.output_ptr<T>(1, args.output_vmap_offset(1, out_lane)),
        args.output_ptr<T>(2, args.output_vmap_offset(2, out_lane)), args.batch}};
    output.store(out_lane.tid, result);
}}
JNP_DEFINE_KERNEL(body)
"""
    return KernelSpec(f"scalar_{target.primitive}", source)


def scalar_enclosure(
    primitive: str,
    center: jax.Array,
    region: IntervalRep,
    *,
    degree: int,
    provider: str | None = None,
    params: Params = (),
) -> MixedIntervalPolynomial:
    """Enclose a scalar primitive over an absolute argument interval."""
    dtype = np.dtype(center.dtype)
    target = registry.select_target(
        primitive, "generic", params, dim=1, degree=degree, dtype=dtype, provider=provider
    )
    representation = storage_representation(region)
    if region.dtype != dtype:
        raise TypeError("Center and region must share a dtype")
    shape = jnp.broadcast_shapes(center.shape, region.shape)
    batch = prod(shape)
    a, b = interval_components(region, representation)
    inputs = [jnp.broadcast_to(x, shape).reshape(batch) for x in (center, a, b)]
    result = invoke_kernel(
        emit_scalar_kernel(target, dtype=dtype, degree=degree, representation=representation),
        inputs,
        [jax.ShapeDtypeStruct((count, batch), dtype) for count in (degree, 1, 1)],
        batch=batch,
        in_ranks=(1, 1, 1),
        out_ranks=(2, 2, 2),
        platform=traced_platform(inputs),
    )
    coeffs = representation(result[1].reshape(1, *shape), result[2].reshape(1, *shape))
    return MixedIntervalPolynomial(result[0].reshape(degree, *shape), coeffs, dim=1)
