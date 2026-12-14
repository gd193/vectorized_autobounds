"""Emit and launch native scalar enclosures over absolute argument intervals."""

from functools import cache
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds.primitives import registry
from jnp_bounds.primitives.composition import Params
from jnp_bounds.primitives.registry import NativeTarget
from jnp_bounds.types import Interval, IntervalRep, MixedIntervalPolynomial

from .ffi import KernelSpec, invoke_kernel, traced_platform
from .layout import (
    Representation,
    cpp_type,
    get_dot_boundary,
    interval_components,
    storage_representation,
)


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
