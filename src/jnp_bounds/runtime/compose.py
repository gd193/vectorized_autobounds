"""Compile and launch native composition and scalar enclosure kernels."""

from functools import cache
from math import prod
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
from jnp_bounds.primitives import registry
from jnp_bounds.primitives.composition import (
    CompositionPlan,
    supports_coefficient_layout,
    working_coefficient_layout,
)
from jnp_bounds.primitives.registry import Algorithm, NativeTarget, Params
from jnp_bounds.types import Interval, IntervalRep, MidpointRadius, MixedIntervalPolynomial

from .constants import hexfloat
from .ffi import KernelSpec, invoke_kernel

Representation = type[Interval] | type[MidpointRadius]
Addressing = tuple[tuple[int, int], ...]
_CODECS = {Interval: ("endpoint", "Endpoint"), MidpointRadius: ("midpoint_radius", "MidpointRadius")}
_SCALAR_ADDRESS_SLOTS = 5
_compose_kernels: dict[tuple, KernelSpec] = {}


def _cpp_type(dtype: np.dtype) -> str:
    if dtype == np.dtype(np.float32):
        return "float"
    if dtype == np.dtype(np.float64):
        return "double"
    raise TypeError("Native composition requires float32 or float64 coefficients")


def _header(
    target: NativeTarget, dtype: np.dtype, representation: Representation, *, composition: bool
) -> str:
    filename, codec = _CODECS[representation]
    algorithm = f'#include "jnp/composition/{target.algo_header}"\n' if composition else ""
    return f"""#include "jnp/core/launch.hpp"
#include "jnp/core/views.hpp"
#include "jnp/codecs/{filename}.hpp"
{algorithm}#include "jnp/primitives/{target.prim_header}"

using T = {_cpp_type(dtype)};
using Codec = jnp::codecs::{codec};
{target.extra_cpp}
using Prim = {target.prim_cpp};
using namespace jnp;
using namespace jnp::views;
"""


def emit_compose_kernel(
    target: NativeTarget,
    *,
    dtype: np.dtype,
    dim: int,
    degree: int,
    stored: tuple[int, int],
    representation: Representation = Interval,
    has_bias: bool = False,
    range_axes: int | None = None,
    return_value_range: bool = False,
    contraction_size: int | None = None,
    perm_axes: int = 0,
    address_buffer: bool = False,
) -> KernelSpec:
    """Specialize on active buffers, addressing ranks, and codec padding.

    A range axis count of -1 indicates a range already aligned with the output.
    The contraction length affects the padding constants, while addressing
    reads the length from the launch arguments.
    """
    dtype, dim, degree = np.dtype(dtype), int(dim), int(degree)
    stored = int(stored[0]), int(stored[1])
    range_axes = None if range_axes is None else int(range_axes)
    contraction_size = None if contraction_size is None else int(contraction_size)
    has_bias, return_value_range = bool(has_bias), bool(return_value_range)
    perm_axes, address_buffer = int(perm_axes), bool(address_buffer)
    key = (
        target.cache_key,
        dtype,
        dim,
        degree,
        stored,
        representation,
        has_bias,
        range_axes,
        return_value_range,
        contraction_size,
        perm_axes,
        address_buffer,
    )
    if target.cache_key and (kernel := _compose_kernels.get(key)) is not None:
        return kernel

    cpp = _header(target, dtype, representation, composition=True)
    pack = contraction_size is not None and representation is Interval
    address_count = max(0, range_axes or 0) + perm_axes
    if address_count > _SCALAR_ADDRESS_SLOTS and not address_buffer:
        raise ValueError("Address layout exceeds the available launch scalar slots")
    if contraction_size is not None:
        if pack:
            padding = hexfloat(ia.endpoint_matmul_padding(contraction_size, dtype), dtype)
            cpp += f"constexpr T padding = {padding};\n"
        else:
            alpha, beta = ia.midpoint_radius_matmul_factors(contraction_size, dtype)
            cpp += f"constexpr T alpha = {hexfloat(alpha, dtype)}, beta = {hexfloat(beta, dtype)};\n"

    def inp(slot: int, scalar: str = "T", *, lane: str = "lane") -> str:
        return f"args.input_ptr<{scalar}>({slot}, args.input_vmap_offset({slot}, {lane}))"

    def out(slot: int) -> str:
        return f"args.output_ptr<T>({slot}, args.output_vmap_offset({slot}, out_lane))"

    def addressing(start: int, count: int, *, word: str = "word") -> str:
        if not count:
            return "{}, {}"
        if address_buffer:
            values = [
                [f"{word}({4 * i + offset})" for i in range(start, start + count)]
                for offset in (0, 2)
            ]
        else:
            values = [
                [f"static_cast<i64>(u64(args.scalars[{3 + i}]) {op})" for i in range(start, start + count)]
                for op in (">> 32", "& 0xffffffffu")
            ]
        return ", ".join("{" + ", ".join(group) + "}" for group in values)

    real, intv = stored
    lower, upper = (inp(3), inp(4)) if intv else ("nullptr", "nullptr")
    next_input = 5 if intv else 3
    body = [
        f"const CoeffReader<T, {dim}, {degree}, {real}, {intv}, Codec> coeffs"
        f"{{{inp(2)}, {lower}, {upper}, args.batch}};",
        "const i64 features = args.scalars[0];",
        f"const RegionReader<T, {dim}, Codec> region{{{inp(0)}, {inp(1)}, args.batch / features}};",
        "auto p = coeffs.load(lane.tid);",
    ]
    if has_bias:
        body += [
            f"const BiasReader<T> bias{{{inp(next_input)}, args.scalars[1]}};",
            "p.fixed[0] += bias.load(lane.tid);",
        ]
        next_input += 1
    metadata_slot = next_input + (2 if range_axes is not None else 0)
    if address_buffer and range_axes is not None and range_axes > 0:
        body += [
            f"const auto* address = {inp(metadata_slot, 'u32')};",
            "const auto word = [&](int i) { return i64((u64(address[i + 1]) << 32) | address[i]); };",
        ]
    match range_axes:
        case None:
            body.append("constexpr auto supplied = Interval<T>::unconstrained();")
        case -1:
            body += [
                f"const DirectRangeReader<T, Codec> range{{{inp(next_input)}, {inp(next_input + 1)}}};",
                "const auto supplied = range.load(lane.tid);",
            ]
        case _:
            indices = addressing(0, range_axes)
            body += [
                f"const RangeReader<T, Codec, {range_axes}> range"
                f"{{{inp(next_input)}, {inp(next_input + 1)}, {indices}}};",
                "const auto supplied = range.load(lane.tid);",
            ]
    body += [
        "const auto X = region.load(shared_col(lane.tid, features));",
        f"const auto result = {target.algo_cpp}::template compose<Prim>(p, X, supplied);",
        "const auto out_lane = args.decode_lane(index);",
    ]
    if pack:
        if address_buffer and perm_axes:
            body += [
                f"const auto* out_address = {inp(metadata_slot, 'u32', lane='out_lane')};",
                "const auto out_word = [&](int i) { return i64((u64(out_address[i + 1]) << 32) | out_address[i]); };",
            ]
        indices = addressing(max(0, range_axes or 0), perm_axes, word="out_word")
        body += [
            f"const PackedEndpointWriter<T, {dim}, {degree}, {perm_axes}> output"
            f"{{{out(0)}, {out(1)}, args.batch, args.scalars[2], padding, {indices}}};",
            "output.store(out_lane.tid, result.enclosure);",
        ]
    else:
        body.append(
            f"const CoeffWriter<T, {dim}, {degree}, Codec> output"
            f"{{{out(0)}, {out(1)}, {out(2)}, args.batch}};"
        )
        if contraction_size is None:
            body.append("output.store(out_lane.tid, result.enclosure);")
        else:
            body.append("output.store_prepared_midrad(out_lane.tid, result.enclosure, alpha, beta);")
    if return_value_range:
        first = 2 if pack else 3
        body += [
            f"const IntervalWriter<T, Codec> image{{{out(first)}, {out(first + 1)}, args.batch}};",
            "image.store(out_lane.tid, result.range);",
        ]
    code = "\n".join(f"    {line}" for line in body)
    source = f"""{cpp}
JNP_HD JNP_FORCEINLINE void body(const LaunchArgs& args, i64 index) {{
    const auto lane = args.decode_lane(index);
{code}
}}
JNP_DEFINE_KERNEL(body)
"""
    kernel = KernelSpec(f"compose_{target.primitive}", source)
    return _compose_kernels.setdefault(key, kernel) if target.cache_key else kernel


def _components(value: IntervalRep, representation: Representation) -> tuple[jax.Array, jax.Array]:
    ia.validate(value)
    if type(value) is not representation:
        raise TypeError("Region and supplied range must use the coefficient interval representation")
    if isinstance(value, Interval):
        return value.lower, value.upper
    if isinstance(value, MidpointRadius):
        return value.midpoint, value.radius
    raise TypeError("Native composition supports endpoint and midpoint-radius storage")


def _representation(value: IntervalRep) -> Representation:
    if type(value) is Interval:
        return Interval
    if type(value) is MidpointRadius:
        return MidpointRadius
    raise TypeError("Native composition supports endpoint and midpoint-radius storage")


def _region_storage(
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


def _range_addressing(shape: tuple[int, ...], target: tuple[int, ...]) -> Addressing:
    if jnp.broadcast_shapes(shape, target) != target:
        raise ValueError("Supplied range must broadcast to the polynomial data shape")
    padded = (1,) * (len(target) - len(shape)) + shape
    axes: list[tuple[int, int]] = []
    stride = 1
    for size, extent in zip(reversed(padded), reversed(target), strict=True):
        if size > 1:
            if axes and prod(axes[-1]) == stride:
                step, previous = axes.pop()
                axes.append((step, previous * size))
            else:
                axes.append((stride, size))
        stride *= extent
    return tuple(reversed(axes))


def _permuted_addressing(contraction: ia.ContractionSpec, queries: int) -> Addressing:
    shape = contraction.data_shape
    order = contraction.remaining_axes + contraction.axes
    if order == tuple(range(len(shape))):
        return ()
    leading = ((prod(shape), queries),) if queries > 1 else ()
    return leading + tuple((prod(shape[axis + 1:]), shape[axis]) for axis in order)


def _traced_platform(inputs: list[jax.Array]) -> Literal["cpu", "cuda"] | None:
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


def compose_enclosure(
    primitive: str,
    P: MixedIntervalPolynomial,
    X: IntervalRep,
    Y: IntervalRep | None = None,
    *,
    degree: int,
    algorithm: Algorithm = "specialized",
    provider: str | None = None,
    params: Params = (),
    batched: bool = False,
    bias: jax.Array | None = None,
    return_value_range: bool = False,
    contraction: ia.ContractionSpec | None = None,
) -> tuple[MixedIntervalPolynomial | PreparedMatmulPolynomial, IntervalRep | None]:
    """Compose the inner enclosure P over offset box X with supplied value range Y."""
    dim = P.dim
    dtype = np.dtype(P.real_coeffs.dtype)
    target = registry.select_target(
        primitive, algorithm, params, dim=dim, degree=degree, dtype=dtype, provider=provider
    )
    stored = P.num_real_coeffs, P.num_interval_coeffs
    plan = CompositionPlan(
        target,
        dim,
        degree,
        dtype,
        stored,
        _representation(P.interval_coeffs),
        bias is not None,
        contraction,
    )
    return compose_plan(
        plan, P, X, Y, batched=batched, bias=bias, return_value_range=return_value_range
    )


def compose_plan(
    plan: CompositionPlan,
    P: MixedIntervalPolynomial,
    X: IntervalRep,
    Y: IntervalRep | None = None,
    *,
    batched: bool = False,
    bias: jax.Array | None = None,
    return_value_range: bool = False,
) -> tuple[MixedIntervalPolynomial | PreparedMatmulPolynomial, IntervalRep | None]:
    """Launch a bound native target using the plan's layout and epilogue."""
    if (bias is not None) != plan.has_bias:
        raise ValueError("Bias buffer must match the composition plan")
    if P.basis != "monomial":
        raise NotImplementedError("Native composition requires monomial coefficients")
    dim, degree, dtype = plan.dim, plan.degree, plan.dtype
    stored = P.num_real_coeffs, P.num_interval_coeffs
    representation = _representation(P.interval_coeffs)
    if (
        P.dim != dim
        or P.dtype != dtype
        or stored != plan.stored
        or representation is not plan.representation
    ):
        raise ValueError("Polynomial metadata must match the composition plan")
    real = P.real_coeffs
    if not real.ndim or not P.interval_coeffs.ndim:
        raise ValueError("Polynomial coefficients require a leading coefficient axis")
    shape = real.shape[1:]
    if P.interval_coeffs.shape[1:] != shape:
        raise ValueError("Fixed and interval coefficients must have the same data shape")
    if P.interval_coeffs.dtype != dtype or X.dtype != dtype:
        raise TypeError("Coefficients and region must share a dtype")
    fixed, top = working_coefficient_layout(dim, degree)
    if not supports_coefficient_layout(stored, (fixed, top)):
        raise ValueError(f"Unsupported coefficient layout {stored} for degree {degree}")
    batch = prod(shape)
    features, region_arrays = _region_storage(
        _components(X, representation), shape, dim, batched=batched
    )
    inputs = [*region_arrays, real.reshape(stored[0], batch)]
    stored_intervals = _components(P.interval_coeffs, representation)
    if stored[1]:
        inputs.extend(x.reshape(stored[1], batch) for x in stored_intervals)
    ranks = [2] * len(inputs)
    bias_size = 0
    if bias is not None:
        if bias.dtype != dtype:
            raise TypeError("Bias must have the coefficient dtype")
        feature_shape = shape[1:] if batched else shape
        bias = (jnp.broadcast_to(bias, feature_shape) if bias.ndim else bias).reshape(-1)
        bias_size = bias.size
        if bias_size:
            inputs.append(bias)
            ranks.append(1)
    range_layout: Addressing = ()
    range_axes = None
    if Y is not None:
        if Y.dtype != dtype:
            raise TypeError("Supplied value range must have the coefficient dtype")
        a, b = _components(Y, representation)
        range_layout = _range_addressing(Y.shape, shape)
        if prod(Y.shape) == batch:
            range_axes = -1
            range_layout = ()
        else:
            range_axes = len(range_layout)
        inputs.extend((a.reshape(-1), b.reshape(-1)))
        ranks.extend((1, 1))

    contraction = plan.contraction
    query_shape = shape[:1] if batched else ()
    packed = contraction is not None and representation is Interval
    contraction_size = 1
    perm: Addressing = ()
    if contraction is not None:
        if contraction.data_shape != shape[len(query_shape):] or contraction.size <= 0:
            raise ValueError("Prepared contraction must be nonempty and match the polynomial data")
        contraction_size = contraction.size
        if packed:
            perm = _permuted_addressing(contraction, prod(query_shape))

    layout = range_layout + perm
    # Reserve three scalars for the region, bias, and contraction. Each of the
    # remaining slots can store one stride and extent pair.
    wide = len(layout) > _SCALAR_ADDRESS_SLOTS or any(
        x > 0xffffffff for pair in layout for x in pair
    )
    scalars = [features, bias_size, contraction_size]
    if wide:
        words = [
            word
            for pair in layout
            for value in pair
            for word in (value & 0xffffffff, value >> 32)
        ]
        inputs.append(jnp.asarray(words, dtype=jnp.uint32))
        ranks.append(1)
    else:
        for stride, size in layout:
            word = (stride << 32) | size
            scalars.append(word if word < 1 << 63 else word - (1 << 64))

    output_shapes = [(fixed, batch)]
    output_shapes.extend([(top, 3 * batch)] if packed else [(top, batch), (top, batch)])
    if return_value_range:
        output_shapes.extend([(batch,), (batch,)])
    spec = emit_compose_kernel(
        plan.target,
        dtype=dtype,
        dim=dim,
        degree=degree,
        stored=stored,
        representation=representation,
        has_bias=bias_size != 0,
        range_axes=range_axes,
        return_value_range=return_value_range,
        contraction_size=contraction_size if contraction is not None else None,
        perm_axes=len(perm),
        address_buffer=wide,
    )
    result = invoke_kernel(
        spec,
        inputs,
        [jax.ShapeDtypeStruct(output_shape, dtype) for output_shape in output_shapes],
        batch=batch,
        in_ranks=ranks,
        out_ranks=tuple(len(s) for s in output_shapes),
        scalars=scalars,
        platform=_traced_platform(inputs),
    )
    image = (
        representation(result[-2].reshape(shape), result[-1].reshape(shape))
        if return_value_range
        else None
    )
    real = result[0].reshape(fixed, *shape)
    if contraction is not None:
        if packed:
            coefficient_contraction = ia.ContractionSpec(
                (top, *contraction.data_shape), tuple(axis + 1 for axis in contraction.axes)
            )
            components = result[1].reshape(
                top, *query_shape, *contraction.outer_shape, 3 * contraction_size
            )
            prepared = ia.EndpointMatmulOperand(components, coefficient_contraction)
        else:
            prepared = ia.MidpointRadiusMatmulOperand(
                result[1].reshape(top, *shape), result[2].reshape(top, *shape), contraction_size
            )
        return PreparedMatmulPolynomial(real, prepared, dim, representation), image
    coeffs = representation(result[1].reshape(top, *shape), result[2].reshape(top, *shape))
    return MixedIntervalPolynomial(real, coeffs, dim=dim), image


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
    cpp = _header(target, dtype, representation, composition=False)
    center = "Prim::domain_center(center[tid], dom)" if target.has_domain_center else "center[tid]"
    source = f"""{cpp}
JNP_HD JNP_FORCEINLINE void body(const LaunchArgs& args, i64 index) {{
    const auto lane = args.decode_lane(index);
    const auto* center = args.input_ptr<T>(0, args.input_vmap_offset(0, lane));
    const auto* lower = args.input_ptr<T>(1, args.input_vmap_offset(1, lane));
    const auto* upper = args.input_ptr<T>(2, args.input_vmap_offset(2, lane));
    const i64 tid = lane.tid;
    const auto dom = Codec::unpack(lower[tid], upper[tid]);
    const T c = {center};
    const auto jet = Prim::template native_jet<{degree}>(c);
    Enclosure<T, 1, {degree}> result{{}};
    result.fixed = jet.coeffs;
    result.top[0] = Prim::template top_coeff<{degree}>(c, dom);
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
    representation = _representation(region)
    if region.dtype != dtype:
        raise TypeError("Center and region must share a dtype")
    shape = jnp.broadcast_shapes(center.shape, region.shape)
    batch = prod(shape)
    a, b = _components(region, representation)
    inputs = [jnp.broadcast_to(x, shape).reshape(batch) for x in (center, a, b)]
    result = invoke_kernel(
        emit_scalar_kernel(target, dtype=dtype, degree=degree, representation=representation),
        inputs,
        [jax.ShapeDtypeStruct((count, batch), dtype) for count in (degree, 1, 1)],
        batch=batch,
        in_ranks=(1, 1, 1),
        out_ranks=(2, 2, 2),
        platform=_traced_platform(inputs),
    )
    coeffs = representation(result[1].reshape(1, *shape), result[2].reshape(1, *shape))
    return MixedIntervalPolynomial(result[0].reshape(degree, *shape), coeffs, dim=1)
