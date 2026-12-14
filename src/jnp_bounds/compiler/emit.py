"""Emit and launch native register clusters and their storage epilogues."""

from functools import cache
from math import prod
from typing import Literal, cast

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
from jnp_bounds.primitives.composition import CompositionPlan, working_coefficient_layout
from jnp_bounds.runtime.compose import (
    Addressing,
    Representation,
    cpp_type,
    interval_components,
    range_addressing,
    region_storage,
    storage_representation,
    traced_platform,
)
from jnp_bounds.runtime.ffi import MAX_INPUTS, MAX_OUTPUTS, MAX_SCALARS, KernelSpec, invoke_kernel
from jnp_bounds.runtime.stages import (
    coefficient_buffers,
    coefficient_reader,
    input_ptr,
    output_ptr,
    region_reader,
)
from jnp_bounds.types import IntermediateEnclosure, IntervalRep, MixedIntervalPolynomial

from .dot_boundary import ENDPOINT_COMPONENTS, get_dot_boundary
from .ir import (
    AddConstOp,
    AddOp,
    ClusterIR,
    ComposeOp,
    MulConstOp,
    MulOp,
    NegOp,
    ParameterLayout,
    SubOp,
    composition_ir,
)

type RangeLayout = int | Literal["direct", "query"] | None


def permutation(contraction: ia.ContractionSpec, queries: tuple[int, ...]) -> Addressing:
    shape = contraction.data_shape
    order = contraction.remaining_axes + contraction.axes
    if order == tuple(range(len(shape))):
        return ()
    # Retain the query axis even for one query so changing batch size reuses the kernel.
    leading = ((prod(shape), prod(queries)),) if queries else ()
    return leading + tuple((prod(shape[axis + 1 :]), shape[axis]) for axis in order)


def emit_cluster_kernel(
    ir: ClusterIR, range_axes: tuple[RangeLayout, ...], wide: bool
) -> KernelSpec:
    """Specialize on addressing ranks and storage, never on launch extents."""
    return _emit_cluster_kernel(ir.cache_key(), range_axes, wide)


@cache
def _emit_cluster_kernel(key: tuple, range_axes: tuple[RangeLayout, ...], wide: bool) -> KernelSpec:
    dim, degree, dtype, inputs, params, ops, required_ranges, outputs = key
    codec = get_dot_boundary(outputs[0][1])
    headers = {"jnp/core/launch.hpp", "jnp/core/views.hpp", "jnp/codecs/boundary.hpp"}
    headers.update(get_dot_boundary(output[1]).header for output in outputs)
    if any(isinstance(op, (AddOp, SubOp, NegOp, MulOp, MulConstOp)) for op in ops):
        headers.add("jnp/algebra/arithmetic.hpp")
    elif any(isinstance(op, AddConstOp) for op in ops):
        headers.add("jnp/math/interval.hpp")
    declarations = [
        f"using T = {cpp_type(dtype)};",
        "using namespace jnp;",
        "using namespace jnp::views;",
        f"using Codec = {codec.cpp_codec};",
        f"using ReaderBoundary = codecs::BoundaryWriter<T, {dim}, {degree}, Codec>;",
    ]
    configs: dict[tuple[str, str], str] = {}
    range_loads = []
    read_poly = [f"p{i}" for i in range(len(inputs))]
    read_range = [f"r{i}" for i in range(len(inputs))]
    # Without a remap, compute the region quotient before loading coefficients.
    # Otherwise defer it until the broadcast divisions have finished.
    region = region_reader(dim, columns="args.scalars[1]")
    remap = any(isinstance(axis, int) and axis > 0 for axis in range_axes)
    body = [] if remap else [region]
    metadata_slot = (
        2 + sum(1 + 2 * bool(stored[1]) + 2 * active for stored, active in inputs) + len(params)
    )
    address_axis = 0

    def addressing(axes: int, lane: str) -> str:
        nonlocal address_axis
        indices = range(address_axis, address_axis + axes)
        address_axis += axes
        if wide and axes:
            address = f"address_{lane}_{address_axis}"
            body.append(f"const auto* {address} = {input_ptr(metadata_slot, 'u32', lane=lane)};")
            groups = [
                [
                    f"i64((u64({address}[{4 * i + j + 1}]) << 32) | {address}[{4 * i + j}])"
                    for i in indices
                ]
                for j in (0, 2)
            ]
        else:
            groups = [
                [f"i64(u64(args.scalars[{_LAYOUT_START + i}]) {op})" for i in indices]
                for op in (">> 32", "& 0xffffffffu")
            ]
        return ", ".join("{" + ", ".join(group) + "}" for group in groups)

    slot = 2
    for i, ((stored, has_range), axes) in enumerate(zip(inputs, range_axes, strict=True)):
        body.append(coefficient_reader(f"reader_{i}", dim, degree, stored, slot))
        body.append(f"const auto p{i} = reader_{i}.load(tid);")
        slot += 3 if stored[1] else 1
        if has_range:
            assert axes is not None
            fields = f"{input_ptr(slot)}, {input_ptr(slot + 1)}"
            if axes in ("query", "direct"):
                index = "query" if axes == "query" else "tid"
                range_loads.append(
                    f"const auto r{i} = DirectRangeReader<T, Codec>{{{fields}}}.load({index});"
                )
            else:
                # Decode general broadcast indices before the region quotient is live.
                reader = f"RangeReader<T, Codec, {axes}>"
                fields += ", " + addressing(axes, "lane")
                index = "tid" if wide else "u32(tid)"
                body.append(f"const auto r{i} = {reader}{{{fields}}}.load({index});")
            slot += 2
    if remap:
        body.append(region)
    for i, layout in enumerate(params):
        if layout == "shared":
            value = f"BiasReader<T>{{{input_ptr(slot)}, features}}.load_for_query(tid, query)"
        elif layout == "scalar":
            value = f"{input_ptr(slot)}[0]"
        else:
            value = f"{input_ptr(slot)}[tid]"
        body.append(f"const T b{i} = {value};")
        slot += 1
    body.extend(range_loads)
    body.append("const auto X = region.load(query);")
    consumers = {
        source
        for op in ops
        for source in ((op.lhs, op.rhs) if isinstance(op, (AddOp, SubOp, MulOp)) else (op.src,))
    }
    for i, op in enumerate(ops, start=len(inputs)):
        read_poly.append(f"p{i}")
        read_range.append(f"r{i}")
        if isinstance(op, ComposeOp):
            target = op.target
            headers.update(
                (f"jnp/composition/{target.algo_header}", f"jnp/primitives/{target.prim_header}")
            )
            prim = target.prim_cpp
            if target.extra_cpp:
                config = target.extra_cpp, prim
                if config not in configs:
                    suffix = len(configs)
                    scope = f"config_{suffix}"
                    configs[config] = f"{scope}::Primitive"
                    code, config_prim = target.extra_cpp, prim
                    declarations.extend(
                        (f"namespace {scope} {{", code, f"using Primitive = {config_prim};", "}")
                    )
                prim = configs[config]
            supplied = (
                read_range[op.range_src]
                if op.range_src is not None
                else "Interval<T>::unconstrained()"
            )
            body.extend(
                (
                    f"const auto composed_{i} = {target.algo_cpp}::template compose<{prim}>"
                    f"({read_poly[op.src]}, X, {supplied});",
                    f"const auto& p{i} = composed_{i}.enclosure;",
                )
            )
            if i in required_ranges:
                body.append(f"const auto& r{i} = composed_{i}.range;")
            if i in consumers:
                # Carry the logical storage rounding across the eliminated buffer boundary.
                read_poly[i] = f"input_p{i}"
                body.append(f"const auto input_p{i} = ReaderBoundary::reload(p{i});")
                if i in required_ranges:
                    read_range[i] = f"input_r{i}"
                    body.append(f"const auto input_r{i} = ReaderBoundary::reload(r{i});")
        elif isinstance(op, (AddConstOp, MulConstOp, NegOp)):
            src = op.src
            p, r = read_poly[src], read_range[src]
            match op:
                case AddConstOp(param_idx=param):
                    body.extend((f"auto p{i} = {p};", f"p{i}.fixed[0] += b{param};"))
                    image = f"interval::add({r}, Interval<T>::point(b{param}))"
                case MulConstOp(param_idx=param):
                    body.append(f"const auto p{i} = algebra::scale({p}, b{param});")
                    image = f"interval::mul_point({r}, b{param})"
                case NegOp():
                    body.append(f"const auto p{i} = algebra::scale({p}, T(-1));")
                    image = f"interval::neg({r})"
            if i in required_ranges:
                body.append(f"const auto r{i} = {image};")
        elif isinstance(op, (AddOp, SubOp, MulOp)):
            lhs, rhs = op.lhs, op.rhs
            if isinstance(op, MulOp):
                enclosure = f"algebra::reduced_product({read_poly[lhs]}, {read_poly[rhs]}, X)"
                interval_op = "mul"
            else:
                interval_op = "add" if isinstance(op, AddOp) else "sub"
                enclosure = f"algebra::{interval_op}({read_poly[lhs]}, {read_poly[rhs]})"
            body.append(f"const auto p{i} = {enclosure};")
            if i in required_ranges:
                body.append(
                    f"const auto r{i} = interval::{interval_op}({read_range[lhs]}, {read_range[rhs]});"
                )

    # Keep the decoded input coordinates out of the register math's live set.
    body.append("const auto out_lane = args.decode_lane(index);")
    slot = 0
    for i, (node, representation, want_range, size, axes) in enumerate(outputs):
        boundary = get_dot_boundary(representation)
        alias = f"Writer{i}"
        body.append(
            f"using {alias} = codecs::BoundaryWriter<T, {dim}, {degree}, {boundary.cpp_codec}, {axes}>;"
        )
        coeffs = f"{output_ptr(slot)}, {output_ptr(slot + 1)}"
        if size is not None and boundary.packed:
            arrays = addressing(axes, "out_lane")
            constants = boundary.emit_constants(size, dtype)
            fields = ", ".join((coeffs, "args.batch", str(size), constants, arrays))
            body.append(f"{alias}::store_prepared({{{fields}}}, out_lane.tid, p{node});")
            slot += 2
        else:
            fields = f"{coeffs}, {output_ptr(slot + 2)}, args.batch"
            if size is None:
                body.append(f"{alias}::store({{{fields}}}, out_lane.tid, p{node});")
            else:
                constants = boundary.emit_constants(size, dtype)
                prepared = f"{{{{{fields}}}, {constants}}}"
                body.append(f"{alias}::store_prepared({prepared}, out_lane.tid, p{node});")
            slot += 3
        if want_range:
            body.extend(
                (
                    f"const IntervalWriter<T, {boundary.cpp_codec}> image_{i}"
                    f"{{{output_ptr(slot)}, {output_ptr(slot + 1)}}};",
                    f"image_{i}.store(out_lane.tid, r{node});",
                )
            )
            slot += 2

    includes = "\n".join(f'#include "{header}"' for header in sorted(headers))
    declarations_cpp = "\n".join(declarations)
    body_cpp = "\n".join(f"    {line}" for line in body)
    source = f"""{includes}

{declarations_cpp}
JNP_HD JNP_FORCEINLINE void body(const LaunchArgs& args, i64 index) {{
    const auto lane = args.decode_lane(index);
    const i64 tid = lane.tid;
{body_cpp}
}}
JNP_DEFINE_KERNEL(body)
"""
    return KernelSpec("register_cluster", source)


# Region feature count and column count occupy the first two launch scalars.
_LAYOUT_START = 2
type ClusterResult = tuple[MixedIntervalPolynomial | PreparedMatmulPolynomial, IntervalRep | None]


def launch_cluster(
    ir: ClusterIR,
    values: tuple[IntermediateEnclosure, ...],
    region: IntervalRep,
    *,
    mapped: bool,
    parameters: tuple[jax.Array, ...],
    contractions: tuple[ia.ContractionSpec | None, ...],
) -> tuple[ClusterResult, ...] | None:
    poly = values[ir.inputs[0].index].enclosure
    shape = poly.data_shape
    batch = prod(shape)
    queries = shape[:1] if mapped else ()
    representation = cast(Representation, type(poly.interval_coeffs))
    features, box = region_storage(
        interval_components(region, representation), shape, ir.dim, batched=mapped
    )
    inputs = list(box)
    ranks = [2, 2]
    layouts = []
    range_axes: list[RangeLayout] = []
    for i, inp in enumerate(ir.inputs):
        intermediate = values[inp.index]
        arrays = coefficient_buffers(intermediate.enclosure, representation, batch)
        inputs.extend(arrays)
        ranks.extend((2,) * len(arrays))
        axes = None
        if i in ir.required_ranges:
            value_range = intermediate.value_range
            assert value_range is not None
            layout = range_addressing(value_range.shape, shape, mapped=mapped)
            if value_range.shape == shape:
                axes = "direct"
            elif mapped and value_range.shape == queries + (1,) * (len(shape) - 1):
                axes = "query"
            else:
                axes = len(layout)
                layouts.extend(layout)
            inputs.extend(x.reshape(-1) for x in interval_components(value_range, representation))
            ranks.extend((1, 1))
        range_axes.append(axes)
    for layout, point in zip(ir.params, parameters, strict=True):
        param_shape = shape[len(queries) :] if layout == "shared" else shape
        if layout != "scalar":
            point = jnp.broadcast_to(point, param_shape)
        inputs.append(point.reshape(-1))
        ranks.append(1)

    fixed, top = working_coefficient_layout(ir.dim, ir.degree)
    output_shapes = []
    for output, contraction in zip(ir.outputs, contractions, strict=True):
        boundary = get_dot_boundary(output.representation)
        output_shapes.append((fixed, batch))
        if contraction is not None and boundary.packed:
            output_shapes.append((top, ENDPOINT_COMPONENTS * batch))
            layouts.extend(permutation(contraction, queries))
        else:
            output_shapes.extend(((top, batch), (top, batch)))
        if output.want_range:
            output_shapes.extend(((batch,), (batch,)))
    scalars = [features, box[0].shape[1]]
    # For nonempty tensors every stride, extent and remapped column is bounded
    # by the flattened size. The wide path also handles high-rank layouts.
    wide = len(layouts) > MAX_SCALARS - _LAYOUT_START or (
        bool(layouts)
        and (batch > 0xFFFFFFFF or any(x > 0xFFFFFFFF for pair in layouts for x in pair))
    )
    if len(inputs) + int(wide) > MAX_INPUTS or not 0 < len(output_shapes) <= MAX_OUTPUTS:
        return None
    if wide:
        words = [
            word for pair in layouts for value in pair for word in (value & 0xFFFFFFFF, value >> 32)
        ]
        inputs.append(jnp.asarray(words, dtype=jnp.uint32))
        ranks.append(1)
    else:
        for stride, size in layouts:
            word = (stride << 32) | size
            scalars.append(word if word < 1 << 63 else word - (1 << 64))

    result = iter(
        invoke_kernel(
            emit_cluster_kernel(ir, tuple(range_axes), wide),
            inputs,
            [jax.ShapeDtypeStruct(output_shape, ir.dtype) for output_shape in output_shapes],
            batch=batch,
            in_ranks=ranks,
            out_ranks=tuple(map(len, output_shapes)),
            scalars=scalars,
            platform=traced_platform(inputs),
        )
    )
    results = []
    for output, contraction in zip(ir.outputs, contractions, strict=True):
        boundary = get_dot_boundary(output.representation)
        real = next(result).reshape(fixed, *shape)
        count = boundary.prepared_buffers if contraction is not None else 2
        buffers = tuple(next(result) for _ in range(count))
        image = (
            output.representation(next(result).reshape(shape), next(result).reshape(shape))
            if output.want_range
            else None
        )
        if contraction is None:
            intervals = output.representation(*(x.reshape(top, *shape) for x in buffers))
            enclosure = MixedIntervalPolynomial(real, intervals, dim=ir.dim)
        else:
            prepared = boundary.build_prepared_operand(buffers, shape, queries, contraction, top)
            enclosure = PreparedMatmulPolynomial(real, prepared, ir.dim, output.representation)
        results.append((enclosure, image))
    return tuple(results)


def launch_composition(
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
    representation = storage_representation(P.interval_coeffs)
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
    if Y is not None and Y.dtype != dtype:
        raise TypeError("Supplied value range must have the coefficient dtype")
    if bias is not None and bias.dtype != dtype:
        raise TypeError("Bias must have the coefficient dtype")
    queries = shape[:1] if batched else ()
    contraction = plan.contraction
    axes = 0
    if contraction is not None:
        if contraction.data_shape != shape[len(queries) :]:
            raise ValueError("Prepared contraction must match the polynomial data")
        if get_dot_boundary(representation).packed:
            axes = len(permutation(contraction, queries))
    layout: ParameterLayout | None = None
    if bias is not None:
        layout = "scalar" if not bias.ndim else "shared" if batched else "direct"
    ir = composition_ir(
        plan.target,
        dtype=dtype,
        dim=dim,
        degree=degree,
        stored=stored,
        representation=representation,
        bias=layout,
        supplied=Y is not None,
        image=return_value_range,
        contraction_size=contraction.size if contraction else None,
        perm_axes=axes,
    )
    results = launch_cluster(
        ir,
        (IntermediateEnclosure(P, Y),),
        X,
        mapped=batched,
        parameters=(bias,) if bias is not None else (),
        contractions=(contraction,),
    )
    assert results is not None
    return results[0]
