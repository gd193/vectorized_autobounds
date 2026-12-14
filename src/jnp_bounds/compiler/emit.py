"""Emit and launch native register clusters and their storage epilogues."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from math import prod
from typing import cast

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
from jnp_bounds.primitives.composition import working_coefficient_layout
from jnp_bounds.runtime.compose import (
    Representation,
    _components,
    _cpp_type,
    _permuted_addressing,
    _region_storage,
    _traced_platform,
)
from jnp_bounds.runtime.ffi import KernelSpec, invoke_kernel
from jnp_bounds.runtime.stages import _coefficient_reader, _input, _operand, _output, _region_reader
from jnp_bounds.types import IntermediateEnclosure, IntervalRep, MixedIntervalPolynomial

from .dot_boundary import get_dot_boundary
from .ir import AddConstOp, AddOp, ClusterIR, ComposeOp, MulConstOp, MulOp, NegOp, SubOp


@dataclass(frozen=True)
class DotEpilogue:
    contraction: ia.ContractionSpec
    contract: Callable[[MixedIntervalPolynomial | PreparedMatmulPolynomial], MixedIntervalPolynomial]
    contract_image: Callable[[IntervalRep], IntervalRep]


def permutation(contraction: ia.ContractionSpec, queries: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    layout = _permuted_addressing(contraction, 1)
    if queries and layout:
        return ((prod(contraction.data_shape), prod(queries)), *layout)
    return layout


def fits_launch(ir: ClusterIR) -> bool:
    # Match the input and result array capacities in jnp/core/launch.hpp.
    inputs = 2 + sum(1 + 2 * bool(i.stored[1]) + 2 * i.has_range for i in ir.inputs)
    inputs += len(ir.params) + any(output.perm_axes for output in ir.outputs)
    outputs = sum(
        1 + (
            2 if output.contraction_size is None
            else get_dot_boundary(output.representation).prepared_buffers
        ) + 2 * output.want_range
        for output in ir.outputs
    )
    return inputs <= 16 and 0 < outputs <= 8


def emit_cluster_kernel(ir: ClusterIR) -> KernelSpec:
    return _emit_cluster_kernel(ir.cache_key())


@cache
def _emit_cluster_kernel(key: tuple) -> KernelSpec:
    dim, degree, dtype, inputs, params, ops, outputs = key
    codec = get_dot_boundary(outputs[0][1])
    headers = {"jnp/core/launch.hpp", "jnp/core/views.hpp", "jnp/codecs/boundary.hpp"}
    headers.update(get_dot_boundary(output[1]).header for output in outputs)
    if any(isinstance(op, (AddOp, SubOp, NegOp, MulOp, MulConstOp)) for op in ops):
        headers.add("jnp/algebra/arithmetic.hpp")
    elif any(isinstance(op, AddConstOp) for op in ops):
        headers.add("jnp/math/interval.hpp")
    declarations = [
        f"using T = {_cpp_type(dtype)};",
        "using namespace jnp;",
        "using namespace jnp::views;",
        f"using Codec = {codec.cpp_codec};",
        f"using ReaderBoundary = codecs::BoundaryWriter<T, {dim}, {degree}, Codec>;",
    ]
    configs: dict[tuple[str, str], str] = {}
    ranges = []
    read_poly = [f"p{i}" for i in range(len(inputs))]
    read_range = [f"r{i}" for i in range(len(inputs))]
    body = [_region_reader(dim, columns="args.scalars[1]")]
    slot = 2
    for i, (stored, has_range) in enumerate(inputs):
        body.append(_coefficient_reader(f"reader_{i}", dim, degree, stored, slot))
        body.append(f"const auto p{i} = reader_{i}.load(tid);")
        slot += 3 if stored[1] else 1
        ranges.append(has_range)
        if has_range:
            body.extend((
                f"const DirectRangeReader<T, Codec> range_{i}{{{_input(slot)}, {_input(slot + 1)}}};",
                f"const auto r{i} = range_{i}.load(tid);",
            ))
            slot += 2
    for i, broadcast in enumerate(params):
        if broadcast:
            # The box and broadcast parameters share the same feature grouping.
            body.append(f"const T b{i} = {_input(slot)}[tid - query * features];")
        else:
            body.append(f"const T b{i} = {_input(slot)}[tid];")
        slot += 1
    consumers = {
        source
        for op in ops
        for source in (
            (op.lhs, op.rhs) if isinstance(op, (AddOp, SubOp, MulOp)) else (op.src,)
        )
    }
    for i, op in enumerate(ops, start=len(inputs)):
        read_poly.append(f"p{i}")
        read_range.append(f"r{i}")
        if isinstance(op, ComposeOp):
            target = op.target
            headers.update((
                f"jnp/composition/{target.algo_header}", f"jnp/primitives/{target.prim_header}"
            ))
            prim = target.prim_cpp
            if target.extra_cpp:
                config = target.extra_cpp, prim
                if config not in configs:
                    suffix = len(configs)
                    scope = f"config_{suffix}"
                    configs[config] = f"{scope}::Primitive"
                    code, config_prim = target.extra_cpp, prim
                    if match := re.match(r"\s*struct\s+(\w+)", code):
                        name = match[1]
                        pattern = rf"\b{name}\b"
                        code = re.sub(pattern, f"{name}_{suffix}", code)
                        config_prim = re.sub(pattern, f"{name}_{suffix}", config_prim)
                    declarations.extend((
                        f"namespace {scope} {{", code, f"using Primitive = {config_prim};", "}"
                    ))
                prim = configs[config]
            supplied = read_range[op.src] if op.has_range_in else "Interval<T>::unconstrained()"
            body.extend((
                f"const auto composed_{i} = {target.algo_cpp}::template compose<{prim}>"
                f"({read_poly[op.src]}, X, {supplied});",
                f"const auto& p{i} = composed_{i}.enclosure;",
            ))
            if op.want_range_out:
                body.append(f"const auto& r{i} = composed_{i}.range;")
            if i in consumers:
                # Carry the logical storage rounding across the eliminated buffer boundary.
                read_poly[i] = f"input_p{i}"
                body.append(f"const auto input_p{i} = ReaderBoundary::reload(p{i});")
                if op.want_range_out:
                    read_range[i] = f"input_r{i}"
                    body.append(f"const auto input_r{i} = ReaderBoundary::reload(r{i});")
            ranges.append(op.want_range_out)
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
            if ranges[src]:
                body.append(f"const auto r{i} = {image};")
            ranges.append(ranges[src])
        elif isinstance(op, (AddOp, SubOp, MulOp)):
            lhs, rhs = op.lhs, op.rhs
            if isinstance(op, MulOp):
                enclosure = f"algebra::reduced_product({read_poly[lhs]}, {read_poly[rhs]}, X)"
                interval_op = "mul"
            else:
                interval_op = "add" if isinstance(op, AddOp) else "sub"
                enclosure = f"algebra::{interval_op}({read_poly[lhs]}, {read_poly[rhs]})"
            body.append(f"const auto p{i} = {enclosure};")
            has_range = ranges[lhs] and ranges[rhs]
            if has_range:
                body.append(f"const auto r{i} = interval::{interval_op}({read_range[lhs]}, {read_range[rhs]});")
            ranges.append(has_range)

    # Keep the decoded input coordinates out of the register math's live set.
    body.append("const auto out_lane = args.decode_lane(index);")
    if any(output[4] for output in outputs):
        body.extend((
            f"const auto* address = {_input(slot, 'u32', lane='out_lane')};",
            "const auto word = [&](int i) { return i64((u64(address[i + 1]) << 32) | address[i]); };",
        ))
    slot = 0
    address_axis = 0
    for i, (node, representation, want_range, size, axes) in enumerate(outputs):
        boundary = get_dot_boundary(representation)
        alias = f"Writer{i}"
        body.append(f"using {alias} = codecs::BoundaryWriter<T, {dim}, {degree}, {boundary.cpp_codec}, {axes}>;")
        coeffs = f"{_output(slot)}, {_output(slot + 1)}"
        if size is not None and boundary.packed:
            arrays = [
                "{" + ", ".join(f"word({4 * axis + offset})" for axis in range(address_axis, address_axis + axes)) + "}"
                for offset in (0, 2)
            ]
            constants = boundary.emit_constants(size, dtype)
            fields = ", ".join((coeffs, "args.batch", str(size), constants, *arrays))
            body.append(f"{alias}::store_prepared({{{fields}}}, out_lane.tid, p{node});")
            slot += 2
        else:
            fields = f"{coeffs}, {_output(slot + 2)}, args.batch"
            if size is None:
                body.append(f"{alias}::store({{{fields}}}, out_lane.tid, p{node});")
            else:
                constants = boundary.emit_constants(size, dtype)
                prepared = f"{{{{{fields}}}, {constants}}}"
                body.append(f"{alias}::store_prepared({prepared}, out_lane.tid, p{node});")
            slot += 3
        address_axis += axes
        if want_range:
            body.extend((
                f"const IntervalWriter<T, {boundary.cpp_codec}> image_{i}"
                f"{{{_output(slot)}, {_output(slot + 1)}, args.batch}};",
                f"image_{i}.store(out_lane.tid, r{node});",
            ))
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
    return KernelSpec("register_cluster", source, fast_math=False)


def launch_cluster(
    ir: ClusterIR,
    values: tuple[IntermediateEnclosure, ...],
    region: IntervalRep,
    *,
    mapped: bool,
    epilogues: tuple[DotEpilogue | None, ...],
) -> tuple[IntermediateEnclosure, ...]:
    poly = values[ir.inputs[0].index].enclosure
    shape = poly.data_shape
    batch = prod(shape)
    queries = shape[:1] if mapped else ()
    representation = cast(Representation, type(poly.interval_coeffs))
    features, box = _region_storage(
        _components(region, representation), shape, ir.dim, batched=mapped
    )
    inputs = list(box)
    ranks = [2, 2]
    for inp in ir.inputs:
        intermediate = values[inp.index]
        arrays = _operand(intermediate.enclosure, representation, batch)
        inputs.extend(arrays)
        ranks.extend((2,) * len(arrays))
        if inp.has_range:
            value_range = intermediate.trust_region
            assert value_range is not None
            inputs.extend(jnp.broadcast_to(x, shape).reshape(batch)
                          for x in _components(value_range, representation))
            ranks.extend((1, 1))
    for param in ir.params:
        param_shape = shape[len(queries):] if param.is_broadcast_bias else shape
        point = values[param.index].enclosure.real_coeffs[0]
        inputs.append(jnp.broadcast_to(point, param_shape).reshape(-1))
        ranks.append(1)

    fixed, top = working_coefficient_layout(ir.dim, ir.degree)
    output_shapes = []
    layouts = []
    for output, epilogue in zip(ir.outputs, epilogues, strict=True):
        boundary = get_dot_boundary(output.representation)
        output_shapes.append((fixed, batch))
        if epilogue is not None and boundary.packed:
            output_shapes.append((top, boundary.packed_components * batch))
            layouts.extend(permutation(epilogue.contraction, queries))
        else:
            output_shapes.extend(((top, batch), (top, batch)))
        if output.want_range:
            output_shapes.extend(((batch,), (batch,)))
    if layouts:
        words = [
            word for pair in layouts for value in pair for word in (value & 0xffffffff, value >> 32)
        ]
        inputs.append(jnp.asarray(words, dtype=jnp.uint32))
        ranks.append(1)

    result = iter(invoke_kernel(
        emit_cluster_kernel(ir),
        inputs,
        [jax.ShapeDtypeStruct(output_shape, ir.dtype) for output_shape in output_shapes],
        batch=batch,
        in_ranks=ranks,
        out_ranks=tuple(map(len, output_shapes)),
        scalars=(features, box[0].shape[1]),
        platform=_traced_platform(inputs),
    ))
    intermediates = []
    for output, epilogue in zip(ir.outputs, epilogues, strict=True):
        boundary = get_dot_boundary(output.representation)
        real = next(result).reshape(fixed, *shape)
        count = boundary.prepared_buffers if epilogue is not None else 2
        buffers = tuple(next(result) for _ in range(count))
        image = (
            output.representation(next(result).reshape(shape), next(result).reshape(shape))
            if output.want_range else None
        )
        if epilogue is None:
            intervals = output.representation(*(x.reshape(top, *shape) for x in buffers))
            enclosure = MixedIntervalPolynomial(real, intervals, dim=ir.dim)
        else:
            prepared = boundary.build_prepared_operand(buffers, shape, queries, epilogue.contraction, top)
            operand = PreparedMatmulPolynomial(real, prepared, ir.dim, output.representation)
            enclosure = (
                jax.vmap(epilogue.contract, in_axes=1, out_axes=1)(operand)
                if mapped else epilogue.contract(operand)
            )
            if image is not None:
                image = jax.vmap(epilogue.contract_image)(image) if mapped else epilogue.contract_image(image)
        intermediates.append(IntermediateEnclosure(enclosure, image))
    return tuple(intermediates)
