"""Extract and bind bounded register clusters from the enclosure graph."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

import jax
import jax.extend as jex
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
from jnp_bounds.primitives import bindings, dispatch
from jnp_bounds.primitives.composition import (
    supports_coefficient_layout,
    working_coefficient_layout,
)
from jnp_bounds.tracing import Graph, Operation
from jnp_bounds.types import IntermediateEnclosure, IntervalRep, MixedIntervalPolynomial

from .dot_boundary import get_dot_boundary
from .emit import launch_cluster, permutation
from .ir import (
    AddConstOp,
    AddOp,
    ClusterInput,
    ClusterIR,
    ClusterOp,
    ClusterOutput,
    ComposeOp,
    MulConstOp,
    MulOp,
    NegOp,
    ParameterLayout,
    SubOp,
)

if TYPE_CHECKING:
    from jnp_bounds.interpreter import Context, Value

type Atom = jex.core.Var | jex.core.Literal

MAX_CLUSTER_OPS = 8
_ARITHMETIC = {
    jax.lax.add_p: AddOp,
    jax.lax.sub_p: SubOp,
    jax.lax.mul_p: MulOp,
    jax.lax.neg_p: NegOp,
}


@dataclass(frozen=True)
class Fusion:
    operation: Operation
    stop: int
    apply: Callable[[tuple[Value, ...], tuple[bool, ...]], tuple[IntermediateEnclosure, ...] | None]


@dataclass(frozen=True)
class DotEpilogue:
    contraction: ia.ContractionSpec
    contract: Callable[
        [MixedIntervalPolynomial | PreparedMatmulPolynomial], MixedIntervalPolynomial
    ]
    contract_image: Callable[[IntervalRep], IntervalRep]


def _structural(operation: Operation) -> jex.core.Primitive | None:
    if operation.body is None and operation.binding is None and len(operation.eqns) == 1:
        return operation.eqns[0].primitive
    return None


def _point(value: Value) -> bool:
    poly = value.intermediate.enclosure
    return poly.num_coeffs == poly.num_real_coeffs == 1


def dot_epilogue(
    dot: Operation,
    bounded: jex.core.Var,
    weight: Value,
    shape: tuple[int, ...],
    dtype: np.dtype,
) -> DotEpilogue | None:
    if weight.mapped or not _point(weight):
        return None
    point = weight.intermediate.enclosure.real_coeffs[0]
    output = cast(ShapedArray, dot.outvars[0].aval)
    if point.dtype != dtype or output.dtype != dtype:
        return None
    on_left = dot.invars[0] == bounded
    params = dot.eqns[0].params
    axes = params["dimension_numbers"][0][0 if on_left else 1]
    contraction = ia.ContractionSpec(shape, axes)
    if not contraction.size:
        return None
    contract = partial(
        ipoly.matmul_by_point,
        point=point,
        point_weights=weight.point_weights,
        polynomial_on_left=on_left,
        output_shape=output.shape,
        output_dtype=output.dtype,
        **params,
    )

    def contract_image(image: IntervalRep) -> IntervalRep:
        lhs, rhs = (image, point) if on_left else (point, image)
        return cast(
            IntervalRep,
            ia.matrix_multiplication(lhs, rhs, point_weights=weight.point_weights, **params),
        )

    return DotEpilogue(contraction, contract, contract_image)


def _bind_cluster(
    span: tuple[Operation, ...],
    external: tuple[Atom, ...],
    outputs: tuple[jex.core.Var, ...],
    dot: Operation | None,
    dot_weight: Atom | None,
    context: Context,
    values: tuple[Value, ...],
    need_ranges: tuple[bool, ...],
) -> tuple[IntermediateEnclosure, ...] | None:
    dim, degree = context.arithmetic.dim, context.arithmetic.selection.degree
    aval = cast(ShapedArray, span[0].outvars[0].aval)
    dtype = np.dtype(aval.dtype)
    layout = working_coefficient_layout(dim, degree)
    features = tuple(aval.shape)
    ext = {id(var): i for i, var in enumerate(external)}
    compose = tuple(op.is_elementwise(context.registry) for op in span)
    data = {
        ext[id(var)]
        for op, is_compose in zip(span, compose, strict=True)
        for var in (op.invars[:1] if is_compose else op.invars)
        if id(var) in ext and not _point(values[ext[id(var)]])
    }
    if not data:
        return None
    data_indices = sorted(data)
    first = values[data_indices[0]]
    first_poly = first.intermediate.enclosure
    shape, mapped = first_poly.data_shape, first.mapped
    representation = type(first_poly.interval_coeffs)
    expected_shape = (context.region.shape[0], *features) if mapped else features
    if (
        shape != expected_shape
        or dtype != context.region.dtype
        or representation is not type(context.region)
        or any(value.mapped and not mapped for value in values)
        or not all(shape)
    ):
        return None
    try:
        boundary = get_dot_boundary(representation)
        context.arithmetic.validate_storage_dtype(dtype)
    except KeyError, ValueError:
        return None

    inputs = []
    for index in data_indices:
        value = values[index]
        poly = value.intermediate.enclosure
        image = value.intermediate.value_range
        stored = poly.num_real_coeffs, poly.num_interval_coeffs
        if (
            value.mapped != mapped
            or poly.data_shape != shape
            or poly.dtype != dtype
            or poly.dim != dim
            or poly.basis != "monomial"
            or type(poly.interval_coeffs) is not representation
            or poly.interval_coeffs.shape[1:] != shape
            or poly.interval_coeffs.dtype != dtype
            or not supports_coefficient_layout(stored, layout)
        ):
            return None
        if image is not None:
            if type(image) is not representation or image.dtype != dtype:
                return None
            try:
                if jnp.broadcast_shapes(image.shape, shape) != shape:
                    return None
            except ValueError:
                return None
        inputs.append(ClusterInput(index, stored, image is not None))

    registers = {id(external[inp.index]): i for i, inp in enumerate(inputs)}
    ranges = [inp.has_range for inp in inputs]
    params: list[ParameterLayout] = []
    param_ids: dict[int, int] = {}
    ops: list[ClusterOp] = []
    compositions = products = 0
    heavy = False
    for operation, is_compose in zip(span, compose, strict=True):
        sources = tuple(registers.get(id(var)) for var in operation.invars)
        register = len(inputs) + len(ops)
        op: ClusterOp
        if is_compose:
            src = sources[0]
            if src is None or any(source is not None for source in sources[1:]):
                return None
            operands = tuple(values[ext[id(var)]] for var in operation.invars[1:])
            if any(value.mapped or not _point(value) for value in operands):
                return None
            try:
                binding = operation.binding or bindings.resolve(
                    context.registry, operation.eqns[0], (None, *(v.static for v in operands))
                )
                if binding is None:
                    return None
                target = dispatch.plan(
                    binding.primitive,
                    first_poly,
                    context.arithmetic.selection,
                    binding.params,
                ).target
            except NotImplementedError, ValueError, TypeError:
                return None
            if (
                (
                    not target.allows_cluster
                    and len(span) > 1
                    and not (len(span) == 2 and len(ops) == 1 and isinstance(ops[0], AddConstOp))
                )
                or heavy
                or (target.heavy_registers and (compositions or products))
            ):
                return None
            heavy = target.heavy_registers
            compositions += 1
            op = ComposeOp(src, target, src if ranges[src] else None)
            has_range = True
        else:
            structural = _structural(operation)
            assert structural is not None
            kind = _ARITHMETIC[structural]
            if kind is NegOp:
                (src,) = sources
                if src is None:
                    return None
                op = NegOp(src)
                has_range = ranges[src]
            else:
                lhs, rhs = sources
                if lhs is not None and rhs is not None:
                    if kind is MulOp:
                        if heavy or products:
                            return None
                        products += 1
                    op = kind(lhs, rhs)
                    has_range = ranges[lhs] and ranges[rhs]
                elif (src := lhs if lhs is not None else rhs) is not None and kind in (
                    AddOp,
                    MulOp,
                ):
                    index = ext[id(operation.invars[0 if lhs is None else 1])]
                    point = values[index]
                    poly = point.intermediate.enclosure
                    if point.mapped or not _point(point) or poly.dtype != dtype or poly.dim != dim:
                        return None
                    try:
                        if jnp.broadcast_shapes(poly.data_shape, features) != features:
                            return None
                    except ValueError:
                        return None
                    if index not in param_ids:
                        param_ids[index] = len(params)
                        params.append(
                            "scalar" if not poly.data_shape else "shared" if mapped else "direct"
                        )
                    cls = AddConstOp if kind is AddOp else MulConstOp
                    op = cls(src, param_ids[index])
                    has_range = ranges[src]
                else:
                    return None
        ops.append(op)
        ranges.append(has_range)
        registers[id(operation.outvars[0])] = register

    epilogue = None
    if dot is not None:
        assert dot_weight is not None
        epilogue = dot_epilogue(dot, outputs[-1], values[ext[id(dot_weight)]], features, dtype)
        if epilogue is None or (need_ranges[-1] and not ranges[registers[id(outputs[-1])]]):
            return None
    epilogues = (None,) * (len(outputs) - 1) + (epilogue,)
    cluster_outputs = tuple(
        ClusterOutput(
            node,
            representation,
            want and ranges[node],
            item.contraction.size if item is not None else None,
            len(permutation(item.contraction, shape[:1] if mapped else ()))
            if item is not None and boundary.packed
            else 0,
        )
        for var, item, want in zip(outputs, epilogues, need_ranges, strict=True)
        for node in (registers[id(var)],)
    )
    ir = ClusterIR(dim, degree, dtype, tuple(inputs), tuple(params), tuple(ops), cluster_outputs)
    results = launch_cluster(
        ir,
        tuple(value.intermediate for value in values),
        context.region,
        mapped=mapped,
        parameters=tuple(
            values[index].intermediate.enclosure.real_coeffs[0] for index in param_ids
        ),
        contractions=tuple(item.contraction if item else None for item in epilogues),
    )
    if results is None:
        return None
    intermediates = []
    for (enclosure, image), item in zip(results, epilogues, strict=True):
        if item is not None:
            contract = jax.vmap(item.contract, in_axes=1, out_axes=1) if mapped else item.contract
            enclosure = contract(enclosure)
            if image is not None:
                image = (
                    jax.vmap(item.contract_image)(image) if mapped else item.contract_image(image)
                )
        assert isinstance(enclosure, MixedIntervalPolynomial)
        intermediates.append(IntermediateEnclosure(enclosure, image))
    return tuple(intermediates)


def extract_cluster(
    operations: tuple[Operation, ...],
    start: int,
    uses: Counter[jex.core.Var],
    ready: set[jex.core.Var],
    context: Context,
    *,
    stop_limit: int | None = None,
) -> Fusion | None:
    """Find the longest structurally eligible span; bind runtime metadata on apply."""

    if not context.optimize or context.trace_hook is not None:
        return None
    if not (1 <= context.arithmetic.dim <= 3 and 1 <= context.arithmetic.selection.degree <= 3):
        return None
    if len(operations[start].outvars) != 1:
        return None
    aval = operations[start].outvars[0].aval
    if not isinstance(aval, ShapedArray):
        return None
    dtype = aval.dtype
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        return None
    limit = min(len(operations), stop_limit if stop_limit is not None else len(operations))
    external: dict[int, Atom] = {}
    produced: set[jex.core.Var] = set()
    internal_uses: Counter[jex.core.Var] = Counter()
    end = start
    for operation in operations[start : min(start + MAX_CLUSTER_OPS, limit)]:
        structural = _structural(operation)
        if (
            not (operation.is_elementwise(context.registry) or structural in _ARITHMETIC)
            or len(operation.outvars) != 1
        ):
            break
        (out,) = operation.outvars
        if not isinstance(out, jex.core.Var) or isinstance(out, jex.core.DropVar):
            break
        output_aval = out.aval
        if not isinstance(output_aval, ShapedArray) or (
            output_aval.shape != aval.shape or output_aval.dtype != dtype
        ):
            break
        if any(
            isinstance(var, jex.core.Var) and var not in ready and var not in produced
            for var in operation.invars
        ):
            break
        for var in operation.invars:
            if isinstance(var, jex.core.Literal) or var not in produced:
                external[id(var)] = var
            else:
                internal_uses[var] += 1
        produced.add(out)
        end += 1
    if end == start:
        return None

    span = operations[start:end]
    last = span[-1].outvars[0]
    assert isinstance(last, jex.core.Var)
    live = tuple(
        out
        for operation in span
        for out in operation.outvars
        if isinstance(out, jex.core.Var) and uses[out] > internal_uses[out]
    )
    if not live:
        return None
    # Retain interface order even when earlier values are also graph outputs.
    dot = None
    weight = None
    fused_outputs = live
    if end < limit and last in live and uses[last] == 1:
        trailing = operations[end]
        if (
            _structural(trailing) is jax.lax.dot_general_p
            and len(trailing.invars) == 2
            and len(trailing.outvars) == 1
            and isinstance(trailing.outvars[0], jex.core.Var)
            and not isinstance(trailing.outvars[0], jex.core.DropVar)
            and trailing.invars.count(last) == 1
        ):
            point = trailing.invars[1 - trailing.invars.index(last)]
            if isinstance(point, jex.core.Literal) or point in ready:
                dot, weight = trailing, point
                external[id(point)] = point
                fused_outputs = (*live[:-1], dot.outvars[0])
    if end == start + 1 and (dot is None or not span[0].is_elementwise(context.registry)):
        return None
    stop = end + (dot is not None)
    operands = tuple(external.values())
    fused = Operation(
        tuple(eqn for op in operations[start:stop] for eqn in op.eqns), operands, fused_outputs
    )
    return Fusion(fused, stop, partial(_bind_cluster, span, operands, live, dot, weight, context))


def candidates(
    graph: Graph,
    context: Context,
) -> dict[int, tuple[Fusion, ...]]:
    operations = graph.operations
    uses = Counter(
        v
        for v in (*graph.closed.jaxpr.outvars, *(v for op in operations for v in op.invars))
        if isinstance(v, jex.core.Var)
    )
    ready = {*graph.closed.jaxpr.constvars, *graph.closed.jaxpr.invars}
    result = {}
    for start, operation in enumerate(operations):
        options = []
        limit = min(len(operations), start + MAX_CLUSTER_OPS + 1)
        while limit - start >= 2:
            fusion = extract_cluster(operations, start, uses, ready, context, stop_limit=limit)
            if fusion is None:
                break
            options.append(fusion)
            limit = fusion.stop - 1
        if options:
            result[start] = tuple(options)
        ready.update(var for var in operation.outvars if isinstance(var, jex.core.Var))
    return result
