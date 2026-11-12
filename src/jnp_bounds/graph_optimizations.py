"""Existing Warp composition groupings over the original planned operations."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.extend as jex
import jax.numpy as jnp

from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.primitives import bindings, dispatch
from jnp_bounds.tracing import Graph, Operation
from jnp_bounds.types import IntermediateEnclosure, MidpointRadius

if TYPE_CHECKING:
    from jnp_bounds.interpreter import Context, Value


@dataclass(frozen=True)
class Fusion:
    operation: Operation
    stop: int
    apply: Callable[[tuple[Value, ...]], tuple[IntermediateEnclosure, ...] | None]


def _primitive(operation: Operation, primitive: jex.core.Primitive) -> bool:
    return (
        operation.body is None
        and operation.binding is None
        and len(operation.eqns) == 1
        and operation.eqns[0].primitive is primitive
        and len(operation.outvars) == 1
    )


def _softplus(operation: Operation) -> bool:
    return (
        operation.body is None
        and operation.binding == bindings.Binding("softplus")
        and len(operation.invars) == len(operation.outvars) == 1
    )


def _candidate(
    operations: tuple[Operation, ...],
    start: int,
    activation_index: int,
    stop: int,
    context: Context,
) -> Fusion:
    """Bind one lowering; all runtime operands arrive from the interpreter."""
    activation = operations[activation_index]
    with_bias = start != activation_index
    with_dot = stop > activation_index + 1
    inputs = operations[start].invars
    dot = operations[stop - 1] if with_dot else None
    point_index = None
    if dot is not None:
        point_index = 1 - dot.invars.index(activation.outvars[0])
        inputs = (*inputs, dot.invars[point_index])
    operation = Operation(
        eqns=tuple(eqn for op in operations[start:stop] for eqn in op.eqns),
        invars=tuple(inputs),
        outvars=operations[stop - 1].outvars,
    )

    def apply(values: tuple[Value, ...]) -> tuple[IntermediateEnclosure, ...] | None:
        arithmetic = context.arithmetic
        if any(value.intermediate.enclosure.dim != arithmetic.dim for value in values):
            return None
        mapped = any(value.mapped for value in values)
        bias_value = None
        if with_bias:
            points = [
                i
                for i, value in enumerate(values[:2])
                if value.intermediate.is_constant() and not value.mapped
            ]
            if len(points) != 1:
                return None
            bias_value = values[points[0]].intermediate
            bias_poly = bias_value.enclosure
            inner = values[1 - points[0]].intermediate.enclosure
            dim = arithmetic.selection.dim
            feature_shape = inner.data_shape[1:] if mapped else inner.data_shape
            try:
                broadcast_shape = jnp.broadcast_shapes(bias_poly.data_shape, feature_shape)
            except ValueError:
                return None
            if not (
                inner.num_real_coeffs == dim + 1
                and inner.num_interval_coeffs in (0, dim * (dim + 1) // 2)
                and inner.basis == "monomial"
                and bias_poly.dtype == inner.dtype
                and broadcast_shape == feature_shape
            ):
                return None
        else:
            inner = values[0].intermediate.enclosure
            if not (
                inner.num_real_coeffs == 4
                and inner.num_interval_coeffs in (0, 6)
                and inner.basis == "monomial"
            ):
                return None

        prepare_size = 0
        contract = None
        if dot is not None:
            assert point_index is not None
            weight = values[-1]
            if not weight.intermediate.is_constant() or weight.mapped:
                return None
            point_poly = weight.intermediate.enclosure
            output = dot.outvars[0].aval
            if not (
                inner.num_real_coeffs == 4
                and inner.num_interval_coeffs in (0, 6)
                and inner.basis == "monomial"
                and isinstance(inner.interval_coeffs, MidpointRadius)
                and len(point_poly.data_shape) == 2
                and point_poly.dtype == inner.dtype == output.dtype
            ):
                return None
            params = dot.eqns[0].params
            axes = params["dimension_numbers"][0][1 - point_index]
            input_shape = activation.outvars[0].aval.shape
            prepare_size = math.prod(input_shape[axis] for axis in axes)
            if not prepare_size:
                return None
            contract = partial(
                ipoly.matmul_by_point,
                point=weight.intermediate.constant_value(),
                point_abs=weight.magnitude,
                polynomial_on_left=point_index == 1,
                output_shape=output.shape,
                output_dtype=output.dtype,
                **params,
            )

        binding = activation.binding
        assert binding is not None
        selected = dispatch.plan(binding.primitive, inner, arithmetic.selection, binding.params)
        assert isinstance(selected, dispatch.WarpPlan)
        from jnp_bounds.warp_kernels.api import compose_enclosure

        result = compose_enclosure(
            inner,
            context.region,
            primitive=binding.primitive,
            provider=selected.provider,
            algorithm=selected.algorithm,
            params=selected.params,
            bias=None if bias_value is None else bias_value.constant_value(),
            batched=mapped,
            fused=selected.fused,
            prepare_matmul=prepare_size,
        )
        if contract is not None:
            result = (
                jax.vmap(contract, in_axes=1, out_axes=1)(result) if mapped else contract(result)
            )
        arithmetic._validate_taylor_enclosure(result)
        return (IntermediateEnclosure(enclosure=result),)

    return Fusion(operation, stop, apply)


def candidates(graph: Graph, context: Context) -> dict[int, tuple[Fusion, ...]]:
    """Find single-use adjacent spans, preferring the longest eligible lowering."""
    if not context.optimize:
        return {}
    arithmetic = context.arithmetic
    selection = arithmetic.selection
    dtype = arithmetic.policy.storage_dtype
    bias_enabled = (
        selection.degree == 2
        and selection.algorithm == "softplus_cheap"
        and selection.backend in ("warp", "warp_fused")
        and arithmetic.precision_mode in (None, "fp32" if dtype == jnp.float32 else "fp64")
    )
    if not bias_enabled:
        return {}
    dot_enabled = (
        selection.backend == "warp_fused"
        and arithmetic.precision_mode in (None, "fp32")
        and dtype == jnp.float32
        and selection.dim == 3
        and isinstance(context.region, MidpointRadius)
    )
    operations = graph.operations
    uses = Counter(
        var
        for var in [*graph.closed.jaxpr.outvars, *(v for op in operations for v in op.invars)]
        if isinstance(var, jex.core.Var)
    )
    ready = {*graph.closed.jaxpr.constvars, *graph.closed.jaxpr.invars}
    result = {}
    for start, first in enumerate(operations):
        activation_index = start
        with_bias = _primitive(first, jax.lax.add_p) and len(first.invars) == 2
        if with_bias:
            activation_index += 1
        if activation_index < len(operations):
            activation = operations[activation_index]
            if _softplus(activation) and (
                not with_bias
                or (uses[first.outvars[0]] == 1 and activation.invars == first.outvars)
            ):
                options = []
                dot_index = activation_index + 1
                if dot_enabled and dot_index < len(operations):
                    dot = operations[dot_index]
                    if (
                        uses[activation.outvars[0]] == 1
                        and _primitive(dot, jax.lax.dot_general_p)
                        and len(dot.invars) == 2
                        and activation.outvars[0] in dot.invars
                    ):
                        point = dot.invars[1 - dot.invars.index(activation.outvars[0])]
                        if isinstance(point, jex.core.Literal) or point in ready:
                            options.append(
                                _candidate(
                                    operations, start, activation_index, dot_index + 1, context
                                )
                            )
                if with_bias:
                    options.append(
                        _candidate(
                            operations, start, activation_index, activation_index + 1, context
                        )
                    )
                if options:
                    result[start] = tuple(options)
        ready.update(var for var in first.outvars if isinstance(var, jex.core.Var))
    return result
