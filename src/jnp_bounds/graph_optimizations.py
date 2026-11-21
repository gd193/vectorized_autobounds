"""Warp composition groupings over the original planned operations."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

import jax
import jax.extend as jex
import jax.numpy as jnp
from jax.core import ShapedArray

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.enclosure_arithmetic import (
    _resolve_compute_dtype,  # pyright: ignore[reportPrivateUsage]
    _warp_returns_value_range,  # pyright: ignore[reportPrivateUsage]
)
from jnp_bounds.primitives import bindings, catalog, dispatch
from jnp_bounds.tracing import Graph, Operation
from jnp_bounds.types import IntermediateEnclosure, Interval, MidpointRadius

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


def _elementwise(operation: Operation, registry: bindings.Registry) -> bool:
    return (
        operation.body is None
        and len(operation.outvars) == 1
        and bool(operation.invars)
        and (
            operation.binding is not None
            or (len(operation.eqns) == 1 and operation.eqns[0].primitive in registry.primitives)
        )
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
    inputs = (*operations[start].invars, *activation.invars[1:]) if with_bias else activation.invars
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
        selection = arithmetic.selection
        inner_value = values[0]
        bias = None
        if with_bias:
            points = [
                i
                for i, value in enumerate(values[:2])
                if value.intermediate.is_constant()
                and value.intermediate.enclosure.num_real_coeffs == 1
                and not value.mapped
            ]
            if len(points) != 1:
                return None
            bias = values[points[0]].intermediate.enclosure.real_coeffs[0]
            inner_value = values[1 - points[0]]
        if inner_value.intermediate.is_constant():
            return None
        inner = inner_value.intermediate.enclosure
        mapped = inner_value.mapped
        if inner.dtype not in (jnp.float32, jnp.float64) or inner.dtype != context.region.dtype:
            return None
        if bias is not None:
            feature_shape = inner.data_shape[1:] if mapped else inner.data_shape
            try:
                broadcast_shape = jnp.broadcast_shapes(bias.shape, feature_shape)
            except ValueError:
                return None
            if bias.dtype != inner.dtype or broadcast_shape != feature_shape:
                return None

        first_parameter = 2 if with_bias else 1
        operands = values[first_parameter : first_parameter + len(activation.invars) - 1]
        if any(value.mapped for value in operands):
            return None
        binding = activation.binding
        try:
            if binding is None:
                binding = bindings.resolve(
                    context.registry, activation.eqns[0], (None, *(v.static for v in operands))
                )
            if binding is None:
                return None
            # The plan checks degree, basis, supported coefficient layouts and
            # the provider's Warp algorithm for this dtype and static parameters.
            selected = dispatch.plan(binding.primitive, inner, selection, binding.params)
        except NotImplementedError:
            return None
        assert isinstance(selected, dispatch.WarpPlan)

        prepare_size = 0
        contract = None
        image_contract: Callable[[Interval], Interval] | None = None
        if dot is not None:
            assert point_index is not None
            weight = values[-1]
            if not weight.intermediate.is_constant() or weight.mapped:
                return None
            point_poly = weight.intermediate.enclosure
            output = cast(ShapedArray, dot.outvars[0].aval)
            if not (
                isinstance(inner.interval_coeffs, MidpointRadius)
                and selection.dim == 3
                and selection.degree == 2
                and inner.dtype == jnp.float32
                and len(point_poly.data_shape) == 2
                and point_poly.num_real_coeffs == 1
                and point_poly.dtype == output.dtype == inner.dtype
            ):
                return None
            params = dot.eqns[0].params
            axes = params["dimension_numbers"][0][1 - point_index]
            input_shape = cast(ShapedArray, activation.outvars[0].aval).shape
            prepare_size = math.prod(input_shape[axis] for axis in axes)
            if not prepare_size:
                return None
            point = point_poly.real_coeffs[0]
            contract = partial(
                ipoly.matmul_by_point,
                point=point,
                point_abs=weight.magnitude,
                polynomial_on_left=point_index == 1,
                output_shape=output.shape,
                output_dtype=output.dtype,
                **params,
            )

            def contract_image(image: Interval) -> Interval:
                lhs, rhs = (image, point) if point_index == 1 else (point, image)
                return cast(
                    Interval,
                    ia.matrix_multiplication(lhs, rhs, point_abs=weight.magnitude, **params),
                )

            image_contract = contract_image

        supplied_range = inner_value.intermediate.trust_region
        if bias is not None and supplied_range is not None:
            supplied_range = ia.add(Interval(*ia.endpoints(supplied_range)), Interval(bias, bias))
        compute_dtype = _resolve_compute_dtype(arithmetic.precision_mode, inner.dtype)
        provider = catalog.get(binding.primitive, selected.provider)
        with_range = _warp_returns_value_range(provider, compute_dtype, selected.params)
        from jnp_bounds.warp_kernels.api import compose_enclosure

        result = compose_enclosure(
            inner,
            context.region,
            degree=selection.degree,
            primitive=binding.primitive,
            provider=selected.provider,
            algorithm=selected.algorithm,
            params=selected.params,
            bias=bias,
            batched=mapped,
            fused=selected.fused,
            prepare_matmul=prepare_size,
            compute_dtype=compute_dtype,
            supplied_range=supplied_range,
            return_value_range=with_range,
        )
        result, image = result if with_range else (result, None)
        if contract is not None:
            result = (
                jax.vmap(contract, in_axes=1, out_axes=1)(result) if mapped else contract(result)
            )
        if image is not None and image_contract is not None:
            image = jax.vmap(image_contract)(image) if mapped else image_contract(image)
        return (IntermediateEnclosure(enclosure=result, trust_region=image),)

    return Fusion(operation, stop, apply)


def candidates(graph: Graph, context: Context) -> dict[int, tuple[Fusion, ...]]:
    """Find single-use adjacent spans, preferring the longest eligible lowering."""
    if not context.optimize:
        return {}
    arithmetic = context.arithmetic
    selection = arithmetic.selection
    dtype = arithmetic.policy.storage_dtype
    if selection.backend not in ("warp", "warp_fused") or arithmetic.precision_mode not in (
        None,
        "fp32" if dtype == jnp.float32 else "fp64",
    ):
        return {}
    dot_enabled = (
        selection.backend == "warp_fused"
        and arithmetic.precision_mode in (None, "fp32")
        and dtype == jnp.float32
        and selection.dim == 3
        and selection.degree == 2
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
            if _elementwise(activation, context.registry) and (
                not with_bias
                or (uses[first.outvars[0]] == 1 and activation.invars[0] == first.outvars[0])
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
        ready.update(first.outvars)
    return result
