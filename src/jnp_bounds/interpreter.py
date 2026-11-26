"""Execute an annotated Jaxpr plan with enclosure and query-axis metadata."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

import jax
import jax.extend as jex

from jnp_bounds import graph_optimizations, interval_arithmetic, tracing
from jnp_bounds import intermediate_enclosures as rules
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.primitives import bindings
from jnp_bounds.types import (
    IntermediateEnclosure,
    IntervalRep,
    MixedIntervalPolynomial,
    ScalarRadius,
)


@dataclass(frozen=True)
class Value:
    intermediate: IntermediateEnclosure
    mapped: bool = False
    static: Any = None
    magnitude: Any = None


@dataclass(frozen=True)
class Context:
    arithmetic: TaylorEnclosureArithmetic
    make_arithmetic: Callable
    region: IntervalRep
    registry: bindings.Registry
    batched: bool = False
    optimize: bool = True
    trace_hook: Callable | None = None


# Integer pytree prefixes: coefficient axis 1 and trust-region axis 0.
_QUERY_AXES = IntermediateEnclosure(cast(Any, 1), cast(Any, 0))


def _point(value: IntermediateEnclosure) -> bool:
    polynomial = value.enclosure
    return polynomial.num_coeffs == polynomial.num_real_coeffs == 1


def _location(graph, operation, context) -> str:
    sources = ", ".join(str(eqn.primitive) for eqn in operation.eqns)
    operands = ", ".join(str(var.aval) for var in operation.invars)
    selection = context.arithmetic.selection
    path = "/".join(graph.path) or "<root>"
    source = operation.eqns[0].source_info if operation.eqns else "unknown source"
    return (
        f"{path}: {sources}({operands}), degree={selection.degree}, "
        f"backend={selection.backend}, providers={selection.providers}; source={source}"
    )


def _boundary(operation, outputs, mapped, context, *, compact=True):
    """Check arity, coefficient/query layout and dtype, then compact storage."""
    if not isinstance(outputs, tuple) or len(outputs) != len(operation.outvars):
        raise ValueError(
            f"Expected {len(operation.outvars)} enclosure outputs, got "
            f"{len(outputs) if isinstance(outputs, tuple) else type(outputs).__name__}"
        )
    compacted = []
    mapped_outputs = mapped if isinstance(mapped, tuple) else (mapped,) * len(outputs)
    for var, output, output_mapped in zip(operation.outvars, outputs, mapped_outputs, strict=True):
        if not isinstance(output, IntermediateEnclosure):
            raise TypeError(
                f"Transfer returned {type(output).__name__}, expected IntermediateEnclosure"
            )
        polynomial = output.enclosure
        shape = ((context.region.shape[0],) if output_mapped else ()) + tuple(var.aval.shape)
        if polynomial.data_shape != shape:
            raise ValueError(f"Expected output shape {shape}, got {polynomial.data_shape}")
        if polynomial.dtype != var.aval.dtype:
            raise TypeError(f"Expected output dtype {var.aval.dtype}, got {polynomial.dtype}")
        if (
            polynomial.real_coeffs.shape[1:] != shape
            or polynomial.interval_coeffs.shape[1:] != shape
        ):
            raise ValueError("Coefficient blocks must share the output data shape")
        if (
            polynomial.real_coeffs.dtype != var.aval.dtype
            or polynomial.interval_coeffs.dtype != var.aval.dtype
        ):
            raise TypeError("Coefficient blocks must share the output dtype")
        context.arithmetic._validate_taylor_enclosure(polynomial)
        stored = polynomial.interval_coeffs
        axis = -1 if var.aval.shape else None
        if compact and isinstance(stored, ScalarRadius) and (
            stored.vector_axis != axis
            or stored.radius.shape != (stored.shape if axis is None else (*stored.shape[:-1], 1))
        ):
            top = interval_arithmetic.scalar_radius_compact(
                interval_arithmetic.scalar_radius_expand(stored), vector_axis=axis,
            )
            output = IntermediateEnclosure(
                MixedIntervalPolynomial(
                    polynomial.real_coeffs, top, dim=polynomial.dim, basis=polynomial.basis
                ),
                output.trust_region,
            )
        compacted.append(output)
    return tuple(compacted)


def evaluate(
    graph: tracing.Graph,
    inputs: tuple[Value, ...],
    context: Context,
    *,
    range_outputs: tuple[int, ...] | None = None,
) -> tuple[Value, ...]:
    """Evaluate original graph variables; no backend or primitive semantics live here."""
    ranges: dict[tuple[str, ...], set[jex.core.Var]] = {}

    def collect(body: tracing.Graph, requested):
        """Propagate range demand from graph outputs and composition inputs."""
        needed = {var for var in requested if isinstance(var, jex.core.Var)}
        for op in reversed(body.operations):
            if op.body is not None:
                child = op.body.closed.jaxpr
                outputs = zip(child.outvars, op.outvars, strict=True)
                inner = collect(op.body, (v for v, out in outputs if out in needed))
                inputs = zip(op.invars, child.invars, strict=True)
                operands = (arg for arg, v in inputs if v in inner)
            elif op.is_elementwise(context.registry):
                # Composition always consumes its input range to refine the enclosure.
                operands = op.invars[:1]
            elif any(var in needed for var in op.outvars):
                operands = op.invars
            else:
                continue
            needed.update(v for v in operands if isinstance(v, jex.core.Var))
        ranges[body.path] = needed
        return needed

    outputs = graph.closed.jaxpr.outvars
    if context.trace_hook is None:
        collect(graph, outputs if range_outputs is None else (outputs[i] for i in range_outputs))
    return _evaluate(graph, inputs, context, ranges)


def _evaluate(
    graph: tracing.Graph,
    inputs: tuple[Value, ...],
    context: Context,
    ranges: dict[tuple[str, ...], set[jex.core.Var]],
) -> tuple[Value, ...]:
    jaxpr = graph.closed.jaxpr
    if len(inputs) != len(jaxpr.invars):
        raise ValueError(f"{graph.path}: expected {len(jaxpr.invars)} inputs, got {len(inputs)}")
    if any(value.intermediate.enclosure.dim != context.arithmetic.dim for value in inputs):
        raise ValueError(f"{graph.path}: input polynomial dimension does not match the bound walk")
    if len(graph.closed.consts) != len(jaxpr.constvars):
        raise ValueError(f"{graph.path}: closed constants do not match constvars")
    env = dict(zip(jaxpr.invars, inputs, strict=True))
    for var, constant in zip(jaxpr.constvars, graph.closed.consts, strict=True):
        env[var] = Value(
            rules.constant_intermediate_enclosure(
                constant, dim=context.arithmetic.dim, like=context.region
            ),
            static=None if isinstance(constant, jax.core.Tracer) else constant,
        )

    def read(var):
        if isinstance(var, jex.core.Literal):
            return Value(
                rules.constant_intermediate_enclosure(
                    var.val, dim=context.arithmetic.dim, like=context.region
                ),
                static=var.val,
            )
        return env[var]

    def store(operation, outputs):
        for var, value in zip(operation.outvars, outputs, strict=True):
            if not isinstance(var, jex.core.DropVar):
                env[var] = value

    def needs_range(var):
        return context.trace_hook is not None or var in ranges[graph.path]

    fusions = graph_optimizations.candidates(graph, context) if context.optimize else {}
    index = 0
    while index < len(graph.operations):
        operation = graph.operations[index]
        fused = False
        for fusion in fusions.get(index, ()):
            external = tuple(read(var) for var in fusion.operation.invars)
            try:
                results = fusion.apply(external, any(map(needs_range, fusion.operation.outvars)))
                if results is None:
                    continue
                mapped = any(value.mapped for value in external)
                results = _boundary(fusion.operation, results, mapped, context)
            except (NotImplementedError, ValueError, TypeError, KeyError) as error:
                raise type(error)(
                    f"{_location(graph, fusion.operation, context)}: {error}"
                ) from error
            outputs = tuple(Value(result, mapped=mapped) for result in results)
            store(fusion.operation, outputs)
            if context.trace_hook is not None:
                context.trace_hook(
                    fusion.operation,
                    tuple(value.intermediate for value in external),
                    results,
                    context.region,
                )
            index = fusion.stop
            fused = True
            break
        if fused:
            continue

        values = tuple(read(var) for var in operation.invars)
        mapped = any(value.mapped for value in values)
        try:
            if operation.body is not None:
                # Metadata follows argument binding across arbitrary transparent calls.
                outputs = _evaluate(operation.body, values, context, ranges)
                results = _boundary(
                    operation,
                    tuple(value.intermediate for value in outputs),
                    tuple(value.mapped for value in outputs),
                    context,
                    compact=False,
                )
                outputs = tuple(
                    replace(value, intermediate=result)
                    for value, result in zip(outputs, results, strict=True)
                )
            else:
                need_range = any(map(needs_range, operation.outvars))
                binding = operation.binding
                if (
                    binding is None
                    and len(operation.eqns) == 1
                    and any(not _point(value.intermediate) for value in values)
                ):
                    binding = bindings.resolve(
                        context.registry, operation.eqns[0], tuple(value.static for value in values)
                    )

                def propagate(
                    region,
                    *intermediates,
                    operation=operation,
                    mapped=mapped,
                    values=values,
                    binding=binding,
                    need_range=need_range,
                ):
                    if all(_point(value) for value in intermediates):
                        native = tracing.eval_operation(
                            operation, tuple(value.constant_value() for value in intermediates)
                        )
                        return tuple(
                            rules.constant_intermediate_enclosure(
                                value, dim=context.arithmetic.dim, like=region
                            )
                            for value in native
                        )
                    arithmetic = context.make_arithmetic(region) if mapped else context.arithmetic
                    local_values = tuple(
                        replace(value, intermediate=intermediate)
                        for value, intermediate in zip(values, intermediates, strict=True)
                    )
                    return rules.apply(
                        operation, local_values, arithmetic, binding, need_range=need_range
                    )

                intermediates = tuple(value.intermediate for value in values)
                if (
                    mapped
                    and any(not _point(value) for value in intermediates)
                    and rules.supports_batched(binding, context.arithmetic)
                ):
                    results = rules.apply(
                        operation,
                        values,
                        context.arithmetic,
                        binding,
                        query_region=context.region,
                        need_range=need_range,
                    )
                elif mapped:
                    results = jax.vmap(
                        propagate,
                        in_axes=(0, *(_QUERY_AXES if value.mapped else None for value in values)),
                        out_axes=tuple(_QUERY_AXES for _ in operation.outvars),
                    )(context.region, *intermediates)
                else:
                    results = propagate(context.region, *intermediates)
                results = _boundary(operation, results, mapped, context)
                static = tracing.static_outputs(operation, tuple(value.static for value in values))
                if len(static) != len(results):
                    raise ValueError("Static provenance output arity does not match operation")
                outputs = tuple(
                    Value(result, mapped=mapped, static=known)
                    for result, known in zip(results, static, strict=True)
                )
                if context.trace_hook is not None:
                    context.trace_hook(operation, intermediates, results, context.region)
        except (NotImplementedError, ValueError, TypeError, KeyError) as error:
            raise type(error)(f"{_location(graph, operation, context)}: {error}") from error
        store(operation, outputs)
        index += 1
    return tuple(read(var) for var in jaxpr.outvars)
