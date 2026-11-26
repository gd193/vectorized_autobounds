"""Plan original Jaxprs, preserving constants, effects and source metadata.

Only the explicitly supported pure jit/remat adapters are transparent calls.
Composite reference traces are local to one plan, never a cache of device data.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.extend as jex
import numpy as np
from jax._src import ad_checkpoint, pjit, sharding_impls, source_info_util

from jnp_bounds import _composite_matching
from jnp_bounds.primitives import bindings


@dataclass(frozen=True)
class Operation:
    eqns: tuple[jex.core.JaxprEqn, ...]
    invars: tuple[jex.core.Var | jex.core.Literal, ...]
    outvars: tuple[jex.core.Var | jex.core.DropVar, ...]
    binding: bindings.Binding | None = None
    body: Graph | None = None

    def is_elementwise(self, registry: bindings.Registry) -> bool:
        return (
            self.body is None
            and len(self.outvars) == 1
            and bool(self.invars)
            and (
                self.binding is not None
                or (len(self.eqns) == 1 and self.eqns[0].primitive in registry.primitives)
            )
        )


@dataclass(frozen=True)
class Graph:
    closed: jex.core.ClosedJaxpr
    operations: tuple[Operation, ...]
    path: tuple[str, ...] = ()


def _location(path, eqn):
    shapes = ", ".join(str(v.aval) for v in eqn.invars)
    source = source_info_util.summarize(eqn.source_info)
    return f"{'/'.join((*path, eqn.primitive.name))} ({shapes}) at {source}"


def _call_body(eqn, path):
    """Validate execution metadata before interpreting a transparent call."""
    params = eqn.params
    if eqn.primitive is pjit.jit_p:
        allowed = {
            "jaxpr",
            "in_shardings",
            "out_shardings",
            "in_layouts",
            "out_layouts",
            "donated_invars",
            "ctx_mesh",
            "name",
            "keep_unused",
            "inline",
            "compiler_options_kvs",
        }
        invalid = set(params) - allowed
        invalid.update(
            k
            for k in ("in_shardings", "out_shardings")
            if any(s is not sharding_impls.UNSPECIFIED for s in params.get(k, ()))
        )
        invalid.update(
            k
            for k in ("in_layouts", "out_layouts")
            if any(s is not None for s in params.get(k, ()))
        )
        if any(params.get("donated_invars", ())):
            invalid.add("donated_invars")
        mesh = params.get("ctx_mesh")
        if mesh is not None and not mesh.empty:
            invalid.add("ctx_mesh")
        if params.get("compiler_options_kvs"):
            invalid.add("compiler_options_kvs")
        if invalid:
            raise NotImplementedError(
                f"nontransparent jit metadata {sorted(invalid)}: {_location(path, eqn)}"
            )
        closed = params["jaxpr"]
        if not isinstance(closed, jex.core.ClosedJaxpr):
            raise NotImplementedError(f"unsupported jit body: {_location(path, eqn)}")
        return closed
    if eqn.primitive is ad_checkpoint.remat_p:
        if (
            set(params) - {"jaxpr", "prevent_cse", "differentiated", "policy"}
            or params.get("differentiated", False)
            or params.get("policy") is not None
        ):
            raise NotImplementedError(f"unsupported checkpoint metadata: {_location(path, eqn)}")
        body = params["jaxpr"]
        if not isinstance(body, jex.core.Jaxpr) or body.constvars:
            raise NotImplementedError(f"unsupported checkpoint body: {_location(path, eqn)}")
        return jex.core.ClosedJaxpr(body, ())
    return None


def _has_graph(value):
    if isinstance(value, (jex.core.Jaxpr, jex.core.ClosedJaxpr)):
        return True
    if isinstance(value, dict):
        return any(_has_graph(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(_has_graph(v) for v in value)
    return False


def _external_vars(eqns):
    produced, seen, external = set(), set(), []
    for eqn in eqns:
        for var in eqn.invars:
            if isinstance(var, jex.core.Var) and var not in produced and var not in seen:
                external.append(var)
                seen.add(var)
        produced.update(eqn.outvars)
    return tuple(external)


def _signature(var):
    return (var.aval.shape, var.aval.dtype, var.aval.weak_type)


def _reference(function, args, references):
    signature = tuple(_signature(v) for v in args)
    key = (id(function), signature)
    if key not in references:
        abstract = tuple(
            jax.ShapeDtypeStruct(shape, dtype, weak_type=weak) for shape, dtype, weak in signature
        )
        try:
            references[key] = jax.make_jaxpr(function)(*abstract)
        except TypeError, ValueError:
            # This callable has no reference pattern for the operand dtype/shape.
            references[key] = None
    return references[key]


def _composite_matches(closed, index, registry, references, constants, last_use, available):
    eqns = closed.jaxpr.eqns
    first = eqns[index]
    # In a unary pattern, every external operand except the callable input
    # must be a known capture. Usually the input occurs immediately; a prefix
    # using only literals/captures needs the live signatures available at this
    # boundary instead. Never scan successively longer tails of the graph.
    inputs = _external_vars((first,))
    dynamic = tuple(v for v in inputs if v not in constants)
    if dynamic:
        candidates = dynamic
    else:
        for signature, (_, end) in tuple(available.items()):
            if end < index:
                del available[signature]
        candidates = tuple(v for v, _ in available.values())
    matches = []
    for function, binding in registry.composites:
        signatures = set()
        for var in candidates:
            args = (var,)
            # Scalar enclosure bindings act on floating operands; predicates
            # and integer bookkeeping use ordinary transfer rules.
            if not np.issubdtype(args[0].aval.dtype, np.floating):
                continue
            signature = _signature(var)
            if signature in signatures:
                continue
            signatures.add(signature)
            reference = _reference(function, args, references)
            if reference is None:
                continue
            count = len(reference.jaxpr.eqns)
            span = tuple(eqns[index : index + count])
            if not count or len(span) != count or reference.jaxpr.effects:
                continue
            mapping = _composite_matching.match_equations(reference.jaxpr.eqns, span)
            if mapping is None or any(v not in mapping for v in reference.jaxpr.invars):
                continue
            if any(
                p not in mapping
                or mapping[p] not in constants
                or not _composite_matching.equivalent(c, constants[mapping[p]])
                for p, c in zip(reference.jaxpr.constvars, reference.consts, strict=True)
            ):
                continue
            if any(
                isinstance(v, jex.core.Literal) or v not in mapping for v in reference.jaxpr.outvars
            ):
                continue
            outputs = tuple(mapping[v] for v in reference.jaxpr.outvars)
            internal = {v for e in span for v in e.outvars} - set(outputs)
            if any(last_use.get(v, -1) >= index + count for v in internal):
                continue
            external = _external_vars(span)
            if set(external) != {
                mapping[v] for v in (*reference.jaxpr.invars, *reference.jaxpr.constvars)
            }:
                continue
            # Inputs follow callable order, followed by retained captured constants.
            inputs = tuple(
                mapping[v] for v in (*reference.jaxpr.invars, *reference.jaxpr.constvars)
            )
            matches.append(Operation(span, inputs, outputs, binding))
    if not matches:
        return None
    size = max(len(op.eqns) for op in matches)
    largest = [op for op in matches if len(op.eqns) == size]
    if len(largest) != 1:
        raise ValueError(f"ambiguous composite registrations at equation {index}")
    return largest[0]


def _concrete_static(value):
    if any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(value)):
        return None
    return value


def plan(
    closed: jex.core.ClosedJaxpr,
    registry: bindings.Registry,
    *,
    path=(),
    known_static_inputs=None,
) -> Graph:
    """Plan a pure graph; known inputs carry enclosing constant provenance.

    Eager runtime arguments are not known static inputs. The provenance is
    transient and is never attached to the returned execution plan.
    """
    graph, _ = _plan(closed, registry, path, known_static_inputs)
    return graph


def _plan(closed, registry, path, known_static_inputs):
    """Return planning provenance separately so it cannot outlive planning."""
    if not isinstance(closed, jex.core.ClosedJaxpr):
        raise TypeError("plan needs a ClosedJaxpr")
    if closed.jaxpr.effects:
        bad = next((e for e in closed.jaxpr.eqns if e.effects), None)
        location = _location(path, bad) if bad is not None else "/".join(path)
        raise NotImplementedError(f"effects are unsupported: {location}")
    if known_static_inputs is None:
        known_static_inputs = (None,) * len(closed.jaxpr.invars)
    if len(known_static_inputs) != len(closed.jaxpr.invars):
        raise ValueError("static input provenance arity does not match graph inputs")
    operations, references = [], {}
    constants = {
        var: known
        for var, value in zip(
            (*closed.jaxpr.constvars, *closed.jaxpr.invars),
            (*closed.consts, *known_static_inputs),
            strict=True,
        )
        if (known := _concrete_static(value)) is not None
    }
    last_use = {
        var: i
        for i, eqn in enumerate(closed.jaxpr.eqns)
        for var in eqn.invars
        if isinstance(var, jex.core.Var)
    }
    last_use.update(
        (var, len(closed.jaxpr.eqns))
        for var in closed.jaxpr.outvars
        if isinstance(var, jex.core.Var)
    )
    available = {}

    def retain_signatures(variables):
        for var in variables:
            if not isinstance(var, jex.core.Var) or not np.issubdtype(var.aval.dtype, np.floating):
                continue
            signature = _signature(var)
            end = last_use.get(var, -1)
            if signature not in available or end > available[signature][1]:
                available[signature] = (var, end)

    retain_signatures((*closed.jaxpr.constvars, *closed.jaxpr.invars))

    def known(var):
        return var.val if isinstance(var, jex.core.Literal) else constants.get(var)

    index = 0
    while index < len(closed.jaxpr.eqns):
        eqn = closed.jaxpr.eqns[index]
        static = None
        nested = _call_body(eqn, (*path, str(index)))
        operation = _composite_matches(
            closed, index, registry, references, constants, last_use, available
        )
        if operation is None:
            entry = registry.primitives.get(eqn.primitive)
            # Operand-dependent resolvers run only for bounded operations in the
            # interpreter, after point-valued native evaluation has been considered.
            binding = entry if isinstance(entry, bindings.Binding) else None
            body = None
            if binding is None:
                if nested is not None:
                    name = eqn.params.get("name", eqn.primitive.name)
                    body, static = _plan(
                        nested,
                        registry,
                        (*path, f"{index}:{name}"),
                        tuple(known(v) for v in eqn.invars),
                    )
                elif (
                    eqn.primitive.call_primitive
                    or _has_graph(eqn.params)
                    or eqn.primitive.name in {"custom_jvp_call", "custom_vjp_call"}
                ):
                    raise NotImplementedError(
                        f"unsupported call/control-flow or custom derivative: {_location((*path, str(index)), eqn)}"
                    )
            operation = Operation((eqn,), tuple(eqn.invars), tuple(eqn.outvars), binding, body)
        operations.append(operation)
        if static is None:
            static = static_outputs(operation, tuple(known(v) for v in operation.invars))
        if len(static) != len(operation.outvars):
            raise ValueError("static output provenance arity does not match operation")
        constants.update(
            (var, value)
            for var, value in zip(operation.outvars, static, strict=True)
            if value is not None and not isinstance(var, jex.core.DropVar)
        )
        retain_signatures(var for source in operation.eqns for var in source.outvars)
        index += len(operation.eqns)
    return Graph(closed, tuple(operations), tuple(path)), tuple(
        known(v) for v in closed.jaxpr.outvars
    )


def eval_operation(operation: Operation, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Bind the original native equations, normalizing multiple-results once."""
    if len(inputs) != len(operation.invars):
        raise ValueError("operation input arity mismatch")
    env = {
        var: value
        for var, value in zip(operation.invars, inputs, strict=True)
        if isinstance(var, jex.core.Var)
    }

    def read(var):
        return var.val if isinstance(var, jex.core.Literal) else env[var]

    for eqn in operation.eqns:
        answer = eqn.primitive.bind(*(read(v) for v in eqn.invars), **eqn.params)
        outputs = tuple(answer) if eqn.primitive.multiple_results else (answer,)
        if len(outputs) != len(eqn.outvars):
            raise ValueError(f"native {eqn.primitive} output arity mismatch")
        for var, value in zip(eqn.outvars, outputs, strict=True):
            env[var] = value
    return tuple(read(v) for v in operation.outvars)


_STATIC_PRIMITIVES = frozenset(
    (
        jax.lax.reshape_p,
        jax.lax.squeeze_p,
        jax.lax.broadcast_in_dim_p,
        jax.lax.convert_element_type_p,
        jax.lax.transpose_p,
        jax.lax.copy_p,
        jax.lax.stop_gradient_p,
        jax.lax.slice_p,
        jax.lax.rev_p,
    )
)


def static_outputs(
    operation: Operation, known_inputs: tuple[Any | None, ...]
) -> tuple[Any | None, ...]:
    """Propagate only concrete static shape/cast operations, never runtime tracers."""
    if len(known_inputs) != len(operation.invars):
        raise ValueError("static input provenance arity does not match operation")
    unknown = (None,) * len(operation.outvars)
    if (
        len(operation.eqns) != 1
        or operation.body is not None
        or operation.eqns[0].primitive not in _STATIC_PRIMITIVES
        or operation.eqns[0].effects
        or any(v is None for v in known_inputs)
        or any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(known_inputs))
    ):
        return unknown
    with jax.ensure_compile_time_eval():
        outputs = eval_operation(operation, known_inputs)
    if any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(outputs)):
        return unknown
    return outputs
