"""Storage and contraction metadata for register-cluster epilogues."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.extend as jex
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.runtime.constants import hexfloat
from jnp_bounds.tracing import Graph, Operation
from jnp_bounds.types import Interval, MidpointRadius


@dataclass(frozen=True)
class DotBoundarySpec:
    name: str
    representation: type
    header: str
    cpp_codec: str
    prepared_buffers: int
    emit_constants: Callable[[int, np.dtype], str]
    build_prepared_operand: Callable[
        [tuple[jax.Array, ...], tuple[int, ...], tuple[int, ...], ia.ContractionSpec, int], Any
    ]
    packed_components: int = 3

    @property
    def packed(self) -> bool:
        return self.prepared_buffers == 1


_boundaries: dict[type, DotBoundarySpec] = {}


def register_dot_boundary(spec: DotBoundarySpec) -> None:
    if spec.representation in _boundaries:
        raise ValueError(f"A dot boundary is already registered for {spec.representation}")
    if spec.prepared_buffers not in (1, 2):
        raise ValueError("A dot boundary requires one packed or two separate prepared buffers")
    if spec.packed and spec.packed_components < 1:
        raise ValueError("A packed dot boundary requires at least one component")
    _boundaries[spec.representation] = spec


def get_dot_boundary(representation: type) -> DotBoundarySpec:
    return _boundaries[representation]


def registered_dot_boundaries() -> tuple[DotBoundarySpec, ...]:
    return tuple(_boundaries.values())


def _endpoint_operand(
    buffers: tuple[jax.Array, ...],
    shape: tuple[int, ...],
    queries: tuple[int, ...],
    contraction: ia.ContractionSpec,
    top: int,
) -> ia.EndpointMatmulOperand:
    del shape
    (components,) = buffers
    coefficient_contraction = ia.ContractionSpec(
        (top, *contraction.data_shape), tuple(axis + 1 for axis in contraction.axes)
    )
    return ia.EndpointMatmulOperand(
        components.reshape(top, *queries, *contraction.outer_shape, 3 * contraction.size),
        coefficient_contraction,
    )


def _midrad_operand(
    buffers: tuple[jax.Array, ...],
    shape: tuple[int, ...],
    queries: tuple[int, ...],
    contraction: ia.ContractionSpec,
    top: int,
) -> ia.MidpointRadiusMatmulOperand:
    del queries
    mid, rad = buffers
    return ia.MidpointRadiusMatmulOperand(
        mid.reshape(top, *shape), rad.reshape(top, *shape), contraction.size
    )


def _midrad_constants(size: int, dtype: np.dtype) -> str:
    return ", ".join(hexfloat(value, dtype) for value in ia.midpoint_radius_matmul_factors(size, dtype))


register_dot_boundary(DotBoundarySpec(
    "endpoint", Interval, "jnp/codecs/endpoint.hpp", "jnp::codecs::Endpoint", 1,
    lambda size, dtype: hexfloat(ia.endpoint_matmul_padding(size, dtype), dtype),
    _endpoint_operand,
))
register_dot_boundary(DotBoundarySpec(
    "midpoint_radius", MidpointRadius, "jnp/codecs/midpoint_radius.hpp",
    "jnp::codecs::MidpointRadius", 2, _midrad_constants, _midrad_operand,
))


@dataclass(frozen=True)
class AdjacentAffinePlan:
    first_dot: Operation
    second_dot: Operation
    first_weight: jex.core.Var | jex.core.Literal
    second_weight: jex.core.Var | jex.core.Literal
    activation: Operation | None = None


def inspect_adjacent_affine(graph: Graph) -> tuple[AdjacentAffinePlan, ...]:
    """Find dependent dot pairs through optional static biases and one resolved activation."""
    static = set(graph.closed.jaxpr.constvars)
    chains: list[AdjacentAffinePlan] = []
    first_dots: dict[
        jex.core.Var, tuple[Operation, jex.core.Var | jex.core.Literal, Operation | None]
    ] = {}

    def is_static(var: jex.core.Var | jex.core.Literal) -> bool:
        return isinstance(var, jex.core.Literal) or var in static

    for operation in graph.operations:
        if len(operation.outvars) != 1 or operation.body is not None:
            continue
        out = operation.outvars[0]
        if isinstance(out, jex.core.DropVar):
            continue
        dynamic = tuple(var for var in operation.invars if not is_static(var))
        if not dynamic:
            static.add(out)
            continue
        if len(dynamic) != 1:
            continue
        (source,) = dynamic
        assert isinstance(source, jex.core.Var)
        previous = first_dots.get(source)
        primitive = operation.eqns[0].primitive if len(operation.eqns) == 1 else None
        if operation.binding is None and primitive is jax.lax.dot_general_p:
            lhs, rhs = operation.invars
            weight = rhs if source == lhs else lhs
            if previous is not None:
                dot, first_weight, activation = previous
                chains.append(AdjacentAffinePlan(dot, operation, first_weight, weight, activation))
            first_dots[out] = operation, weight, None
        elif previous is not None:
            dot, weight, activation = previous
            if operation.binding is None and primitive is jax.lax.add_p:
                first_dots[out] = previous
            elif operation.binding is not None and activation is None and source == operation.invars[0]:
                first_dots[out] = dot, weight, operation
    return tuple(chains)
