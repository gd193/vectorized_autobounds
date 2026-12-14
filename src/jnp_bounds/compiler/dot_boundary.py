"""Storage and contraction metadata for register-cluster epilogues."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.runtime.constants import hexfloat
from jnp_bounds.types import Interval, MidpointRadius

ENDPOINT_COMPONENTS = 3


@dataclass(frozen=True)
class DotBoundarySpec:
    representation: type
    header: str
    cpp_codec: str
    prepared_buffers: int
    emit_constants: Callable[[int, np.dtype], str]
    build_prepared_operand: Callable[
        [tuple[jax.Array, ...], tuple[int, ...], tuple[int, ...], ia.ContractionSpec, int], Any
    ]

    @property
    def packed(self) -> bool:
        return self.prepared_buffers == 1


_boundaries: dict[type, DotBoundarySpec] = {}


def register_dot_boundary(spec: DotBoundarySpec) -> None:
    if spec.representation in _boundaries:
        raise ValueError(f"A dot boundary is already registered for {spec.representation}")
    if spec.prepared_buffers not in (1, 2):
        raise ValueError("A dot boundary requires one packed or two separate prepared buffers")
    _boundaries[spec.representation] = spec


def get_dot_boundary(representation: type) -> DotBoundarySpec:
    return _boundaries[representation]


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
        components.reshape(top, *queries, *contraction.outer_shape, ENDPOINT_COMPONENTS * contraction.size),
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
    Interval, "jnp/codecs/endpoint.hpp", "jnp::codecs::Endpoint", 1,
    lambda size, dtype: hexfloat(ia.endpoint_matmul_padding(size, dtype), dtype),
    _endpoint_operand,
))
register_dot_boundary(DotBoundarySpec(
    MidpointRadius, "jnp/codecs/midpoint_radius.hpp",
    "jnp::codecs::MidpointRadius", 2, _midrad_constants, _midrad_operand,
))
