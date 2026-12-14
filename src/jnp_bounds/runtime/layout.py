"""Native storage codecs, broadcast addressing and prepared dot layouts."""

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.runtime.constants import hexfloat
from jnp_bounds.types import Interval, IntervalRep, MidpointRadius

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
        components.reshape(
            top, *queries, *contraction.outer_shape, ENDPOINT_COMPONENTS * contraction.size
        ),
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
    return ", ".join(
        hexfloat(value, dtype) for value in ia.reduction_factors(size, dtype, operand_roundings=2)
    )


register_dot_boundary(
    DotBoundarySpec(
        Interval,
        "jnp/codecs/endpoint.hpp",
        "jnp::codecs::Endpoint",
        1,
        lambda size, dtype: hexfloat(ia.endpoint_matmul_padding(size, dtype), dtype),
        _endpoint_operand,
    )
)
register_dot_boundary(
    DotBoundarySpec(
        MidpointRadius,
        "jnp/codecs/midpoint_radius.hpp",
        "jnp::codecs::MidpointRadius",
        2,
        _midrad_constants,
        _midrad_operand,
    )
)


Representation = type[Interval] | type[MidpointRadius]
Addressing = tuple[tuple[int, int], ...]


def cpp_type(dtype: np.dtype) -> str:
    if dtype == np.dtype(np.float32):
        return "float"
    if dtype == np.dtype(np.float64):
        return "double"
    raise TypeError("Native composition requires float32 or float64 coefficients")


def interval_components(
    value: IntervalRep, representation: Representation
) -> tuple[jax.Array, jax.Array]:
    ia.validate(value)
    if type(value) is not representation:
        raise TypeError(
            "Region and supplied range must use the coefficient interval representation"
        )
    if isinstance(value, Interval):
        return value.lower, value.upper
    if isinstance(value, MidpointRadius):
        return value.midpoint, value.radius
    raise TypeError("Native composition supports endpoint and midpoint-radius storage")


def storage_representation(value: IntervalRep) -> Representation:
    if type(value) is Interval:
        return Interval
    if type(value) is MidpointRadius:
        return MidpointRadius
    raise TypeError("Native composition supports endpoint and midpoint-radius storage")


def region_storage(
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


def range_addressing(
    shape: tuple[int, ...], target: tuple[int, ...], *, mapped: bool = False
) -> Addressing:
    if jnp.broadcast_shapes(shape, target) != target:
        raise ValueError("Supplied range must broadcast to the polynomial data shape")
    padded = (1,) * (len(target) - len(shape)) + shape
    axes: list[tuple[int, int]] = []
    stride = 1
    for i in reversed(range(len(target))):
        size, extent = padded[i], target[i]
        # An explicit mapped dimension remains part of the layout for batch one.
        if size > 1 or (mapped and i == 0 and len(shape) == len(target) and size == extent):
            if axes and prod(axes[-1]) == stride:
                step, previous = axes.pop()
                axes.append((step, previous * size))
            else:
                axes.append((stride, size))
        stride *= extent
    return tuple(reversed(axes))


def permutation(contraction: ia.ContractionSpec, queries: tuple[int, ...]) -> Addressing:
    shape = contraction.data_shape
    order = contraction.remaining_axes + contraction.axes
    if order == tuple(range(len(shape))):
        return ()
    # Retain the query axis even for one query so changing batch size reuses the kernel.
    leading = ((prod(shape), prod(queries)),) if queries else ()
    return leading + tuple((prod(shape[axis + 1 :]), shape[axis]) for axis in order)
