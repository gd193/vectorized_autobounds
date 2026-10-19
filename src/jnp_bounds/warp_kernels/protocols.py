"""Python construction contracts; instances never enter GPU execution."""

from dataclasses import dataclass
from typing import Protocol

import warp as wp

NATIVE_DTYPES = (wp.float32, wp.float64)


class EnclosureFactory(Protocol):
    """Build enclose(center, absolute_lower, absolute_upper) -> Taylor struct."""

    def __call__(self, dtype: type, /) -> wp.Function: ...


@dataclass(frozen=True)
class TransferStages:
    """Register-local prepare/compose pair, with no launch or storage code.

    prepare(real, top, offset_lower, offset_upper) returns domain/probe context.
    compose(real, top, lower, upper, outer, context) returns real/top/probe.
    """

    prepare: wp.Function
    compose: wp.Function


@dataclass(frozen=True)
class CompositionFunctions:
    enclose: wp.Function
    checked: TransferStages
    # Presence explicitly enables recovery, even when prepare is shared.
    unchecked: TransferStages | None = None


@dataclass(frozen=True)
class RegisterStage:
    """Register-local array operation for build_stage_kernel; no launch or storage code.

    function(real_1, top_1[, real_2, top_2], offset_lower, offset_upper) receives
    each operand in its `operands` (fixed, interval) layout and returns
    (real, top) in the `output` layout, or one interval when output is None.
    """

    function: wp.Function
    operands: tuple[tuple[int, int], ...]
    output: tuple[int, int] | None


class CompositionFactory(Protocol):
    def __call__(
        self, dtype: type, dim: int, degree: int, enclose: wp.Function
    ) -> CompositionFunctions: ...


@dataclass(frozen=True)
class CompositionCapability:
    degree: int
    dimensions: tuple[int, ...]
    dtypes: tuple[type, ...] = NATIVE_DTYPES

    def supports(self, dtype: type | None, dim: int, degree: int) -> bool:
        return (
            self.degree == degree
            and dim in self.dimensions
            and (dtype is None or dtype in self.dtypes)
        )


@dataclass(frozen=True)
class CompositionAlgorithm:
    id: str
    factory: CompositionFactory
    capabilities: tuple[CompositionCapability, ...]

    def supports(self, dtype: type | None, dim: int, degree: int) -> bool:
        return any(row.supports(dtype, dim, degree) for row in self.capabilities)


@dataclass(frozen=True)
class EnclosureSpec:
    degree: int
    factory: EnclosureFactory
    dtypes: tuple[type, ...] = NATIVE_DTYPES


@dataclass(frozen=True)
class EnclosureProvider:
    """Immutable scalar specifications and independent composition algorithms."""

    id: str
    primitive: str
    enclosures: tuple[EnclosureSpec, ...]
    compositions: tuple[CompositionAlgorithm, ...] = ()
