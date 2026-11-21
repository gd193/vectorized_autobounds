"""Python construction contracts; instances never enter GPU execution."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import warp as wp

NATIVE_DTYPES = (wp.float32, wp.float64)


class EnclosureFactory(Protocol):
    """Build enclose(center, absolute_lower, absolute_upper) -> Taylor struct.

    Declared static parameters arrive as keyword arguments (compile-time constants).
    """

    def __call__(self, dtype: type, /, **params) -> wp.Function: ...


@dataclass(frozen=True)
class TransferStages:
    """Register-local prepare/compose pair, with no launch or storage code.

    prepare(real, top, offset_lower, offset_upper) returns domain/probe context.
    A declared context return type may expose full, the polynomial range before
    restriction, for reuse by the interval-image rule.
    Optional restrict(context, center, actual_value_range) updates that context
    before enclose; each checked/unchecked path uses its own hook.
    compose(real, top, lower, upper, outer, context) returns real/top/probe.
    """

    prepare: wp.Function
    compose: wp.Function
    # restrict(context, center, actual_value_range) tightens the transfer domain.
    restrict: wp.Function | None = None


@dataclass(frozen=True)
class CompositionFunctions:
    enclose: wp.Function
    checked: TransferStages
    # Presence explicitly enables recovery, even when prepare is shared.
    unchecked: TransferStages | None = None
    # image(input endpoints) -> output endpoints, independent of polynomial degree.
    value_range: wp.Function | None = None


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
    """enclose is already bound to every static parameter; declared ones also
    arrive as keyword arguments."""

    def __call__(
        self, dtype: type, dim: int, degree: int, enclose: wp.Function, **params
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
    # Static parameter names the factory needs; it must not need others.
    params: tuple[str, ...] = ()

    def supports(
        self, dtype: type | None, dim: int, degree: int, params: frozenset[str] = frozenset()
    ) -> bool:
        return set(self.params) <= params and any(
            row.supports(dtype, dim, degree) for row in self.capabilities
        )


@dataclass(frozen=True)
class WarpEnclosureSpec:
    degree: int
    factory: EnclosureFactory
    dtypes: tuple[type, ...] = NATIVE_DTYPES
    # Static parameter names the factory requires, exactly.
    params: tuple[str, ...] = ()
    # For audits: ratio(dtype, **params) -> wp.Function (x0, x) -> vec2, a direct
    # outward bound on the degree's remainder ratio.
    ratio: Callable[..., wp.Function] | None = None


@dataclass(frozen=True)
class WarpImplementation:
    """Scalar factories by degree and independent composition algorithms."""

    enclosures: tuple[WarpEnclosureSpec, ...]
    compositions: tuple[CompositionAlgorithm, ...] = ()
    # Factory(dtype, **static_params) -> register-local interval image or None
    # when the selected parameters have no image rule.
    value_range: Callable[..., wp.Function | None] | None = None

    def __post_init__(self) -> None:
        degrees = [spec.degree for spec in self.enclosures]
        if not degrees or len(degrees) != len(set(degrees)) or any(d < 1 for d in degrees):
            raise ValueError("Enclosure factories require distinct positive degrees")
        if any(not spec.dtypes for spec in self.enclosures):
            raise ValueError("Enclosure specifications require supported dtypes")
        algorithms = [algorithm.id for algorithm in self.compositions]
        if len(algorithms) != len(set(algorithms)):
            raise ValueError("Composition algorithms must be distinct")
        scalar_types = {spec.degree: spec.dtypes for spec in self.enclosures}
        scalar_params = {spec.degree: set(spec.params) for spec in self.enclosures}
        for algorithm in self.compositions:
            if not algorithm.capabilities:
                raise ValueError("Composition algorithms require explicit capabilities")
            if any(
                row.degree in scalar_params
                and not set(algorithm.params) <= scalar_params[row.degree]
                for row in algorithm.capabilities
            ):
                raise ValueError("Composition parameters must be scalar enclosure parameters")
            coordinates = set()
            for row in algorithm.capabilities:
                if row.degree not in scalar_types or not row.dimensions or not row.dtypes:
                    raise ValueError(
                        "Composition capability requires an available degree/dimensions/dtypes"
                    )
                for dim in row.dimensions:
                    for dtype in row.dtypes:
                        key = (row.degree, dim, dtype)
                        if dim < 1 or dtype not in scalar_types[row.degree] or key in coordinates:
                            raise ValueError("Invalid or overlapping composition capability")
                        coordinates.add(key)

    def algorithm(self, algorithm: str) -> CompositionAlgorithm | None:
        return next((spec for spec in self.compositions if spec.id == algorithm), None)

    def spec(self, degree: int) -> WarpEnclosureSpec | None:
        return next((spec for spec in self.enclosures if spec.degree == degree), None)


def as_warp_dtype(dtype) -> type:
    """Warp scalar type for a Warp or JAX/numpy dtype."""
    return dtype if dtype in NATIVE_DTYPES else wp.dtype_from_jax(dtype)
