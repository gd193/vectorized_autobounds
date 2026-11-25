"""Python construction contracts; instances never enter GPU execution."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import warp as wp

NATIVE_DTYPES = (wp.float32, wp.float64)


class EnclosureFactory(Protocol):
    """Build enclose(center, absolute_lower, absolute_upper) -> Taylor struct.

    Declared static parameters arrive as keyword arguments (compile-time constants).
    """

    def __call__(self, dtype: type, /, **params) -> wp.Function: ...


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
class Candidate:
    """Register-local candidate factory and its required auxiliary interval."""

    name: str
    factory: Callable[..., wp.Function]
    input: Literal["base", "centered", "inverse_center_square"] = "base"
    coefficientwise: bool = False
    unchecked_safe: bool = False
    ranges: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompositionHooks:
    """Primitive-level register math. No storage or launch metadata."""

    fixed: Callable[..., wp.Function]
    path: Callable | None = None
    centered: Callable | None = None
    reciprocal_valid: Callable[..., wp.Function] | None = None
    candidates: tuple[Candidate, ...] = ()


@dataclass(frozen=True)
class WarpImplementation:
    """Scalar enclosures and register hooks by provider."""

    enclosures: tuple[WarpEnclosureSpec, ...]
    # Factory(dtype, **static_params) -> register-local interval image or None
    # when the selected parameters have no image rule.
    value_range: Callable[..., wp.Function | None] | None = None
    hooks: CompositionHooks | None = None

    def __post_init__(self) -> None:
        degrees = [spec.degree for spec in self.enclosures]
        if not degrees or len(degrees) != len(set(degrees)) or any(d < 1 for d in degrees):
            raise ValueError("Enclosure factories require distinct positive degrees")
        if any(not spec.dtypes for spec in self.enclosures):
            raise ValueError("Enclosure specifications require supported dtypes")

    def spec(self, degree: int) -> WarpEnclosureSpec | None:
        return next((spec for spec in self.enclosures if spec.degree == degree), None)


def as_warp_dtype(dtype) -> type:
    """Warp scalar type for a Warp or JAX/numpy dtype."""
    return dtype if dtype in NATIVE_DTYPES else wp.dtype_from_jax(dtype)
