"""Static contracts for the JAX implementation of a primitive provider."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from jnp_bounds.types import ElementwiseTaylorEnclosure, IntervalRep, jax_NDArray

if TYPE_CHECKING:
    from jnp_bounds.jax_enclosures.composition.nodes import PathHooks
    from jnp_bounds.jax_enclosures.composition.sharp_scalar import StationaryHooks

ScalarEnclosure = Callable[[jax_NDArray, IntervalRep], ElementwiseTaylorEnclosure]

NATIVE_DTYPES = (np.dtype("float32"), np.dtype("float64"))


def _check_degree(degree, minimum: int) -> None:
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise TypeError("Degree must be an integer")
    if degree < minimum:
        raise ValueError(f"Degree must be at least {minimum}")


@dataclass(frozen=True)
class JaxEnclosureSpec:
    """Scalar enclosure(center, region, **params) of one degree.

    params names the static parameters the enclosure requires, passed by name.
    ratio, for audits, bounds the degree's remainder ratio directly:
    ratio(x0, x, **params) -> Interval.
    """

    degree: int
    enclosure: ScalarEnclosure
    dtypes: tuple[np.dtype, ...] = NATIVE_DTYPES
    params: tuple[str, ...] = ()
    ratio: Callable | None = None

    def __post_init__(self) -> None:
        _check_degree(self.degree, 0)
        if not self.dtypes:
            raise ValueError("Enclosure specifications need dtypes")
        if not callable(self.enclosure):
            raise TypeError("Scalar enclosure implementation must be callable")
        object.__setattr__(self, "dtypes", tuple(np.dtype(dtype) for dtype in self.dtypes))


@dataclass(frozen=True)
class CompositionHooks:
    """JAX math bindings. Specialized candidate bodies return one packed box."""

    # fixed(center, degree, **params) returns native Taylor terms below degree.
    fixed: Callable
    path: PathHooks | None = None
    centered: Callable | None = None
    reciprocal_valid: Callable | None = None
    candidates: tuple[tuple[str, Callable], ...] = ()
    stationary: Callable[..., StationaryHooks] | None = None


@dataclass(frozen=True)
class JaxImplementation:
    """Scalar enclosures by degree and composition math hooks."""

    enclosures: tuple[JaxEnclosureSpec, ...]
    hooks: CompositionHooks
    # Independent actual-value image; static primitive params are passed by name.
    # A callback may return None for unsupported parameter values.
    value_range: Callable[..., IntervalRep | None] | None = None

    def __post_init__(self) -> None:
        if not callable(self.hooks.fixed):
            raise TypeError("JAX implementations require a native fixed-coefficient hook")
        degrees = [spec.degree for spec in self.enclosures]
        if not degrees or len(degrees) != len(set(degrees)):
            raise ValueError("JAX implementations need distinct scalar enclosure degrees")

    def spec(self, degree: int) -> JaxEnclosureSpec | None:
        return next((spec for spec in self.enclosures if spec.degree == degree), None)

    def enclosure(
        self, degree: int, dtype, params: frozenset[str] = frozenset()
    ) -> ScalarEnclosure | None:
        """The degree's enclosure if it supports dtype and takes exactly these parameter names."""
        spec = self.spec(degree)
        if spec is None or np.dtype(dtype) not in spec.dtypes or set(spec.params) != params:
            return None
        return spec.enclosure
