"""Static contracts for the JAX implementation of a primitive provider."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np

from jnp_bounds.types import ElementwiseTaylorEnclosure, IntervalRep, jax_NDArray

ScalarEnclosure = Callable[[jax_NDArray, IntervalRep], ElementwiseTaylorEnclosure]

NATIVE_DTYPES = (np.dtype("float32"), np.dtype("float64"))


class DimensionWildcard(Enum):
    """Explicit capability marker; actual composition dimensions remain integers."""

    ANY_DIMENSION = "any_positive_dimension"


ANY_DIMENSION = DimensionWildcard.ANY_DIMENSION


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
class JaxComposition:
    """One composition algorithm and the degrees/dimensions it accepts.

    compose(inner, region, *, degree, dim, supplied_range, elemental_provider,
    **params) returns an enclosure, or None to decline in favor of generic
    composition. params names the static parameters it needs; the elemental
    provider it receives is already bound to all of them.
    """

    algorithm: str
    capabilities: tuple[tuple[int, int | DimensionWildcard], ...]
    compose: Callable
    dtypes: tuple[np.dtype, ...] = NATIVE_DTYPES
    params: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.algorithm or not self.dtypes or not self.capabilities:
            raise ValueError("Compositions need an algorithm, dtypes and capabilities")
        if not callable(self.compose):
            raise TypeError("Composition implementation must be callable")
        capabilities = tuple(tuple(pair) for pair in self.capabilities)
        for degree, dim in capabilities:
            _check_degree(degree, 1)
            match dim:
                case DimensionWildcard.ANY_DIMENSION:
                    pass
                case bool():
                    raise TypeError("Composition dimension must be an integer or ANY_DIMENSION")
                case int() | np.integer() if dim > 0:
                    pass
                case int() | np.integer():
                    raise ValueError("Composition dimensions must be positive")
                case _:
                    raise TypeError("Composition dimension must be an integer or ANY_DIMENSION")
        object.__setattr__(self, "capabilities", capabilities)
        object.__setattr__(self, "dtypes", tuple(np.dtype(dtype) for dtype in self.dtypes))

    def supports(self, degree: int, dim: int, dtype, params: frozenset[str] = frozenset()) -> bool:
        return (
            np.dtype(dtype) in self.dtypes
            and set(self.params) <= params
            and any(degree == d and (n is ANY_DIMENSION or dim == n) for d, n in self.capabilities)
        )


@dataclass(frozen=True)
class JaxImplementation:
    """Scalar enclosures by degree and optional specialized compositions."""

    enclosures: tuple[JaxEnclosureSpec, ...]
    compositions: tuple[JaxComposition, ...] = ()
    # Independent actual-value image; static primitive params are passed by name.
    # A callback may return None for unsupported parameter values.
    value_range: Callable[..., IntervalRep | None] | None = None

    def __post_init__(self) -> None:
        degrees = [spec.degree for spec in self.enclosures]
        if not degrees or len(degrees) != len(set(degrees)):
            raise ValueError("JAX implementations need distinct scalar enclosure degrees")
        algorithms = [composition.algorithm for composition in self.compositions]
        if len(algorithms) != len(set(algorithms)):
            raise ValueError("Composition algorithms must be distinct")
        params = {spec.degree: set(spec.params) for spec in self.enclosures}
        for composition in self.compositions:
            for degree, _ in composition.capabilities:
                if degree not in params:
                    raise ValueError("Composition capability requires a scalar enclosure degree")
                if not set(composition.params) <= params[degree]:
                    raise ValueError("Composition parameters must be scalar enclosure parameters")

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

    def composition(
        self, algorithm: str, degree: int, dim: int, dtype, params: frozenset[str] = frozenset()
    ) -> JaxComposition | None:
        for composition in self.compositions:
            if composition.algorithm == algorithm and composition.supports(
                degree, dim, dtype, params
            ):
                return composition
        return None
