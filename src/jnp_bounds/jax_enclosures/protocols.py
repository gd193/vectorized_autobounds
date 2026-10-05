"""Static contracts for JAX scalar enclosure providers."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np

from jnp_bounds.types import ElementwiseTaylorEnclosure, IntervalRep, jax_NDArray

ScalarEnclosure = Callable[[jax_NDArray, IntervalRep], ElementwiseTaylorEnclosure]


class DimensionWildcard(Enum):
    """Explicit capability marker; actual composition dimensions remain integers."""

    ANY_DIMENSION = "any_positive_dimension"


ANY_DIMENSION = DimensionWildcard.ANY_DIMENSION


@dataclass(frozen=True)
class EnclosureSpec:
    """One primitive and degree, selected before tracing array operations."""

    primitive: str
    degree: int
    dtypes: tuple[np.dtype, ...]
    enclosure: ScalarEnclosure
    provider: str = "default"

    def __post_init__(self) -> None:
        if isinstance(self.degree, bool) or not isinstance(self.degree, (int, np.integer)):
            raise TypeError("Scalar enclosure degree must be an integer")
        if not self.primitive or not self.provider or self.degree < 0 or not self.dtypes:
            raise ValueError("Enclosure specifications need identity, provider, degree, and dtypes")
        if not callable(self.enclosure):
            raise TypeError("Scalar enclosure implementation must be callable")
        object.__setattr__(self, "dtypes", tuple(np.dtype(dtype) for dtype in self.dtypes))


@dataclass(frozen=True)
class CompositionSpec:
    """Static identity, algorithm and layout capabilities of one JAX composer."""

    primitive: str
    algorithm: str
    degrees_and_dimensions: tuple[tuple[int, int | DimensionWildcard], ...]
    compose: Callable
    dtypes: tuple[np.dtype, ...]

    def __post_init__(self) -> None:
        if (
            not self.primitive
            or not self.algorithm
            or not self.dtypes
            or not self.degrees_and_dimensions
        ):
            raise ValueError(
                "Composition specifications need identity, algorithm, dtypes and capabilities"
            )
        if not callable(self.compose):
            raise TypeError("Composition implementation must be callable")
        capabilities = tuple(tuple(pair) for pair in self.degrees_and_dimensions)
        for degree, dim in capabilities:
            if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
                raise TypeError("Composition degree must be an integer")
            if degree < 1:
                raise ValueError("Composition capabilities require positive degrees and dimensions")
            match dim:
                case DimensionWildcard.ANY_DIMENSION:
                    pass
                case bool():
                    raise TypeError("Composition dimension must be an integer or ANY_DIMENSION")
                case int() | np.integer() if dim > 0:
                    pass
                case int() | np.integer():
                    raise ValueError(
                        "Composition capabilities require positive degrees and dimensions"
                    )
                case _:
                    raise TypeError("Composition dimension must be an integer or ANY_DIMENSION")
        object.__setattr__(self, "degrees_and_dimensions", capabilities)
        object.__setattr__(self, "dtypes", tuple(np.dtype(dtype) for dtype in self.dtypes))
