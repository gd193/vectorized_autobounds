"""Static composition graph descriptions shared by backends."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Literal

import numpy as np

Transfer = Literal["generic", "path", "centered", "reciprocal", "cubic"]
StoredLayout = Literal["mixed", "padded", "interval_top"]
Params = tuple[tuple[str, Hashable], ...]


@dataclass(frozen=True)
class Rule:
    """One specialized plan row. An empty dimension tuple supports every dimension."""

    degree: int
    base: Transfer
    candidates: tuple[str, ...] = ()
    dimensions: tuple[int, ...] = ()
    layout: StoredLayout = "mixed"
    # Pack comparison boxes into the input storage when the transfer demands it.
    pack_output: bool = False
    minimum_dimension: int = 1
    when: Callable[[np.dtype, Params], bool] | None = None

    def supports(
        self,
        degree: int,
        dim: int,
        stored: tuple[int, int],
        fixed: int,
        top: int,
        dtype,
        params: Params,
    ) -> bool:
        real, interval = stored
        return (
            self.degree == degree
            and dim >= self.minimum_dimension
            and (not self.dimensions or dim in self.dimensions)
            and (
                (
                    real == fixed
                    and (interval == top or (interval == 0 and self.layout != "interval_top"))
                )
                or (self.layout == "padded" and interval == 0 and 0 < real <= fixed + top)
            )
            and (self.when is None or self.when(dtype, params))
        )


@dataclass(frozen=True)
class CompositionPlan:
    """Canonical, array-free key describing one composition graph."""

    primitive: str
    provider: str
    params: tuple[tuple[str, Hashable], ...]
    degree: int
    dim: int
    dtype: np.dtype
    stored: tuple[int, int]
    base: Transfer
    candidates: tuple[str, ...]
    image: bool
    supplied_range: bool
    layout: StoredLayout = "mixed"
    pack_output: bool = False
    epilogue: Literal["affine"] | None = None
    launch: Literal["fused", "unfused"] = "unfused"
