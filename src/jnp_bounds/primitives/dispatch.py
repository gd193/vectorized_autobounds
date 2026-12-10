"""Bind a native composition from static enclosure and provider metadata."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from jnp_bounds.interval_arithmetic import ContractionSpec
from jnp_bounds.primitives import registry
from jnp_bounds.primitives.composition import (
    CompositionPlan,
    supports_coefficient_layout,
    supports_register_degree,
    working_coefficient_layout,
)
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial

Algorithm = Literal["generic", "specialized"]
ALGORITHMS = ("generic", "specialized")


@dataclass(frozen=True)
class Selection:
    """Composition configuration shared by every primitive of one bound walk."""

    degree: int
    dim: int
    algorithm: Algorithm
    providers: registry.Providers = ()

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown composition algorithm {self.algorithm!r}")


def plan(
    primitive: str,
    inner: MixedIntervalPolynomial,
    selection: Selection,
    params: registry.Params = (),
    *,
    has_bias: bool = False,
    compute_dtype=None,
    contraction: ContractionSpec | None = None,
) -> CompositionPlan:
    """Select a native target for primitive(inner); unsupported requests raise."""
    if inner.dim != selection.dim:
        raise ValueError(
            f"Polynomial dimension {inner.dim} does not match composition dimension {selection.dim}"
        )
    degree, dim = int(selection.degree), int(selection.dim)
    if degree < 1:
        raise ValueError("Composition requires a positive degree")
    if not supports_register_degree(degree):
        raise NotImplementedError("Degrees above 3 are not supported")
    if not 1 <= dim <= 3:
        raise NotImplementedError("Native composition requires dimensions one through three")
    if inner.basis != "monomial":
        raise NotImplementedError("Native composition requires monomial coefficients")
    stored = int(inner.num_real_coeffs), int(inner.num_interval_coeffs)
    layout = working_coefficient_layout(dim, degree)
    if stored[1] and stored[0] < layout[0]:
        raise NotImplementedError(
            f"Unsupported coefficient layout {stored}: interval coefficients below "
            f"composition degree {degree}"
        )
    if not supports_coefficient_layout(stored, layout):
        raise NotImplementedError(f"Unsupported coefficient layout {stored} for degree {degree}")
    dtype = np.dtype(inner.dtype)
    if compute_dtype is not None and np.dtype(compute_dtype) != dtype:
        raise ValueError("Native composition requires compute_dtype to match storage dtype")
    representation = type(inner.interval_coeffs)
    if representation not in (Interval, MidpointRadius):
        raise NotImplementedError("Native composition supports endpoint and midpoint-radius storage")
    if contraction is not None and contraction.size <= 0:
        raise ValueError("Native affine epilogues require a nonempty contraction")

    provider = registry.select(primitive, selection.providers)
    target = registry.select_target(
        primitive,
        selection.algorithm,
        tuple(sorted(params)),
        dim=dim,
        degree=degree,
        dtype=dtype,
        provider=provider.id,
    )
    return CompositionPlan(target, dim, degree, dtype, stored, representation, has_bias, contraction)
