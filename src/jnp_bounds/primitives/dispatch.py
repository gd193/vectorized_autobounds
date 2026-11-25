"""Static backend and algorithm selection for elementwise primitives.

A plan is made from metadata before tracing: the selected provider, degree,
dimension, dtype and stored coefficient layout. Both backends select from the
provider's same static graph rows.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from jnp_bounds.primitives import catalog
from jnp_bounds.primitives.composition import (
    CompositionPlan,
    Rule,
    supports_coefficient_layout,
    working_coefficient_layout,
)
from jnp_bounds.types import MixedIntervalPolynomial

Algorithm = Literal["generic", "specialized"]
Backend = Literal["jax", "warp", "warp_fused"]
ALGORITHMS = ("generic", "specialized")
BACKENDS = ("jax", "warp", "warp_fused")


@dataclass(frozen=True)
class Selection:
    """Composition configuration shared by every primitive of one bound walk."""

    degree: int
    dim: int
    algorithm: Algorithm
    backend: Backend = "jax"
    providers: catalog.Providers = ()

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown composition algorithm {self.algorithm!r}")
        if self.backend not in BACKENDS:
            raise ValueError(
                f"unknown composition_implementation {self.backend!r}; expected one of {BACKENDS}"
            )


def supports_warp_launch(dim: int) -> bool:
    """Warp composition kernels support dimensions one through three."""
    return 1 <= dim <= 3


def supports_warp_enclosure(primitive: str, selection: Selection, params: catalog.Params) -> bool:
    """Check scalar provider support when only a graph binding is available."""
    provider = catalog.select(primitive, selection.providers)
    if not supports_warp_launch(selection.dim) or provider.warp is None:
        return False
    spec = catalog.warp_implementation(provider).spec(selection.degree)
    return spec is not None and set(spec.params) == catalog.param_names(params)


def plan(
    primitive: str,
    inner: MixedIntervalPolynomial,
    selection: Selection,
    params: catalog.Params = (),
    *,
    image: bool = False,
    supplied_range: bool = False,
    batched: bool = False,
    epilogue: Literal["affine"] | None = None,
    compute_dtype=None,
    prepare_matmul: int = 0,
) -> CompositionPlan:
    """Select how to enclose primitive(inner); unsupported requests raise.

    params are the primitive's static parameters, e.g. (("exponent", 0.5),).
    """
    if inner.dim != selection.dim:
        raise ValueError(
            f"Polynomial dimension {inner.dim} does not match composition dimension {selection.dim}"
        )
    provider = catalog.select(primitive, selection.providers)
    names = catalog.param_names(params)
    params = tuple(sorted(params))
    dtype = np.dtype(inner.dtype)
    degree, dim = int(selection.degree), int(selection.dim)
    stored = int(inner.num_real_coeffs), int(inner.num_interval_coeffs)
    target = working_coefficient_layout(dim, degree)
    normalizes = inner.basis == "monomial" and supports_coefficient_layout(stored, target)
    if prepare_matmul and epilogue != "affine":
        raise ValueError("Preparing a dot operand requires the affine epilogue")
    if selection.backend == "jax":
        if epilogue is not None:
            raise NotImplementedError("Affine epilogues require Warp")
        catalog.jax_enclosure(provider, degree, dtype, params)
        image = image and provider.jax.value_range is not None
    else:
        from jnp_bounds.warp_kernels.protocols import as_warp_dtype

        wp_dtype = as_warp_dtype(dtype)
        implementation = (
            catalog.warp_implementation(provider) if provider.warp is not None else None
        )
        scalar = implementation.spec(degree) if implementation is not None else None
        if (
            not supports_warp_launch(dim)
            or not normalizes
            or scalar is None
            or wp_dtype not in scalar.dtypes
            or set(scalar.params) != names
        ):
            raise NotImplementedError(
                f"No {selection.backend} composition for {primitive} at degree "
                f"{degree}, dimension {dim}, coefficient layout {stored} "
                f"and parameters {sorted(names)}"
            )
        if epilogue == "affine":
            from jnp_bounds.warp_kernels.orchestration import supports_affine_epilogue

            if not supports_affine_epilogue(
                dtype,
                type(inner.interval_coeffs),
                compute_dtype=compute_dtype,
                prepare_matmul=prepare_matmul,
            ):
                raise NotImplementedError("Unsupported Warp affine epilogue")
        image = (
            image
            and implementation.value_range is not None
            and (implementation.value_range(wp_dtype, **dict(params)) is not None)
        )
    row = Rule(degree, "generic")
    if selection.algorithm == "specialized" and normalizes:
        rows = provider.plan_rules
        row = next(
            (rule for rule in rows if rule.supports(degree, dim, dtype, params)),
            row,
        )
    if selection.backend == "jax" and batched and row.base == "generic":
        raise NotImplementedError("Batched evaluation requires a supported specialized composition")
    return CompositionPlan(
        primitive,
        provider.id,
        params,
        degree,
        dim,
        dtype,
        stored,
        row.base,
        row.candidates,
        bool(image),
        supplied_range,
        arithmetic=row.arithmetic,
        epilogue=epilogue,
        launch="fused" if selection.backend == "warp_fused" else "unfused",
    )
