"""Static backend and algorithm selection for elementwise primitives.

A plan is made from metadata before tracing: the selected provider, degree,
dimension, dtype and coefficient layout. JAX uses the provider's static graph
rows. Warp resolves the requested algorithm through its stage registry.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from jnp_bounds.primitives import catalog
from jnp_bounds.primitives.composition import CompositionPlan, Rule
from jnp_bounds.types import MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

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


@dataclass(frozen=True)
class WarpPlan:
    provider: str
    algorithm: str
    fused: bool
    params: catalog.Params = ()


def warp_algorithm(
    primitive: str, selection: Selection, dtype=None, params: catalog.Params = ()
) -> str | None:
    """Requested algorithm where Warp supports it, else generic, else None.

    dtype None accepts any supported dtype. The scalar enclosure must take
    exactly the given static parameter names.
    """
    provider = catalog.select(primitive, selection.providers)
    if provider.warp is None:
        return None
    from jnp_bounds.warp_kernels.protocols import as_warp_dtype

    implementation = catalog.warp_implementation(provider)
    names = catalog.param_names(params)
    scalar = implementation.spec(selection.degree)
    if scalar is None or set(scalar.params) != names:
        return None
    dtype = None if dtype is None else as_warp_dtype(dtype)
    for name in (selection.algorithm, "generic"):
        algorithm = implementation.algorithm(name)
        if algorithm is not None and algorithm.supports(
            dtype, selection.dim, selection.degree, names
        ):
            return name
    return None


def plan(
    primitive: str,
    inner: MixedIntervalPolynomial,
    selection: Selection,
    params: catalog.Params = (),
    *,
    image: bool = False,
    supplied_range: bool = False,
    batched: bool = False,
) -> WarpPlan | CompositionPlan:
    """Select how to enclose primitive(inner); unsupported requests raise.

    params are the primitive's static parameters, e.g. (("exponent", 0.5),).
    """
    if inner.dim != selection.dim:
        raise ValueError(
            f"Polynomial dimension {inner.dim} does not match composition dimension {selection.dim}"
        )
    provider = catalog.select(primitive, selection.providers)
    names = catalog.param_names(params)
    if selection.backend != "jax":
        from jnp_bounds.warp_kernels.common.io.enclosures import supports_coefficient_layout

        layout = (inner.num_real_coeffs, inner.num_interval_coeffs)
        algorithm = (
            warp_algorithm(primitive, selection, inner.dtype, params)
            if inner.basis == "monomial"
            else None
        )
        if algorithm is not None and inner.degree <= selection.degree:
            fixed = dim_degree_to_coeff_len_cache[(selection.dim, selection.degree - 1)]
            top = dim_degree_to_coeff_len_cache[(selection.dim, selection.degree)] - fixed
            if supports_coefficient_layout(layout, (fixed, top)):
                return WarpPlan(provider.id, algorithm, selection.backend == "warp_fused", params)
        raise NotImplementedError(
            f"No {selection.backend} composition for {primitive} at degree "
            f"{selection.degree}, dimension {selection.dim}, coefficient layout {layout} "
            f"and parameters {sorted(names)}"
        )
    params = tuple(sorted(params))
    dtype = np.dtype(inner.dtype)
    degree, dim = int(selection.degree), int(selection.dim)
    catalog.jax_enclosure(provider, degree, dtype, params)
    stored = (int(inner.num_real_coeffs), int(inner.num_interval_coeffs))
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    top = dim_degree_to_coeff_len_cache[dim, degree] - fixed
    row = Rule(degree, "generic")
    if selection.algorithm == "specialized" and inner.basis == "monomial":
        rows = provider.plan_rules
        row = next(
            (
                rule
                for rule in rows
                if rule.supports(degree, dim, stored, fixed, top, dtype, params)
            ),
            row,
        )
    if batched and row.base == "generic":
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
        image and provider.jax.value_range is not None,
        supplied_range,
        layout=row.layout,
        pack_output=row.pack_output,
    )
