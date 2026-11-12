"""Static backend and algorithm selection for elementwise primitives.

A plan is made from metadata before tracing: the selected provider, degree,
dimension, dtype and coefficient layout. JAX uses a provider's composer for the
requested algorithm where it is declared, and generic polynomial composition
where it is not or the composer declines. Warp uses the provider's requested
algorithm, else its generic one, and otherwise raises; it never falls back to JAX.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from jnp_bounds.primitives import catalog
from jnp_bounds.types import MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

Algorithm = Literal["standard", "softplus_cheap", "specialized"]
Backend = Literal["jax", "warp", "warp_fused"]
ALGORITHMS = ("standard", "softplus_cheap", "specialized")
BACKENDS = ("jax", "warp", "warp_fused")


@dataclass(frozen=True)
class Selection:
    """Composition configuration shared by every primitive of one bound walk."""

    degree: int
    dim: int
    algorithm: Algorithm = "standard"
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


@dataclass(frozen=True)
class JaxPlan:
    # (center, region, degree) -> scalar enclosure, bound to the static parameters.
    elemental: Callable
    # compose(inner, region, *, supplied_range, elemental_provider), or None.
    # A composer may still return None, selecting generic composition.
    compose: Callable | None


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


def _warp_layouts(dim: int, degree: int) -> frozenset[tuple[int, int]]:
    """(fixed, interval) coefficient counts the Warp composition loaders accept."""
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    top = dim_degree_to_coeff_len_cache[(dim, degree)] - fixed
    # compose_enclosure moves fixed top-degree terms into point intervals
    # before launch, just as it pads lower-degree fixed polynomials.
    return frozenset(((fixed, top), (fixed, 0), (fixed + top, 0), (dim + 1, 0)))


def plan(
    primitive: str,
    inner: MixedIntervalPolynomial,
    selection: Selection,
    params: catalog.Params = (),
) -> WarpPlan | JaxPlan:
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
        layout = (inner.num_real_coeffs, inner.num_interval_coeffs)
        algorithm = (
            warp_algorithm(primitive, selection, inner.dtype, params)
            if inner.basis == "monomial"
            else None
        )
        if algorithm is None or layout not in _warp_layouts(selection.dim, selection.degree):
            raise NotImplementedError(
                f"No {selection.backend} composition for {primitive} at degree "
                f"{selection.degree}, dimension {selection.dim}, coefficient layout {layout} "
                f"and parameters {sorted(names)}"
            )
        return WarpPlan(provider.id, algorithm, selection.backend == "warp_fused", params)
    catalog.jax_enclosure(provider, selection.degree, inner.dtype, params)  # Fail before tracing.
    composition = provider.jax.composition(
        selection.algorithm, selection.degree, selection.dim, inner.dtype, names
    )
    compose = (
        None
        if composition is None
        else functools.partial(
            composition.compose,
            degree=selection.degree,
            dim=selection.dim,
            **{name: value for name, value in params if name in composition.params},
        )
    )
    return JaxPlan(catalog.jax_elemental(provider, params), compose)
