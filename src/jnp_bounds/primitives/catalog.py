"""Primitive providers: one mathematical formulation, implemented per backend.

A provider is identified by (primitive, id) and carries a JAX implementation,
a Warp implementation, or both. Warp implementations load lazily, because
importing Warp initializes its compiler tooling. Each primitive has one default
provider, which covers every backend that any of its providers covers.
Selection is static and happens before tracing; providers are never replaced,
so caches keyed on them stay valid.
"""

import functools
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import numpy as np

from jnp_bounds.jax_enclosures.primitives import (
    cos,
    exp,
    gelu,
    log,
    sigmoid,
    sin,
    softplus,
    swish,
    tanh,
)
from jnp_bounds.jax_enclosures.primitives import pow as power
from jnp_bounds.jax_enclosures.protocols import JaxImplementation, ScalarEnclosure
from jnp_bounds.primitives import composition_rules as rules
from jnp_bounds.primitives.composition import Composition, Rule

# Hashable provider selection: sorted (primitive, provider id) pairs.
Providers = tuple[tuple[str, str], ...]
# Static parameters of one primitive application, e.g. (("exponent", 0.5),):
# sorted (name, hashable value) pairs, part of every selection and cache key.
Params = tuple[tuple[str, Hashable], ...]


@dataclass(frozen=True)
class Provider:
    primitive: str
    id: str
    jax: JaxImplementation | None = None
    # Returns a warp_kernels.protocols.WarpImplementation.
    warp: Callable[[], Any] | None = None
    compositions: tuple[Rule, ...] = ()

    def __post_init__(self) -> None:
        if not self.primitive or not self.id:
            raise ValueError("Providers need a primitive and an id")
        if self.jax is None and self.warp is None:
            raise ValueError(f"Provider {self.id!r} implements no backend")

    @property
    def backends(self) -> frozenset[str]:
        return frozenset(
            name for name, impl in (("jax", self.jax), ("warp", self.warp)) if impl is not None
        )


_providers: dict[tuple[str, str], Provider] = {}
_defaults: dict[str, str] = {}


def _validate_rules(provider, implementation, backend):
    hooks = implementation.hooks
    candidates = dict(hooks.candidates) if hooks is not None else {}
    for rule in provider.compositions:
        factory = rule.composition
        implementation_fn = getattr(factory, backend)
        if backend == "warp" and implementation_fn is None:
            continue
        if not callable(implementation_fn) or not callable(getattr(hooks, "fixed", None)):
            raise TypeError(f"{provider.id}/{backend} needs a composition and fixed coefficients")
        if factory.hook and getattr(hooks, factory.hook, None) is None:
            raise ValueError(f"{provider.id}/{backend} missing composition hook {factory.hook}")
        for name in factory.candidates:
            if not callable(candidates.get(name)):
                raise TypeError(f"{provider.id}/{backend} missing composition candidate {name}")


def register(provider: Provider, *, default: bool = False) -> None:
    """Register before construction or tracing; registrations are permanent."""
    key = (provider.primitive, provider.id)
    if key in _providers:
        raise ValueError(f"Provider already registered: {key}")
    if default:
        if provider.primitive in _defaults:
            raise ValueError(f"Default provider already registered for {provider.primitive!r}")
        others = (p for (primitive, _), p in _providers.items() if primitive == provider.primitive)
        if any(not p.backends <= provider.backends for p in others):
            raise ValueError("A default provider must cover every backend of its primitive")
    elif (
        provider.primitive in _defaults
        and not provider.backends <= get(provider.primitive).backends
    ):
        raise ValueError("A provider cannot add a backend its primitive's default lacks")
    if provider.jax is not None:
        _validate_rules(provider, provider.jax, "jax")
    _providers[key] = provider
    if default:
        _defaults[provider.primitive] = provider.id


def select_composition(
    provider, selector, params, degree, dim, dtype, stored, normalizes, *, backend
):
    """Select an applicable rule, or the generic composition using a scalar enclosure."""
    is_jax = backend == "jax"
    scalar_available = not is_jax or (
        provider.jax is not None
        and provider.jax.enclosure(degree, dtype, param_names(params)) is not None
    )
    # Warp scalar capabilities have already been checked by the launch planner.
    factory = rules.GENERIC
    if selector == "specialized" or not scalar_available:
        for rule in provider.compositions:
            candidate = rule.composition
            if candidate.needs_working_layout and not normalizes:
                continue
            if candidate.requires_scalar and not scalar_available:
                continue
            if (is_jax and provider.jax is None) or (not is_jax and candidate.warp is None):
                continue
            if rule.supports(degree, dim, dtype, params):
                factory = candidate
                break
    if factory.requires_scalar and not scalar_available:
        raise NotImplementedError(
            f"{provider.primitive}/{provider.id} has no JAX degree-{degree} enclosure "
            f"for {dtype} with parameters {sorted(param_names(params))}"
        )
    return Composition(factory, provider, params, degree, dim, dtype, stored)


def primitives() -> frozenset[str]:
    return frozenset(primitive for primitive, _ in _providers)


def providers(selection: Mapping[str, str] | Providers | None = None) -> Providers:
    """Validated, hashable selection; primitives left out use their default."""
    pairs = dict(selection or {})
    for key in pairs.items():
        if key not in _providers:
            raise ValueError(f"Unknown provider {key[1]!r} for primitive {key[0]!r}")
    return tuple(sorted(pairs.items()))


def get(primitive: str, provider: str | None = None) -> Provider:
    selected = _defaults.get(primitive) if provider is None else provider
    try:
        return _providers[(primitive, selected)]
    except KeyError:
        raise NotImplementedError(f"No provider {selected!r} for primitive {primitive!r}") from None


def select(primitive: str, selection: Providers) -> Provider:
    return get(primitive, dict(selection).get(primitive))


def param_names(params: Params) -> frozenset[str]:
    return frozenset(name for name, _ in params)


def jax_enclosure(provider: Provider, degree: int, dtype, params: Params = ()) -> ScalarEnclosure:
    """Scalar enclosure(center, region) of one degree, bound to its static parameters.

    Unsupported degrees, dtypes or parameter names raise; so does a center whose
    dtype differs from the selected one (checked while tracing).
    """
    enclosure = (
        None if provider.jax is None else provider.jax.enclosure(degree, dtype, param_names(params))
    )
    if enclosure is None:
        raise NotImplementedError(
            f"{provider.primitive}/{provider.id} has no JAX degree-{degree} enclosure "
            f"for {np.dtype(dtype)} with parameters {sorted(param_names(params))}"
        )
    selected = np.dtype(dtype)
    bound = dict(params)

    def checked(center, region):
        if np.dtype(center.dtype) != selected:
            raise TypeError(f"Selected JAX provider expects {selected}, got {center.dtype}")
        result = enclosure(center, region, **bound)
        if result.dim != 1:
            raise ValueError("Scalar JAX providers must return a polynomial with dim=1")
        return result

    return checked


def jax_elemental(provider: Provider, params: Params = ()) -> Callable:
    """The (center, region, degree) form compositions call, resolved while tracing."""

    def enclose(center, region, degree):
        return jax_enclosure(provider, degree, center.dtype, params)(center, region)

    return enclose


@functools.cache
def warp_implementation(provider: Provider):
    """The provider's WarpImplementation, built once."""
    if provider.warp is None:
        raise NotImplementedError(f"{provider.primitive}/{provider.id} has no Warp implementation")
    implementation = provider.warp()
    _validate_rules(provider, implementation, "warp")
    return implementation


def _warp(module: str, factory: str = "implementation") -> Callable[[], Any]:
    return lambda: getattr(import_module(f"jnp_bounds.warp_kernels.primitives.{module}"), factory)()


register(
    Provider("softplus", "softplus", softplus.IMPLEMENTATION, _warp("softplus"), rules.SOFTPLUS),
    default=True,
)
register(
    Provider("exp", "exp", exp.IMPLEMENTATION, _warp("exp"), rules.SHARP_SCALAR_PATH), default=True
)
register(
    Provider("tanh", "tanh", tanh.IMPLEMENTATION, _warp("tanh"), rules.SHARP_SCALAR_PATH), default=True
)
register(
    Provider("sigmoid", "sigmoid", sigmoid.IMPLEMENTATION, _warp("sigmoid"), rules.SHARP_SCALAR_PATH),
    default=True,
)
register(
    Provider("sin", "sin", sin.IMPLEMENTATION, _warp("sin"), rules.QUADRATIC_PATH), default=True
)
register(
    Provider("cos", "cos", cos.IMPLEMENTATION, _warp("cos"), rules.QUADRATIC_PATH), default=True
)
register(
    Provider("swish", "swish", swish.IMPLEMENTATION, _warp("swish"), rules.QUADRATIC_PATH),
    default=True,
)
register(
    Provider(
        "swish", "swish/sharp", warp=_warp("swish", "sharp_implementation"),
        compositions=rules.FP32_SHARP_SCALAR_PATH,
    )
)
register(Provider("pow", "pow", power.IMPLEMENTATION, _warp("pow"), rules.POWER), default=True)
register(
    Provider(
        "ipow",
        "ipow",
        power.INTEGER_IMPLEMENTATION,
        _warp("pow", "integer_implementation"),
        rules.INTEGER_POWER,
    ),
    default=True,
)
register(Provider("log", "log", log.IMPLEMENTATION, _warp("log"), rules.LOG), default=True)
register(
    Provider("gelu", "gelu", gelu.IMPLEMENTATION, _warp("gelu"), rules.QUADRATIC_PATH), default=True
)
register(
    Provider(
        "gelu", "gelu/sharp", warp=_warp("gelu", "sharp_implementation"),
        compositions=rules.FP32_SHARP_SCALAR_PATH,
    )
)
