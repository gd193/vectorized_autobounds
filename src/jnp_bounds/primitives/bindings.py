"""Frozen graph registrations for native primitive transfers."""

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import jax
import jax.extend as jex
import numpy as np

from jnp_bounds.primitives import registry


@dataclass(frozen=True)
class Binding:
    primitive: str
    params: registry.Params = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", tuple(sorted(self.params)))


Resolver = Callable[[jex.core.JaxprEqn, tuple[Any | None, ...]], Binding]


@dataclass(frozen=True)
class Registry:
    """Immutable registration view held by an individual transform."""

    primitives: Mapping[jex.core.Primitive, Binding | Resolver]
    composites: tuple[tuple[Callable, Binding], ...]

    def __post_init__(self) -> None:
        for function, binding in self.composites:
            _validate_composite(function, binding)
        object.__setattr__(self, "primitives", MappingProxyType(dict(self.primitives)))
        object.__setattr__(self, "composites", tuple(self.composites))


_primitives: dict[jex.core.Primitive, Binding | Resolver] = {
    jax.lax.cos_p: Binding("cos"),
    jax.lax.exp_p: Binding("exp"),
    jax.lax.log_p: Binding("log"),
    jax.lax.logistic_p: Binding("sigmoid"),
    jax.lax.sin_p: Binding("sin"),
    jax.lax.tanh_p: Binding("tanh"),
    # The floating square primitive has the same multiply and JVP as y=2.
    jax.lax.square_p: Binding("ipow", (("exponent", 2),)),
    jax.lax.sqrt_p: Binding("pow", (("exponent", 0.5), ("native", "sqrt"))),
    jax.lax.rsqrt_p: Binding("pow", (("exponent", -0.5), ("native", "rsqrt"))),
    jax.lax.cbrt_p: Binding("pow", (("exponent", 1 / 3), ("native", "cbrt"))),
}
_composites: list[tuple[Callable, Binding]] = []


def pow_binding(exponent) -> Binding:
    """Resolve one concrete uniform floating exponent without inspecting tracers."""
    if exponent is None or isinstance(exponent, jax.core.Tracer):
        raise NotImplementedError(
            "pow_p needs a static exponent (a literal or concrete constant); "
            "a traced or input-dependent exponent cannot be bound"
        )
    values = np.unique(np.asarray(exponent))
    if values.size != 1 or not np.issubdtype(values.dtype, np.floating):
        raise NotImplementedError(
            f"pow_p needs one floating-point exponent for every element, got {values}"
        )
    return Binding("pow", (("exponent", float(values[0])), ("native", "pow")))


def register_primitive(
    primitive: jex.core.Primitive, binding_or_resolver: Binding | Resolver
) -> None:
    if not isinstance(binding_or_resolver, Binding) and not callable(binding_or_resolver):
        raise TypeError("primitive registration needs a Binding or resolver")
    if primitive in _primitives:
        raise ValueError(f"primitive {primitive} is already registered")
    _primitives[primitive] = binding_or_resolver


def _validate_composite(function: Callable, binding: Binding) -> None:
    if not callable(function) or not isinstance(binding, Binding):
        raise TypeError("composite registration needs a callable and Binding")
    parameters = tuple(inspect.signature(function).parameters.values())
    required = tuple(
        p
        for p in parameters
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    if len(required) != 1 or any(
        p.kind is inspect.Parameter.VAR_POSITIONAL
        or (p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty)
        for p in parameters
    ):
        raise ValueError(
            "composite registration needs exactly one required positional operand; "
            "multivariate operations need an explicit transfer rule"
        )


def register_composite(function: Callable, binding: Binding) -> None:
    """Register a unary scalar provider's graph form.

    The caller is responsible for encoding the function's fixed semantics,
    including captured constants, in the provider identity and binding params.
    Matching compares those captured values exactly and retains native equations.
    """
    _validate_composite(function, binding)
    for existing, _ in _composites:
        if existing is function:
            raise ValueError("composite callable is already registered")
    _composites.append((function, binding))


def snapshot() -> Registry:
    return Registry(_primitives, tuple(_composites))


def resolve(
    registry: Registry, eqn: jex.core.JaxprEqn, static_operands: tuple[Any | None, ...]
) -> Binding | None:
    entry = registry.primitives.get(eqn.primitive)
    if entry is None or isinstance(entry, Binding):
        return entry
    binding = entry(eqn, static_operands)
    if not isinstance(binding, Binding):
        raise TypeError(f"resolver for {eqn.primitive} did not return a Binding")
    return binding


def gelu(x):
    """Exact GELU, distinct from JAX's default approximate variant."""
    return jax.nn.gelu(x, approximate=False)


def reciprocal(x):
    """Unary division form; distinct from floating-power native derivatives."""
    return 1 / x


def reciprocal_integer_power(x):
    """Integer-power form used by x**-1 and jnp.reciprocal."""
    return jax.lax.integer_pow(x, -1)


def _integer_pow_binding(eqn, _operands):
    exponent = eqn.params["y"]
    if exponent == -1:
        return Binding("pow", (("exponent", -1.0), ("native", "reciprocal")))
    return Binding("ipow", (("exponent", exponent),))


register_primitive(jax.lax.integer_pow_p, _integer_pow_binding)
register_primitive(jax.lax.pow_p, lambda eqn, operands: pow_binding(operands[1]))
register_composite(jax.nn.silu, Binding("swish"))
register_composite(jax.nn.sigmoid, Binding("sigmoid"))
register_composite(jax.nn.softplus, Binding("softplus"))
register_composite(gelu, Binding("gelu"))
register_composite(reciprocal, Binding("pow", (("exponent", -1.0), ("native", "reciprocal"))))
register_composite(
    reciprocal_integer_power,
    Binding("pow", (("exponent", -1.0), ("native", "reciprocal"))),
)
