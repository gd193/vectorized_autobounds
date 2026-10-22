"""Graph bindings: which jaxpr primitive computes which catalog primitive.

A binding fixes the primitive's static parameters, so sqrt_p can bind
Binding("pow", (("exponent", 0.5),)).

Jitted ``jax.nn`` wrappers appear as nested calls in a jaxpr. Each gets a
private primitive and rewrite rules replacing the call, so the walker sees one
equation per activation.
"""

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType

import jax
import jax.extend as jex
import jax.numpy as jnp

from jnp_bounds.primitives import catalog


@dataclass(frozen=True)
class Binding:
    primitive: str
    params: catalog.Params = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", tuple(sorted(self.params)))


_elementwise: dict[jex.core.Primitive, Binding] = {
    jax.lax.cos_p: Binding("cos"),
    jax.lax.exp_p: Binding("exp"),
    jax.lax.log_p: Binding("log"),
    jax.lax.logistic_p: Binding("sigmoid"),
    jax.lax.sin_p: Binding("sin"),
    jax.lax.tanh_p: Binding("tanh"),
}
ELEMENTWISE = MappingProxyType(_elementwise)

# Callables returning (pattern, replacement) jaxprs. Each is traced when the
# rule is applied, so the pair matches the active JAX configuration.
REWRITE_RULES: list[Callable[[], tuple[jex.core.Jaxpr, jex.core.Jaxpr]]] = []


def _bind_function(f: Callable[[jnp.ndarray], jnp.ndarray], binding: Binding) -> None:
    p = jex.core.Primitive(f"__autobound_{f.__name__}__")
    p.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
    # One rule per dtype: an fp32 input under x64 must match an fp32 pattern.
    # Registration often precedes enabling x64, so build fp64 under x64.
    for dtype in (jnp.float32, jnp.float64):
        with jax.enable_x64(dtype == jnp.float64):
            proto = jnp.array([0.0], dtype=dtype)
            pattern = jax.make_jaxpr(f)(proto).jaxpr
            replacement = jax.make_jaxpr(p.bind)(proto).jaxpr
        REWRITE_RULES.append(
            lambda pattern=pattern, replacement=replacement: (pattern, replacement)
        )
    _elementwise[p] = binding


def gelu(x):
    """Exact GELU x*Phi(x): the pattern is jax.nn.gelu's call with approximate=False.

    The tanh-based approximate GELU (JAX's default) traces to a different call. It
    is not rewritten and composes from its tanh, mul and integer_pow equations.
    """
    return jax.nn.gelu(x, approximate=False)


# Rules apply in order. silu calls sigmoid, so it must match before sigmoid
# is rewritten; jax.nn.swish is the same function.
_bind_function(jax.nn.silu, Binding("swish"))
_bind_function(jax.nn.sigmoid, Binding("sigmoid"))
_bind_function(jax.nn.softplus, Binding("softplus"))
_bind_function(gelu, Binding("gelu"))
if unbound := {b.primitive for b in _elementwise.values()} - catalog.primitives():
    raise ValueError(f"Graph bindings name unregistered primitives: {sorted(unbound)}")
