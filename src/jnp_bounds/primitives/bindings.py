"""Graph bindings: which jaxpr primitive computes which catalog primitive.

A binding fixes the primitive's static parameters, so sqrt_p binds
Binding("pow", (("exponent", 0.5), ("native", "sqrt"))): "native" names the JAX
function whose forward/JVP chain the fixed coefficients follow. pow_p takes its
exponent as an operand; pow_binding binds it per equation when it is static.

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
import numpy as np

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
    jax.lax.sqrt_p: Binding("pow", (("exponent", 0.5), ("native", "sqrt"))),
    jax.lax.rsqrt_p: Binding("pow", (("exponent", -0.5), ("native", "rsqrt"))),
    # The real cube root, odd on negative arguments; never x**(1/3) through pow.
    jax.lax.cbrt_p: Binding("pow", (("exponent", 1 / 3), ("native", "cbrt"))),
}
ELEMENTWISE = MappingProxyType(_elementwise)


def pow_binding(exponent) -> Binding:
    """Binding of pow_p(x, exponent) for a static exponent operand.

    exponent is the operand's value when it is a jaxpr literal or a closed-over
    constant, else None (a runtime parameter or a value depending on the bound
    input). Missing, traced or non-uniform exponents raise: the pow provider
    compiles one exponent in.
    """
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
