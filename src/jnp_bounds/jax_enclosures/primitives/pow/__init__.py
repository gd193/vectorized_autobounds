"""Static-exponent pow enclosures for JAX: x**p, sqrt, rsqrt and the real cube root."""

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives.pow.composition import COMPOSITION
from jnp_bounds.jax_enclosures.primitives.pow.enclosures import (
    degree1,
    degree2,
    degree3,
    pow_cubic_ratio_bounds,
    pow_linear_ratio_bounds,
    pow_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

PARAMS = ("exponent", "native")


def value_range(region, *, exponent, native):
    """Independent reciprocal image only for the matching native operation."""
    return ia.reciprocal(region) if exponent == -1 and native in ("pow", "reciprocal") else None


IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, params=PARAMS, ratio=pow_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, params=PARAMS, ratio=pow_ratio_bounds),
        JaxEnclosureSpec(3, degree3, params=PARAMS, ratio=pow_cubic_ratio_bounds),
    ),
    compositions=(COMPOSITION,),
    value_range=value_range,
)
