"""Static-exponent pow enclosures for JAX: x**p, sqrt, rsqrt and the real cube root."""

from dataclasses import replace
from functools import partial

from jnp_bounds.jax_enclosures.primitives.pow.composition import COMPOSITION
from jnp_bounds.jax_enclosures.primitives.pow.enclosures import (
    degree1,
    degree2,
    degree3,
    integer_image,
    pow_cubic_ratio_bounds,
    pow_linear_ratio_bounds,
    pow_ratio_bounds,
    value_range,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

PARAMS = ("exponent", "native")


IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, params=PARAMS, ratio=pow_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, params=PARAMS, ratio=pow_ratio_bounds),
        JaxEnclosureSpec(3, degree3, params=PARAMS, ratio=pow_cubic_ratio_bounds),
    ),
    compositions=(COMPOSITION,),
    value_range=value_range,
)

INTEGER_IMPLEMENTATION = JaxImplementation(
    enclosures=tuple(
        JaxEnclosureSpec(
            degree,
            partial(enclose, native="ipow"),
            params=("exponent",),
            ratio=partial(ratio, native="ipow"),
        )
        for degree, enclose, ratio in (
            (1, degree1, pow_linear_ratio_bounds),
            (2, degree2, pow_ratio_bounds),
            (3, degree3, pow_cubic_ratio_bounds),
        )
    ),
    compositions=(
        replace(
            COMPOSITION, compose=partial(COMPOSITION.compose, native="ipow"), params=("exponent",)
        ),
    ),
    value_range=integer_image,
)
