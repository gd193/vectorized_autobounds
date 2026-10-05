"""Softplus-specific layout selection using the established numerical helpers."""

import jax
import numpy as np

from jnp_bounds.jax_enclosures.primitives.softplus import softplus_enclosure
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, CompositionSpec


def compose_softplus(
    inner, region, *, degree, dim, supplied_range=None, elemental_provider=softplus_enclosure
):
    """Return a specialized enclosure, or None for the generic polynomial path."""
    if inner.basis != "monomial":
        return None
    match degree, dim, inner.num_real_coeffs, inner.num_interval_coeffs:
        case 3, 1, 3, 0 | 1:
            from jnp_bounds._softplus_composition import compose_softplus_cubic

            return compose_softplus_cubic(inner, region, elemental_provider, supplied_range)
        case 2, 1, 2, 1:
            from jnp_bounds._softplus_composition import (
                compose_softplus_cheap,
                softplus_cheap_argument_range,
            )

            elemental_region = softplus_cheap_argument_range(inner, region, supplied_range)
            outer = jax.vmap(elemental_provider, in_axes=(0, 0, None), out_axes=1)(
                inner.real_coeffs[0], elemental_region, degree
            )
            return compose_softplus_cheap(outer, inner, region)
        case 2, dimensions, fixed, top if (
            dimensions > 1
            and fixed == dimensions + 1
            and top in (0, dimensions * (dimensions + 1) // 2)
        ):
            from jnp_bounds._softplus_composition import compose_softplus_secant

            return compose_softplus_secant(inner, region, elemental_provider)
        case _:
            return None


COMPOSITION = CompositionSpec(
    "softplus",
    "softplus_cheap",
    ((2, ANY_DIMENSION), (3, 1)),
    compose_softplus,
    (np.dtype("float32"), np.dtype("float64")),
)
