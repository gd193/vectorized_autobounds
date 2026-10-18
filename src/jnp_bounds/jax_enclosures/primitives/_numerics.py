"""JAX numerics shared by the scalar enclosure modules."""

import jax.numpy as jnp

from jnp_bounds.types import jax_NDArray


def _horner(coeffs: tuple[float, ...], z: jax_NDArray) -> jax_NDArray:
    """sum_j coeffs[j] * z**j, unrolled at trace time into a plain FMA chain."""
    acc = jnp.full_like(z, coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = acc * z + c
    return acc
