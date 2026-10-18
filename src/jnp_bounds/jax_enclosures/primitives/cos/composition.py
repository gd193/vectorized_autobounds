"""Quadratic cos composition: the transfer in sin.composition with cos = sin'."""

import functools

from jnp_bounds.jax_enclosures.primitives.cos import cos_enclosure
from jnp_bounds.jax_enclosures.primitives.sin.composition import _FLOATS, compose
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, CompositionSpec

COMPOSITION = CompositionSpec(
    "cos",
    "standard",
    ((2, ANY_DIMENSION),),
    functools.partial(compose, 1, elemental_provider=cos_enclosure),
    _FLOATS,
)
