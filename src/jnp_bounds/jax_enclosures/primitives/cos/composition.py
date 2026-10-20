"""Quadratic cos composition: the transfer in sin.composition with cos = sin'."""

import functools

from jnp_bounds.jax_enclosures.primitives.sin.composition import compose
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, JaxComposition

COMPOSITION = JaxComposition("standard", ((2, ANY_DIMENSION),), functools.partial(compose, 1))
