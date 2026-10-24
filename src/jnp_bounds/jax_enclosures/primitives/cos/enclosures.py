"""Scalar cos enclosures: cos = sin', on the periodic core in sin.enclosures."""

import functools

from jnp_bounds.jax_enclosures.primitives.sin.enclosures import _enclosure, _ratio_bounds
from jnp_bounds.types import Interval, jax_NDArray


def cos_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-1 cos remainder ratio."""
    return _ratio_bounds(1, x0, x, 1)


def cos_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 cos remainder ratio."""
    return _ratio_bounds(1, x0, x, 2)


def cos_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-3 cos remainder ratio."""
    return _ratio_bounds(1, x0, x, 3)


degree1 = functools.partial(_enclosure, 1, "cos", 1)
degree2 = functools.partial(_enclosure, 1, "cos", 2)
degree3 = functools.partial(_enclosure, 1, "cos", 3)
