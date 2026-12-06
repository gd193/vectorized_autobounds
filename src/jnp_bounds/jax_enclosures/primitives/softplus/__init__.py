"""Stable scalar Softplus enclosures for JAX."""

from functools import partial

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.softplus.candidates import (
    PATH,
    softplus_convex,
)
from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import SPECS, degree0
from jnp_bounds.jax_enclosures.primitives.softplus.stationary import stationary
from jnp_bounds.jax_enclosures.protocols import (
    CompositionHooks,
    JaxEnclosureSpec,
    JaxImplementation,
)
from jnp_bounds.types import Interval


def _value_range(region):
    lo, hi = map(jax.nn.softplus, ia.endpoints(region))
    return Interval(jnp.maximum(0, jnp.nextafter(lo, -jnp.inf)), jnp.nextafter(hi, jnp.inf))


IMPLEMENTATION = JaxImplementation(
    enclosures=(JaxEnclosureSpec(0, degree0), *SPECS),
    hooks=CompositionHooks(
        partial(native_coefficients, jax.nn.softplus),
        path=PATH,
        candidates=(("softplus_convex", softplus_convex),),
        stationary=stationary,
    ),
    value_range=_value_range,
)
