"""Stable scalar Softplus enclosures for JAX."""

from functools import partial

import jax

from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.softplus.candidates import (
    PATH,
    softplus_convex,
    softplus_cubic,
    softplus_scalar,
)
from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import (
    SPECS,
    degree0,
)
from jnp_bounds.jax_enclosures.protocols import (
    CompositionHooks,
    JaxEnclosureSpec,
    JaxImplementation,
)

IMPLEMENTATION = JaxImplementation(
    enclosures=(JaxEnclosureSpec(0, degree0), *SPECS),
    hooks=CompositionHooks(
        partial(native_coefficients, jax.nn.softplus),
        path=PATH,
        cubic=softplus_cubic,
        candidates=(("softplus_scalar", softplus_scalar), ("softplus_convex", softplus_convex)),
    ),
)
