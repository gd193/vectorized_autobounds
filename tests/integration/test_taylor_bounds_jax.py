"""JAX-only end-to-end soundness tests for TaylorBounds.

This module intentionally imports no Warp code.  Containment is directional:
rounding slop is not accepted because a value outside the returned interval is
an unsound bound, even when the miss is only a few ULPs.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import autobounds as ab
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval

jax.config.update("jax_enable_x64", True)


def test_fp64_softplus_nested_jit_is_handled_by_public_bound_api() -> None:
    """The registered fp64 rewrite must eliminate softplus's jit wrapper."""
    x0 = jnp.asarray([0.2], dtype=jnp.float64)
    bound_fn = ab.taylor_bounds(
        jax.nn.softplus, 2, False, composition_implementation="jax"
    )
    bounds = bound_fn(x0, trust_region_size=jnp.asarray(0.06, dtype=jnp.float64))
    evaluated = ipoly.eval(
        bounds.polynomial_enclosure, jnp.asarray([0.01], dtype=jnp.float64)
    )
    assert isinstance(evaluated, Interval)
    truth = jax.nn.softplus(x0 + 0.01)
    assert np.all(np.asarray(evaluated.lower) <= np.asarray(truth))
    assert np.all(np.asarray(truth) <= np.asarray(evaluated.upper))
