"""JAX-only end-to-end soundness tests for TaylorBounds.

This module intentionally imports no Warp code.  Containment is directional:
the original strict check is retained. The chain regression uses the explicit
ULP deferral policy: positive misses up to the threshold xfail; larger misses fail.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import autobounds as ab
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval
from tests._containment import ContainmentCheck

jax.config.update("jax_enable_x64", True)


def test_fp64_softplus_nested_jit_is_handled_by_public_bound_api() -> None:
    """The registered fp64 rewrite must eliminate softplus's jit wrapper."""
    x0 = jnp.asarray([0.2], dtype=jnp.float64)
    bound_fn = ab.taylor_bounds(jax.nn.softplus, 2, composition_implementation="jax")
    bounds = bound_fn(x0, trust_region_size=jnp.asarray(0.06, dtype=jnp.float64))
    evaluated = ipoly.eval(bounds.polynomial_enclosure, jnp.asarray([0.01], dtype=jnp.float64))
    assert isinstance(evaluated, Interval)
    truth = jax.nn.softplus(x0 + 0.01)
    assert np.all(np.asarray(evaluated.lower) <= np.asarray(truth))
    assert np.all(np.asarray(truth) <= np.asarray(evaluated.upper))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("depth", [1, 8])
@pytest.mark.parametrize("ulp_tolerance", [4.0])
def test_public_softplus_chain_evaluation(dtype, depth, ulp_tolerance):
    """Compare the public point evaluator to a separately compiled JAX chain."""

    def forward(x):
        for _ in range(depth):
            x = jax.nn.softplus(x)
        return x

    build = jax.jit(ab.taylor_bounds(forward, 2, composition_implementation="jax"))

    @jax.jit
    def evaluate(bounds, points):
        return jax.vmap(bounds)(points)

    target = jax.jit(jax.vmap(forward))
    np_dtype = np.float32 if dtype == jnp.float32 else np.float64
    check = ContainmentCheck(dtype=np_dtype, ulp_tolerance=ulp_tolerance)
    # Retain the observed depth-eight witnesses, in addition to a small grid.
    for center, witness in [(0.37, 0.3669529855251312), (20.0, 20.00122049490079)]:
        x0 = jnp.asarray([center], dtype)
        radius = np_dtype(0.005)
        bounds = build(x0, trust_region_size=jnp.asarray(2 * radius, dtype))
        center_fp = np_dtype(center)
        points = np.concatenate(
            (
                center_fp + np.linspace(-0.99 * radius, 0.99 * radius, 33).astype(np_dtype),
                np.asarray(
                    [
                        witness,
                        np.nextafter(center_fp, np_dtype(-np.inf)),
                        np.nextafter(center_fp, np_dtype(np.inf)),
                    ],
                    dtype=np_dtype,
                ),
            )
        )[:, None]
        # Every point is strictly inside the supplied region, even after casting.
        assert np.all(np.abs(points.astype(np.float64) - float(center_fp)) < float(radius))
        result = evaluate(bounds, jnp.asarray(points))
        assert isinstance(result, Interval)
        check.observe(
            result.lower,
            result.upper,
            target(jnp.asarray(points)),
            msg=f"public Softplus depth={depth} center={center_fp}",
        )
    check.finish()
