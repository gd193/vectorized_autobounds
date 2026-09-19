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
@pytest.mark.parametrize("depth", [1, 2, 4, 8])
@pytest.mark.parametrize("ulp_tolerance", [4.0])
@pytest.mark.parametrize("algorithm", [None, "softplus_cheap"])
def test_public_softplus_chain_evaluation(dtype, depth, ulp_tolerance, algorithm):
    """Compare the public point evaluator to a separately compiled JAX chain."""

    def forward(x):
        for _ in range(depth):
            x = jax.nn.softplus(x)
        return x

    bound_fn = ab.taylor_bounds(
        forward, 2, composition_implementation="jax", composition_algorithm=algorithm
    )
    build = jax.jit(jax.vmap(lambda x0, radius: bound_fn(x0, trust_region_size=2 * radius)))

    @jax.jit
    def evaluate(bounds, points):
        return jax.vmap(lambda bound, xs: jax.vmap(bound)(xs))(bounds, points)

    target = jax.jit(jax.vmap(jax.vmap(forward)))
    np_dtype = np.float32 if dtype == jnp.float32 else np.float64
    # One compiled batch per depth/dtype; centers and radii are runtime inputs.
    centers, radii = np.meshgrid(
        np.asarray(
            [-120, -100, -40, -20, -2, -1, -0.37, 0, 0.37, 1, 2, 20, 40, 100, 120], dtype=np_dtype
        ),
        np.asarray([0.005, 0.02, 0.5, 1, 2], dtype=np_dtype),
        indexing="ij",
    )
    centers, radii = centers.ravel(), radii.ravel()
    witnesses = np.where(
        centers == np_dtype(0.37),
        np_dtype(0.3669529855251312),
        np.where(centers == 20, np_dtype(20.00122049490079), centers),
    )
    # Keep the saved witnesses wherever they lie inside the tested region.
    witnesses = np.where(np.abs(witnesses.astype(np.float64) - centers) < radii, witnesses, centers)
    points = np.concatenate(
        (
            centers[:, None]
            + np.linspace(-0.99 * radii, 0.99 * radii, 33, axis=-1).astype(np_dtype),
            witnesses[:, None],
            np.nextafter(centers, np_dtype(-np.inf))[:, None],
            np.nextafter(centers, np_dtype(np.inf))[:, None],
        ),
        axis=1,
    )[..., None]
    assert np.all(np.abs(points[..., 0].astype(np.float64) - centers[:, None]) < radii[:, None])
    bounds = build(jnp.asarray(centers[:, None]), jnp.asarray(radii))
    result = evaluate(bounds, jnp.asarray(points))
    assert isinstance(result, Interval)
    lower, upper, truth = map(np.asarray, (result.lower, result.upper, target(jnp.asarray(points))))
    check = ContainmentCheck(dtype=np_dtype, ulp_tolerance=ulp_tolerance)
    failures = []
    # Only diagnostics run on the host; all enclosure and function work is batched.
    for i, (center, radius) in enumerate(zip(centers, radii, strict=True)):
        try:
            check.observe(
                lower[i],
                upper[i],
                truth[i],
                msg=f"public Softplus depth={depth} center={center} radius={radius}",
            )
        except AssertionError as exc:
            failures.append(str(exc))
    assert not failures, "\n".join(failures)
    check.finish()
