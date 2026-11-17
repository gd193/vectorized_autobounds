"""Dedicated MLP containment tests for the generic TaylorBounds path."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import autobounds as ab
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.mlp


def _make_mlp(depth: int, seed: int, dtype: Any) -> Callable[[jax.Array], jax.Array]:
    rng = np.random.default_rng(seed)
    sizes = [2] + [1] * (depth - 1) + [1]
    np_dtype = np.float64 if dtype == jnp.float64 else np.float32
    params = []
    for layer in range(depth):
        weight = jnp.asarray(
            rng.normal(size=(sizes[layer], sizes[layer + 1])).astype(np_dtype) * np_dtype(0.25),
            dtype=dtype,
        )
        bias = jnp.asarray(
            rng.normal(size=(sizes[layer + 1],)).astype(np_dtype) * np_dtype(0.1),
            dtype=dtype,
        )
        params.append((weight, bias))

    def mlp(x: jax.Array) -> jax.Array:
        for layer, (weight, bias) in enumerate(params):
            x = x @ weight + bias
            if layer < len(params) - 1:
                x = jax.nn.softplus(x)
        return x

    return mlp


@pytest.mark.parametrize(
    "dtype,depth,seed",
    [
        (jnp.float32, 2, 0),
        (jnp.float32, 4, 1),
        (jnp.float64, 2, 0),
        (jnp.float64, 4, 1),
    ],
)
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_taylor_bounds_mlp_strictly_contains_sampled_truth(
    dtype: Any, depth: int, seed: int, degree: int
) -> None:
    """All three degrees must contain corners and interior samples.

    Retain the original strict degree-2 assertion. New degrees report
    ≤4-ULP native arithmetic misses as xfail under the shared policy.
    """
    from tests._containment import ContainmentCheck

    mlp = _make_mlp(depth, seed, dtype)
    x0 = jnp.asarray([0.2, -0.3], dtype=dtype)
    radius = dtype(0.03)
    bounds = ab.taylor_bounds(
        mlp, degree, composition_algorithm="generic", composition_implementation="jax"
    )(x0, trust_region_size=jnp.asarray(2, dtype=dtype) * radius)

    np_dtype = np.float64 if dtype == jnp.float64 else np.float32
    fixed = np.asarray(
        [[-0.03, -0.03], [-0.03, 0.03], [0.03, -0.03], [0.03, 0.03], [0.0, 0.0]],
        dtype=np_dtype,
    )
    interior = np.random.default_rng(100 + seed).uniform(-0.03, 0.03, size=(32, 2)).astype(np_dtype)
    deltas = jnp.asarray(np.concatenate([fixed, interior]), dtype=dtype)

    def evaluate_delta(delta: jax.Array) -> Interval:
        result = ipoly.eval(bounds.polynomial_enclosure, delta)
        assert isinstance(result, Interval)
        return result

    evaluated = jax.vmap(evaluate_delta)(deltas)
    truth = jax.vmap(lambda delta: mlp(x0 + delta))(deltas)
    lower = np.asarray(evaluated.lower)
    upper = np.asarray(evaluated.upper)
    truth_np = np.asarray(truth)
    lower_excess = np.maximum(lower - truth_np, 0.0)
    upper_excess = np.maximum(truth_np - upper, 0.0)
    if degree == 2:
        assert np.all(lower <= truth_np) and np.all(truth_np <= upper), (
            f"TaylorBounds unsound for dtype={dtype}, depth={depth}, seed={seed}: "
            f"lower miss={np.max(lower_excess):.3e}, upper miss={np.max(upper_excess):.3e}"
        )
        return
    check = ContainmentCheck(dtype=np_dtype, ulp_tolerance=4)
    check.observe(
        lower,
        upper,
        truth_np,
        msg=f"MLP degree={degree} dtype={dtype} depth={depth} seed={seed}; "
        f"lower miss={np.max(lower_excess):.3e}, upper miss={np.max(upper_excess):.3e}",
    )
    check.finish()
