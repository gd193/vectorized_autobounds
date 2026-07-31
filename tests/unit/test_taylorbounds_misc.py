"""Direct unit coverage for small TaylorBounds/enclosure helper surfaces."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds.autobounds import TaylorBounds
from jnp_bounds.enclosure_arithmetic import map_over_enclosure
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from jnp_bounds.utils.numeric import pow_kth_deriv_sign
from tests._helpers import assert_close


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_taylor_bounds_call_evaluates_underlying_polynomial(dtype: Any) -> None:
    """TaylorBounds.__call__ evaluates its enclosure at x - x0."""
    if dtype == jnp.float64:
        jax.config.update("jax_enable_x64", True)
    poly = MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray([1.0, 2.0], dtype=dtype),
        interval_coeffs=Interval(
            jnp.asarray([], dtype=dtype),
            jnp.asarray([], dtype=dtype),
        ),
        dim=1,
    )
    bounds = TaylorBounds(x0=jnp.asarray([3.0], dtype=dtype), polynomial_enclosure=poly)

    result = bounds(jnp.asarray([5.0], dtype=dtype))

    assert_close(
        result,
        np.asarray(5.0, dtype=np.float64 if dtype == jnp.float64 else np.float32),
        n_ulp=1,
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_taylor_bounds_call_preserves_interval_output(dtype: Any) -> None:
    """Interval coefficients should produce an Interval result from __call__."""
    if dtype == jnp.float64:
        jax.config.update("jax_enable_x64", True)
    poly = MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray([[1.0]], dtype=dtype),
        interval_coeffs=Interval(
            jnp.asarray([[2.0]], dtype=dtype),
            jnp.asarray([[3.0]], dtype=dtype),
        ),
        dim=1,
    )
    bounds = TaylorBounds(x0=jnp.asarray([3.0], dtype=dtype), polynomial_enclosure=poly)

    result = bounds(jnp.asarray([5.0], dtype=dtype))

    assert isinstance(result, Interval)
    expected_dtype = np.float64 if dtype == jnp.float64 else np.float32
    np.testing.assert_array_equal(
        np.asarray(result.lower), np.asarray([5.0], dtype=expected_dtype)
    )
    np.testing.assert_array_equal(
        np.asarray(result.upper), np.asarray([7.0], dtype=expected_dtype)
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_taylor_bounds_pytree_roundtrip(dtype: Any) -> None:
    """TaylorBounds is registered as a pytree with x0 and enclosure children."""
    if dtype == jnp.float64:
        jax.config.update("jax_enable_x64", True)
    poly = MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray([1.0, 2.0], dtype=dtype),
        interval_coeffs=Interval(
            jnp.asarray([], dtype=dtype), jnp.asarray([], dtype=dtype)
        ),
        dim=1,
    )
    bounds = TaylorBounds(x0=jnp.asarray(0.25, dtype=dtype), polynomial_enclosure=poly)

    leaves, treedef = jax.tree_util.tree_flatten(bounds)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert isinstance(rebuilt, TaylorBounds)
    assert_close(rebuilt.x0, bounds.x0, n_ulp=0, abs_floor=np.finfo(np.float32).tiny)
    assert_close(
        rebuilt.polynomial_enclosure.real_coeffs,
        poly.real_coeffs,
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


def test_map_over_enclosure_maps_real_and_interval_coefficients() -> None:
    """map_over_enclosure must transform real, lower, and upper coefficients."""
    poly = MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray([[1.0, -2.0], [3.0, -4.0]], dtype=jnp.float32),
        interval_coeffs=Interval(
            jnp.asarray([[5.0, -6.0]], dtype=jnp.float32),
            jnp.asarray([[7.0, -8.0]], dtype=jnp.float32),
        ),
        dim=1,
    )

    mapped = map_over_enclosure(poly, jnp.negative)

    assert_close(
        mapped.real_coeffs,
        -np.asarray(poly.real_coeffs),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        mapped.interval_coeffs.lower,
        -np.asarray(poly.interval_coeffs.lower),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        mapped.interval_coeffs.upper,
        -np.asarray(poly.interval_coeffs.upper),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.parametrize(
    "x_sign,p,k,expected",
    [
        (1, 3.0, 0, 1),
        (1, 3.0, 4, 0),
        (1, -1.0, 1, -1),
        (-1, 4.0, 1, -1),
        (-1, 4.0, 2, 1),
        (-1, 3.0, 3, 1),
    ],
)
def test_pow_kth_deriv_sign_matches_closed_form(
    x_sign: int, p: float, k: int, expected: int
) -> None:
    assert pow_kth_deriv_sign(x_sign, p, k) == expected


@pytest.mark.parametrize("args", [(0, 2.0, 1), (-1, 0.5, 1)])
def test_pow_kth_deriv_sign_rejects_invalid_domains(
    args: tuple[int, float, int],
) -> None:
    with pytest.raises(ValueError):
        pow_kth_deriv_sign(*args)
