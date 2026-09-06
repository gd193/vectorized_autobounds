"""Regression tests for exact factorial constants and coefficient dtypes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import elementwise_functions as ef


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("shape", [(), (2,)])
def test_low_order_factorial_coefficients(
    dtype: type[np.float32] | type[np.float64], shape: tuple[int, ...]
) -> None:
    with jax.enable_x64(True):
        x0 = jnp.zeros(shape, dtype=dtype)
        coefficients = ef.get_taylor_polynomial_coefficients(ef.EXP, 2, x0)
        expected = np.array([1.0, 1.0, 0.5], dtype=dtype)
        if shape:
            expected = np.broadcast_to(expected[:, None], coefficients.shape)
        assert coefficients.dtype == dtype
        np.testing.assert_array_equal(coefficients, expected)

        log_derivative = ef.get_function(ef.LOG.derivative_id(3))
        result = jax.jit(log_derivative)(jnp.ones(shape, dtype=dtype))
        assert result.dtype == dtype
        np.testing.assert_array_equal(result, np.full(shape, 2.0, dtype=dtype))
