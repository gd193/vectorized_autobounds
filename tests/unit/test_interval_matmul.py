"""Strict point/interval matrix tests for finite normal f32/f64 inputs.

Exact stored-input extrema use rational arithmetic, never rounded NumPy
products or containment tolerances. Native JAX witnesses are a separate sampled
check. Underflow/overflow and reduced precision are outside this guarantee.
"""

from fractions import Fraction as F

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval

jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.required_axes(dtype={"float32", "float64"})
_DTYPES = [np.float32, np.float64]
_DIMS = (((1,), (0,)), ((), ()))


def _assert_exact(out, lo, hi, b, axes=(1, 0)):
    """Object-array contractions perform exact rational arithmetic."""
    rational = np.vectorize(lambda x: F(float(x)), otypes=[object])
    l, u, w = map(rational, (lo, hi, b))
    wp, wn = np.maximum(w, 0), np.minimum(w, 0)
    lower = np.tensordot(l, wp, axes=axes) + np.tensordot(u, wn, axes=axes)
    upper = np.tensordot(u, wp, axes=axes) + np.tensordot(l, wn, axes=axes)
    ol, ou = np.asarray(out.lower), np.asarray(out.upper)
    assert ol.shape == ou.shape == lower.shape
    assert ol.dtype == ou.dtype == lo.dtype
    assert np.all(np.isfinite(ol)) and np.all(np.isfinite(ou))
    assert np.all(rational(ol) <= lower)
    assert np.all(lower <= upper)
    assert np.all(upper <= rational(ou))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "n,radius,kind",
    [
        (1, 0.0, "mixed"),
        (4, 0.001, "positive"),
        (16, 1.0, "negative"),
        (32, 0.0, "mixed"),
        (32, 1e-6, "mixed"),
        (32, 0.001, "mixed"),
        (64, 0.0, "cancel"),
        (128, 0.001, "mixed"),
        (32, 0.01, "scaled"),
        (8, 1.0, "zero"),
    ],
)
def test_matmul_containment(dtype, compiled, reverse, n, radius, kind):
    rng = np.random.default_rng(6501)
    m = rng.normal(size=(2, n)).astype(dtype)
    b = rng.normal(size=(n, 4)).astype(dtype)
    if kind in ("positive", "negative"):
        b = np.abs(b) * (1 if kind == "positive" else -1)
    elif kind == "cancel":
        m[:] = np.tile([1.0, -1.0], n // 2)
        m[:, -1] = np.nextafter(dtype(-1), dtype(0))
        b[:] = 1
    elif kind == "scaled":
        m = np.ldexp(m, rng.integers(-40, 40, m.shape))
        b = np.ldexp(b, rng.integers(-40, 40, b.shape))
    elif kind == "zero":
        b[:] = 0
    lo, hi = (m - dtype(radius)).astype(dtype), (m + dtype(radius)).astype(dtype)

    def fn(a, b):
        if reverse:
            result = ia.matrix_multiplication(
                b.T, Interval(a.lower.T, a.upper.T), dimension_numbers=_DIMS
            )
            return Interval(result.lower.T, result.upper.T)
        return ia.matrix_multiplication(a, b, dimension_numbers=_DIMS)

    out = (jax.jit(fn) if compiled else fn)(
        Interval(jnp.asarray(lo), jnp.asarray(hi)), jnp.asarray(b)
    )
    _assert_exact(out, lo, hi, b)
    if kind == "zero":
        np.testing.assert_array_equal(out.lower, 0)
        np.testing.assert_array_equal(out.upper, 0)

    # Native rounded endpoint evaluations, independently of exact-real tests.
    def witness(x):
        return jax.vmap(jax.vmap(jnp.dot, in_axes=(1, 1)), in_axes=(0, None))(x, jnp.asarray(b))

    l = jnp.where(b[None] >= 0, lo[:, :, None], hi[:, :, None])
    u = jnp.where(b[None] >= 0, hi[:, :, None], lo[:, :, None])
    assert np.all(np.asarray(out.lower) <= np.asarray(jax.jit(witness)(l)))
    assert np.all(np.asarray(out.upper) >= np.asarray(jax.jit(witness)(u)))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "a_shape,b_shape,axes",
    [
        ((2, 8), (8, 3), (1, 0)),
        ((8, 2), (8, 3), (0, 0)),
        ((2, 8), (3, 8), (1, 1)),
        ((8, 2), (3, 8), (0, 1)),
        ((2, 3, 8), (8, 4), (2, 0)),
    ],
)
def test_matmul_layouts(dtype, a_shape, b_shape, axes):
    rng = np.random.default_rng(11)
    lo = rng.normal(size=a_shape).astype(dtype)
    hi = (lo + dtype(0.01)).astype(dtype)
    b = rng.normal(size=b_shape).astype(dtype)
    dims = (((axes[0],), (axes[1],)), ((), ()))
    fn = jax.jit(lambda a, b: ia.matrix_multiplication(a, b, dimension_numbers=dims))
    out = fn(Interval(jnp.asarray(lo), jnp.asarray(hi)), jnp.asarray(b))
    _assert_exact(out, lo, hi, b, axes)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_accumulation_regression(dtype):
    """Old sign-split + 2eps padding misses this exact sum on CPU f32."""
    a = jnp.full((1, 512), 0.37, dtype)
    b = jnp.full((512, 1), 0.37, dtype)
    out = jax.jit(lambda a, b: ia.matrix_multiplication(a, b, dimension_numbers=_DIMS))(
        Interval(a, a), b
    )
    exact = 512 * F(float(a[0, 0])) ** 2
    assert F(float(out.lower[0, 0])) <= exact <= F(float(out.upper[0, 0]))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_plain_array_passthrough(dtype):
    rng = np.random.default_rng(42)
    a, b = jnp.asarray(rng.normal(size=(3, 8)), dtype), jnp.asarray(rng.normal(size=(8, 2)), dtype)
    fn = jax.jit(lambda a, b: ia.matrix_multiplication(a, b, dimension_numbers=_DIMS))
    expected = jax.jit(lambda a, b: jax.lax.dot_general(a, b, _DIMS))(a, b)
    out = fn(a, b)
    assert not isinstance(out, Interval)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_three_dots_without_endpoint_stepping(dtype):
    """Structural performance guard, not a validity test."""
    a = Interval(jnp.ones((2, 32), dtype), jnp.full((2, 32), 2, dtype))
    b = jnp.ones((32, 4), dtype)
    fn = lambda a, b: ia.matrix_multiplication(a, b, dimension_numbers=_DIMS)
    names = [eq.primitive.name for eq in jax.make_jaxpr(fn)(a, b).jaxpr.eqns]
    assert names.count("dot_general") == 3
    assert not {"nextafter", "bitcast_convert_type", "select_n", "custom_jvp_call"}.intersection(
        names
    )
