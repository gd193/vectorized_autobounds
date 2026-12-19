"""Strict point/interval matrix tests for finite normal f32/f64 inputs.

Exact stored-input extrema use rational arithmetic, never rounded NumPy
products or containment tolerances. Native JAX witnesses are a separate sampled
check. Underflow/overflow and reduced precision are outside this guarantee.
"""

from fractions import Fraction as F
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import MidpointRadius

jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.required_axes(dtype={"float32", "float64"})
_DTYPES = [np.float32, np.float64]
_DIMS = (((1,), (0,)), ((), ()))


def _assert_exact(out, lo, hi, b, axes=(1, 0), source=None):
    """Object-array contractions perform exact rational arithmetic."""
    if source is not None:
        assert type(out) is type(source)
    rational = np.vectorize(lambda x: F(float(x)), otypes=[object])
    l, u, w = map(rational, (lo, hi, b))
    if isinstance(source, MidpointRadius):
        m, r = (rational(np.asarray(x)) for x in (source.midpoint, source.radius))
        l, u = m - r, m + r
    wp, wn = np.maximum(w, 0), np.minimum(w, 0)
    lower = np.tensordot(l, wp, axes=axes) + np.tensordot(u, wn, axes=axes)
    upper = np.tensordot(u, wp, axes=axes) + np.tensordot(l, wn, axes=axes)
    ol, ou = map(np.asarray, ia.endpoints(out))
    assert ol.shape == ou.shape == lower.shape
    assert ol.dtype == ou.dtype == lo.dtype
    assert np.all(np.isfinite(ol)) and np.all(np.isfinite(ou))
    exact_lo, exact_hi = rational(ol), rational(ou)
    if isinstance(out, MidpointRadius):
        m, r = (rational(np.asarray(x)) for x in (out.midpoint, out.radius))
        exact_lo, exact_hi = m - r, m + r
    assert np.all(exact_lo <= lower)
    assert np.all(lower <= upper)
    assert np.all(upper <= exact_hi)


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
def test_matmul_containment(dtype, compiled, reverse, representation, n, radius, kind):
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
                b.T, ia.map_structure(lambda x: x.T, a), dimension_numbers=_DIMS
            )
            return ia.map_structure(lambda x: x.T, result)
        return ia.matrix_multiplication(a, b, dimension_numbers=_DIMS)

    source = ia.from_endpoints(jnp.asarray(lo), jnp.asarray(hi), like=representation)
    out = (jax.jit(fn) if compiled else fn)(source, jnp.asarray(b))
    _assert_exact(out, lo, hi, b, source=source)
    if kind == "zero":
        np.testing.assert_array_equal(ia.lower(out), 0)
        np.testing.assert_array_equal(ia.upper(out), 0)

    # Native rounded endpoint evaluations, independently of exact-real tests.
    def witness(x):
        dot = partial(jnp.dot, precision=jax.lax.Precision.HIGHEST)
        return jax.vmap(jax.vmap(dot, in_axes=(1, 1)), in_axes=(0, None))(x, jnp.asarray(b))

    l = jnp.where(b[None] >= 0, lo[:, :, None], hi[:, :, None])
    u = jnp.where(b[None] >= 0, hi[:, :, None], lo[:, :, None])
    assert np.all(np.asarray(ia.lower(out)) <= np.asarray(jax.jit(witness)(l)))
    assert np.all(np.asarray(ia.upper(out)) >= np.asarray(jax.jit(witness)(u)))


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
@pytest.mark.parametrize("prepared", [False, True])
def test_matmul_layouts(dtype, a_shape, b_shape, axes, representation, prepared):
    rng = np.random.default_rng(11)
    lo = rng.normal(size=a_shape).astype(dtype)
    hi = (lo + dtype(0.01)).astype(dtype)
    b = rng.normal(size=b_shape).astype(dtype)
    dims = (((axes[0],), (axes[1],)), ((), ()))
    fn = jax.jit(
        lambda a, b, magnitude: ia.matrix_multiplication(
            a, b, point_weights=magnitude, dimension_numbers=dims
        )
    )
    source = ia.from_endpoints(jnp.asarray(lo), jnp.asarray(hi), like=representation)
    out = fn(
        source,
        jnp.asarray(b),
        ia.get_matmul_backend(representation).prepare_point(jnp.asarray(b)) if prepared else None,
    )
    _assert_exact(out, lo, hi, b, axes, source=source)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_accumulation_regression(dtype, representation):
    """Old sign-split + 2eps padding misses this exact sum on CPU f32."""
    a = jnp.full((1, 512), 0.37, dtype)
    b = jnp.full((512, 1), 0.37, dtype)
    out = jax.jit(lambda a, b: ia.matrix_multiplication(a, b, dimension_numbers=_DIMS))(
        ia.from_point(a, like=representation), b
    )
    exact = 512 * F(float(a[0, 0])) ** 2
    assert F(float(ia.lower(out)[0, 0])) <= exact <= F(float(ia.upper(out)[0, 0]))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_plain_array_passthrough(dtype):
    rng = np.random.default_rng(42)
    a, b = jnp.asarray(rng.normal(size=(3, 8)), dtype), jnp.asarray(rng.normal(size=(8, 2)), dtype)
    fn = jax.jit(lambda a, b: ia.matrix_multiplication(a, b, dimension_numbers=_DIMS))
    expected = jax.jit(
        lambda a, b: jax.lax.dot_general(a, b, _DIMS, precision=jax.lax.Precision.HIGHEST)
    )(a, b)
    out = fn(a, b)
    assert not ia.is_interval(out)
    np.testing.assert_array_equal(out, expected)


_HIGHEST = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
_EXPLICIT = (jax.lax.Precision.HIGH, jax.lax.Precision.HIGHEST)


@pytest.mark.parametrize(
    "precision,expected",
    [
        (None, _HIGHEST),
        (jax.lax.Precision.DEFAULT, _HIGHEST),
        ((jax.lax.Precision.DEFAULT, None), _HIGHEST),
        (_EXPLICIT, _EXPLICIT),
    ],
)
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_full_precision_default(dtype, representation, prepared, precision, expected):
    """Unset or DEFAULT precision ignores a TF32 global default; explicit precision is kept."""
    a = ia.from_endpoints(jnp.ones((2, 8), dtype), jnp.full((2, 8), 2, dtype), like=representation)
    b = jnp.ones((8, 3), dtype)
    weights = ia.get_matmul_backend(representation).prepare_point(b) if prepared else None

    def contract(a, b):
        params = {"dimension_numbers": _DIMS, "precision": precision}
        point = ia.matrix_multiplication(a.lower if isinstance(a, ia.Interval) else a.midpoint, b, **params)
        return point, ia.matrix_multiplication(a, b, point_weights=weights, **params)

    with jax.default_matmul_precision("tensorfloat32"):
        eqns = jax.make_jaxpr(contract)(a, b).jaxpr.eqns
    dots = [eqn for eqn in eqns if eqn.primitive is jax.lax.dot_general_p]
    assert len(dots) == 3
    assert all(eqn.params["precision"] == expected for eqn in dots)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_native_dots_without_endpoint_stepping(dtype, representation):
    """Structural performance guard, not a validity test."""
    a = ia.from_endpoints(
        jnp.ones((2, 32), dtype), jnp.full((2, 32), 2, dtype), like=representation
    )
    b = jnp.ones((32, 4), dtype)
    fn = lambda a, b: ia.matrix_multiplication(a, b, dimension_numbers=_DIMS)
    names = [eq.primitive.name for eq in jax.make_jaxpr(fn)(a, b).jaxpr.eqns]
    assert names.count("dot_general") == 2
    assert not {"nextafter", "bitcast_convert_type", "select_n", "custom_jvp_call"}.intersection(
        names
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_prepared_matmul_contract(dtype):
    """Prepared data is not an interval and cannot cross contraction lengths."""
    from dataclasses import replace

    n = 8
    m = jnp.full((2, n), 0.37, dtype)
    r = jnp.full_like(m, 0.01)
    w = jnp.full((n, 3), -0.23, dtype)
    alpha, beta = ia.reduction_factors(n, dtype, operand_roundings=2)
    prepared = ia.MidpointRadiusMatmulOperand(m, alpha * jnp.abs(m) + beta * r, n)
    assert not ia.is_interval(prepared)
    fn = jax.jit(
        lambda a, b: ia.get_matmul_backend(MidpointRadius).prepared_matmul(
            a, b, prepared_on_left=True, dimension_numbers=_DIMS
        )
    )
    out = fn(prepared, w)
    source = MidpointRadius(m, r)
    _assert_exact(out, np.asarray(m - r), np.asarray(m + r), np.asarray(w), source=source)
    with pytest.raises(ValueError, match="contraction length"):
        fn(replace(prepared, contraction_size=n + 1), w)
    u = F(float(np.finfo(dtype).eps)) / 2
    g, h = n * u / (1 - n * u), 1 - u
    assert (1 - g) * h * h * F(float(alpha)) >= g
    assert (1 - g) * h * h * F(float(beta)) >= 1


@pytest.mark.no_required_axes
def test_endpoint_matmul_with_dot_batch_axis():
    """The packed contraction preserves the dot's batch and free axes."""
    dtype = np.float32
    lo = jnp.arange(12, dtype=dtype).reshape(2, 3, 2) * dtype(0.25) - dtype(1.5)
    hi = lo + dtype(0.5)
    w = jnp.arange(16, dtype=dtype).reshape(2, 2, 4) * dtype(0.125) - dtype(1)
    dims = (((2,), (1,)), ((0,), (0,)))
    result = jax.jit(lambda a, b: ia.matrix_multiplication(a, b, dimension_numbers=dims))(
        ia.from_endpoints(lo, hi), w
    )
    for batch in range(2):
        _assert_exact(result[batch], lo[batch], hi[batch], w[batch])


@pytest.mark.no_required_axes
def test_endpoint_matmul_rejects_mismatched_contracted_extents():
    a = jnp.ones((2, 3), jnp.float32)
    b = jnp.ones((3, 2), jnp.float32)
    dims = (((0, 1), (0, 1)), ((), ()))
    for lhs, rhs in ((ia.from_point(a), b), (a, ia.from_point(b))):
        with pytest.raises(TypeError, match="contracting dimensions to have the same shape"):
            ia.matrix_multiplication(lhs, rhs, dimension_numbers=dims)
