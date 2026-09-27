"""Direct tests for interval operator dispatch/promotion decorators."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval, IntervalRep, MixedIntervalPolynomial
from tests._helpers import assert_close


def _arr(x: Any) -> jnp.ndarray:
    return jnp.asarray(x, dtype=jnp.float32)


def _iv(lo: Any, hi: Any) -> Interval:
    return Interval(_arr(lo), _arr(hi))


def test_unary_interval_operator_dispatches_arrays_to_raw_unary_op() -> None:
    """Plain arrays bypass the interval implementation of a decorated op."""
    calls = {"raw": 0, "interval": 0}

    def raw_op(x: jnp.ndarray) -> jnp.ndarray:
        calls["raw"] += 1
        return x + 10.0

    @ia.unary_interval_operator(raw_op)  # type: ignore[untyped-decorator]
    def interval_op(x: Any) -> Any:
        calls["interval"] += 1
        return Interval(x.lower + 1.0, x.upper + 1.0)

    result = interval_op(_arr([1.0, 2.0]))

    assert_close(result, np.asarray([11.0, 12.0], dtype=np.float32), n_ulp=1)
    assert calls == {"raw": 1, "interval": 0}


def test_unary_interval_operator_dispatches_intervals_to_wrapped_function() -> None:
    """Interval inputs route to the wrapped interval implementation."""
    calls = {"raw": 0, "interval": 0}

    def raw_op(x: jnp.ndarray) -> jnp.ndarray:
        calls["raw"] += 1
        return x + 10.0

    @ia.unary_interval_operator(raw_op)  # type: ignore[untyped-decorator]
    def interval_op(x: Any) -> Any:
        calls["interval"] += 1
        return Interval(x.lower + 1.0, x.upper + 2.0)

    result: Any = interval_op(_iv([1.0], [3.0]))

    assert isinstance(result, Interval)
    assert_close(result.lower, np.asarray([2.0], dtype=np.float32), n_ulp=1)
    assert_close(result.upper, np.asarray([5.0], dtype=np.float32), n_ulp=1)
    assert calls == {"raw": 0, "interval": 1}


def test_binary_interval_operator_dispatches_two_arrays_to_raw_binary_op() -> None:
    """Two non-interval operands bypass interval promotion."""
    calls = {"raw": 0, "interval": 0}

    def raw_op(a: jnp.ndarray, b: jnp.ndarray, *, scale: float = 1.0) -> jnp.ndarray:
        calls["raw"] += 1
        return scale * (a - b)

    @ia.binary_interval_operator(raw_op)  # type: ignore[untyped-decorator]
    def interval_op(a: Any, b: Any, *, scale: float = 1.0) -> Any:
        calls["interval"] += 1
        return Interval(scale * (a.lower - b.upper), scale * (a.upper - b.lower))

    result = interval_op(_arr([5.0, 7.0]), 2.0, scale=3.0)

    assert_close(result, np.asarray([9.0, 15.0], dtype=np.float32), n_ulp=1)
    assert calls == {"raw": 1, "interval": 0}


def test_binary_interval_operator_promotes_mixed_inputs_and_preserves_keywords() -> None:
    """Mixed array/interval calls promote arrays with from_point before dispatch."""
    seen: dict[str, Any] = {}

    def raw_op(a: jnp.ndarray, b: jnp.ndarray, *, offset: float = 0.0) -> jnp.ndarray:
        raise AssertionError("raw op should not run for mixed interval inputs")

    @ia.binary_interval_operator(raw_op)  # type: ignore[untyped-decorator]
    def interval_op(a: Any, b: Any, *, offset: float = 0.0) -> Any:
        seen["a_is_interval"] = isinstance(a, Interval)
        seen["b_is_interval"] = isinstance(b, Interval)
        seen["offset"] = offset
        return Interval(a.lower + b.lower + offset, a.upper + b.upper + offset)

    result: Any = interval_op(
        _arr([1.0, 2.0]),
        _iv([10.0, 20.0], [30.0, 40.0]),
        offset=5.0,
    )

    assert seen == {"a_is_interval": True, "b_is_interval": True, "offset": 5.0}
    assert isinstance(result, Interval)
    assert_close(result.lower, np.asarray([16.0, 27.0], dtype=np.float32), n_ulp=1)
    assert_close(result.upper, np.asarray([36.0, 47.0], dtype=np.float32), n_ulp=1)


def test_from_point_is_identity_for_intervals_and_point_interval_for_arrays() -> None:
    interval = _iv([1.0], [2.0])
    assert ia.validate(ia.from_point(2.0)).shape == ()
    promoted = ia.from_point(_arr([3.0, 4.0]))

    assert ia.from_point(interval) is interval
    assert isinstance(promoted, Interval)
    assert_close(
        promoted.lower,
        np.asarray([3.0, 4.0], dtype=np.float32),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        promoted.upper,
        np.asarray([3.0, 4.0], dtype=np.float32),
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@jax.tree_util.register_pytree_node_class
class _ReflectedInterval:
    """Test representation [-right, -left] with ordinary aligned array leaves."""

    def __init__(self, left, right):
        self.left, self.right = left, right

    @property
    def shape(self):
        return self.left.shape

    @property
    def dtype(self):
        return self.left.dtype

    @property
    def ndim(self):
        return self.left.ndim

    def __getitem__(self, index):
        return type(self)(self.left[index], self.right[index])

    def tree_flatten(self):
        return (self.left, self.right), None

    @classmethod
    def tree_unflatten(cls, metadata, children):
        return cls(*children)


class _ReflectedBackend:
    @staticmethod
    def from_endpoints(lower, upper):
        return _ReflectedInterval(-upper, -lower)

    @staticmethod
    def from_point(x):
        return _ReflectedBackend.from_endpoints(x, x)

    @staticmethod
    def endpoints(a):
        return -a.right, -a.left

    @staticmethod
    def map_structure(fn, *intervals):
        return jax.tree.map(fn, *intervals)

    @staticmethod
    def subtract(a, b):
        # Reuse audited endpoint arithmetic for this test backend's setup.
        def as_endpoints(x):
            return Interval(*ia.endpoints(x))

        result = ia.subtract(as_endpoints(a), as_endpoints(b))
        return _ReflectedBackend.from_endpoints(*ia.endpoints(result))

    @staticmethod
    def negative(a):
        # Native implementation: dispatch must not extract endpoints.
        return _ReflectedInterval(-a.right, -a.left)


ia.register_interval_backend(_ReflectedInterval, _ReflectedBackend())


def test_storage_independent_protocol_and_structural_operations():
    lower = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
    reference = _ReflectedBackend.from_endpoints(lower, lower + 1)
    assert isinstance(reference, IntervalRep)
    assert not hasattr(reference, "lower")
    assert reference.shape == (2, 3, 4)  # Every leaf follows [C, B, H].
    assert reference.dtype == jnp.float32
    point = ia.from_point(lower, like=reference)
    assert isinstance(point, _ReflectedInterval)
    assert ia.from_point(point, like=reference) is point
    joined = jax.jit(lambda x: ia.concatenate((x[:1], x[1:])))(reference)
    np.testing.assert_array_equal(joined.left, reference.left)
    np.testing.assert_array_equal(joined.right, reference.right)
    stacked = ia.stack((reference, point), axis=1)
    assert stacked.shape == (2, 2, 3, 4)
    np.testing.assert_array_equal(ia.lower(stacked)[:, 0], lower)
    np.testing.assert_array_equal(ia.upper(stacked)[:, 1], lower)

    from jnp_bounds.enclosure_arithmetic import map_over_enclosure

    poly = MixedIntervalPolynomial.create(lower[:1], reference, dim=1)
    mapped = jax.jit(lambda p: map_over_enclosure(p, jnp.transpose))(poly)
    assert isinstance(mapped.interval_coeffs, _ReflectedInterval)
    np.testing.assert_array_equal(ia.lower(mapped.interval_coeffs), lower.transpose(0, 2, 1))
    negated = map_over_enclosure(poly, jnp.negative, interval_fun=ia.negative)
    np.testing.assert_array_equal(ia.lower(negated.interval_coeffs), -(lower + 1))
    np.testing.assert_array_equal(ia.upper(negated.interval_coeffs), -lower)


def test_native_dispatch_under_jit_vmap_and_jvp(monkeypatch):
    x = _ReflectedBackend.from_endpoints(_arr([-2, 1]), _arr([3, 4]))

    def forbidden(*args):
        raise AssertionError("Native arithmetic must not extract endpoints")

    monkeypatch.setattr(_ReflectedBackend, "endpoints", staticmethod(forbidden))
    actual = jax.jit(jax.vmap(ia.negative))(x)
    np.testing.assert_array_equal(actual.left, -x.right)
    np.testing.assert_array_equal(actual.right, -x.left)
    tangent = _ReflectedInterval(jnp.ones_like(x.left), jnp.ones_like(x.right))
    _, derivative = jax.jvp(ia.negative, (x,), (tangent,))
    np.testing.assert_array_equal(derivative.left, -np.ones_like(x.left))
    np.testing.assert_array_equal(derivative.right, -np.ones_like(x.right))
    direct = jax.make_jaxpr(_ReflectedBackend.negative)(x)
    dispatched = jax.make_jaxpr(ia.negative)(x)
    assert str(direct) == str(dispatched)


def test_missing_backend_operations_and_mixed_storage_are_explicit_errors():
    x = _ReflectedBackend.from_point(_arr([1]))
    with pytest.raises(NotImplementedError, match="add"):
        ia.add(x, _arr([2]))
    with pytest.raises(TypeError, match="Mixed interval representations"):
        ia.add(x, _iv([1], [2]))
    with pytest.raises(ValueError, match="already registered"):
        ia.register_interval_backend(_ReflectedInterval, _ReflectedBackend())
    # Endpoint conversion is deliberate, not an automatic arithmetic fallback.
    converted = ia.from_endpoints(*ia.endpoints(x))
    assert isinstance(converted, Interval)
    np.testing.assert_array_equal(converted.lower, _arr([1]))


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    "case", ["left_literal", "right_literal", "parameter", "captured", "constant"]
)
def test_bound_walk_constants_preserve_active_representation(batched, case):
    from jnp_bounds.autobounds import taylor_bounds

    captured = _arr([2])
    functions = {
        "left_literal": lambda p, x: 2 * x,
        "right_literal": lambda p, x: x * 2,
        "parameter": lambda p, x: p * x,
        "captured": lambda p, x: captured * x,
        "constant": lambda p, x: jnp.asarray([2], dtype=x.dtype),
    }
    center = jnp.zeros((3, 1) if batched else (1,), dtype=jnp.float32)
    region = _ReflectedBackend.from_endpoints(center - 1, center + 1)
    run = jax.jit(taylor_bounds(functions[case], 1, batched=batched))
    result = run(captured, center, x_trust_region=region)
    poly = result.polynomial_enclosure
    assert isinstance(poly.interval_coeffs, _ReflectedInterval)
    np.testing.assert_array_equal(poly.real_coeffs[0], 2 if case == "constant" else 0)
