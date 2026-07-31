"""Direct tests for interval operator dispatch/promotion decorators."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import Interval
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


def test_binary_interval_operator_promotes_mixed_inputs_and_preserves_keywords() -> (
    None
):
    """Mixed array/interval calls promote arrays with to_interval before dispatch."""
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


def test_to_interval_is_identity_for_intervals_and_point_interval_for_arrays() -> None:
    interval = _iv([1.0], [2.0])
    promoted = ia.to_interval(_arr([3.0, 4.0]))

    assert ia.to_interval(interval) is interval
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
