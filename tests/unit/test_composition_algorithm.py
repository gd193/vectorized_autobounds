"""Composition strategy and implementation configuration tests."""

import inspect
from typing import Any
from unittest.mock import Mock

import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import autobounds
from jnp_bounds import enclosure_arithmetic as ea
from jnp_bounds.enclosure_arithmetic import (
    CompositionImplementation,
    TaylorEnclosureArithmetic,
)
from jnp_bounds.types import (
    ElementwiseTaylorEnclosure,
    Interval,
    MixedIntervalPolynomial,
    TaylorEnclosure,
)


def _arithmetic(**kwargs: Any) -> TaylorEnclosureArithmetic:
    trust_region = Interval(jnp.zeros(1), jnp.ones(1))
    return TaylorEnclosureArithmetic(max_degree=2, trust_region=trust_region, **kwargs)


def test_legacy_composition_switches_are_not_public_parameters():
    assert "use_warp" not in inspect.signature(autobounds.taylor_bounds).parameters
    assert (
        "use_warp_enclosure"
        not in inspect.signature(TaylorEnclosureArithmetic).parameters
    )


def test_default_composition_implementation_is_jax():
    arithmetic = _arithmetic()
    assert arithmetic.composition_implementation == "jax"


def test_composition_implementation_is_selectable():
    for implementation in ("jax", "warp", "warp_fused"):
        arithmetic = _arithmetic(composition_implementation=implementation)
        assert arithmetic.composition_implementation == implementation


def test_unknown_composition_implementation_is_rejected():
    with pytest.raises(ValueError, match="composition_implementation"):
        _arithmetic(composition_implementation="unknown")


def test_noncallable_composition_algorithm_is_rejected():
    with pytest.raises(TypeError, match="composition_algorithm"):
        _arithmetic(composition_algorithm="not-callable")


def test_custom_composition_algorithm_is_called():
    calls: list[
        tuple[
            TaylorEnclosureArithmetic,
            ElementwiseTaylorEnclosure,
            TaylorEnclosure,
            int,
        ]
    ] = []

    def custom(
        arithmetic: TaylorEnclosureArithmetic,
        outer: ElementwiseTaylorEnclosure,
        inner: TaylorEnclosure,
        dim: int,
    ) -> MixedIntervalPolynomial:
        calls.append((arithmetic, outer, inner, dim))
        return inner

    arithmetic = _arithmetic(composition_algorithm=custom)
    empty = jnp.array([], dtype=jnp.float32)
    inner = MixedIntervalPolynomial.create(
        real_coeffs=jnp.array([0.0, 1.0], dtype=jnp.float32),
        interval_coeffs=Interval(empty, empty),
        dim=1,
    )
    result = arithmetic.compose_enclosures(inner, inner, 1)
    assert result is inner
    assert calls == [(arithmetic, inner, inner, 1)]


def _dispatch_polynomial(degree: int) -> MixedIntervalPolynomial:
    return MixedIntervalPolynomial.create(
        real_coeffs=jnp.arange(degree, dtype=jnp.float32),
        interval_coeffs=Interval(
            jnp.ones(1, dtype=jnp.float32), jnp.ones(1, dtype=jnp.float32)
        ),
        dim=1,
    )


@pytest.mark.parametrize("implementation", ["jax", "warp", "warp_fused"])
@pytest.mark.parametrize("inner_degree", [0, 1, 2])
def test_standard_composition_backend_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    implementation: CompositionImplementation,
    inner_degree: int,
) -> None:
    """The default strategy selects exactly one supported composition backend.

    Already-built outer enclosures use non-fused composition even with
    warp_fused; fusion happens earlier in get_elementwise_fun.
    """
    arithmetic = _arithmetic(composition_implementation=implementation)
    outer = _dispatch_polynomial(2)
    inner = _dispatch_polynomial(inner_degree)
    expected = _dispatch_polynomial(2)
    outputs = (
        expected.real_coeffs,
        expected.interval_coeffs.lower,
        expected.interval_coeffs.upper,
    )
    jax_compose = Mock(return_value=expected)
    group_a_kernel = Mock(return_value=outputs)
    compose_kernel = Mock(return_value=outputs)
    group_a_factory = Mock(return_value=group_a_kernel)
    compose_factory = Mock(return_value=compose_kernel)
    fused_factory = Mock(side_effect=AssertionError("unexpected fused dispatch"))
    monkeypatch.setattr(ea.ipoly, "compose_polynomials", jax_compose)
    monkeypatch.setattr(ea, "get_group_a_kernel", group_a_factory)
    monkeypatch.setattr(ea, "get_compose_kernel", compose_factory)
    monkeypatch.setattr(ea, "_get_fused_compose_kernel_cached", fused_factory)

    result = arithmetic.compose_enclosures(outer, inner, 1)

    if implementation == "jax" or inner_degree == 0:
        jax_compose.assert_called_once_with(outer, inner, 1)
        group_a_factory.assert_not_called()
        compose_factory.assert_not_called()
        assert result is expected
    else:
        jax_compose.assert_not_called()
        common = dict(
            data_shape=inner.data_shape,
            dtype=inner.dtype,
            dim=1,
            compute_dtype=inner.dtype,
        )
        if inner_degree == 1:
            group_a_factory.assert_called_once_with(outer_degree=2, **common)
            group_a_kernel.assert_called_once()
            compose_factory.assert_not_called()
        else:
            compose_factory.assert_called_once_with(max_degree=2, **common)
            compose_kernel.assert_called_once()
            group_a_factory.assert_not_called()
    fused_factory.assert_not_called()
    np.testing.assert_array_equal(result.real_coeffs, expected.real_coeffs)
    np.testing.assert_array_equal(result.interval_coeffs.lower, outputs[1])
    np.testing.assert_array_equal(result.interval_coeffs.upper, outputs[2])


@pytest.mark.parametrize("inner_degree", [1, 2])
def test_standard_composition_fused_dispatch(
    monkeypatch: pytest.MonkeyPatch, inner_degree: int
) -> None:
    """Recognized activations fuse enclosure generation with composition."""
    arithmetic = _arithmetic(composition_implementation="warp_fused")
    inner = _dispatch_polynomial(inner_degree)
    expected = _dispatch_polynomial(2)
    outputs = (
        expected.real_coeffs,
        expected.interval_coeffs.lower,
        expected.interval_coeffs.upper,
    )
    primitive = Mock(side_effect=AssertionError("unexpected unfused primitive"))
    lookup = Mock(return_value=4)
    kernel = Mock(return_value=outputs)
    factory = Mock(return_value=kernel)
    unfused = Mock(side_effect=AssertionError("unexpected unfused composition"))
    monkeypatch.setattr(ea, "_try_get_function_index", lookup)
    monkeypatch.setattr(ea, "_get_fused_compose_kernel_cached", factory)
    monkeypatch.setattr(ea.ipoly, "compose_polynomials", unfused)
    monkeypatch.setattr(ea, "get_group_a_kernel", unfused)
    monkeypatch.setattr(ea, "get_compose_kernel", unfused)

    result = arithmetic.get_elementwise_fun(primitive)(inner, None)

    lookup.assert_called_once_with(primitive)
    factory.assert_called_once_with(
        data_shape=inner.data_shape,
        dtype=inner.dtype,
        dim=1,
        inner_degree=inner_degree,
        outer_degree=2,
        function_index=4,
        compute_dtype=inner.dtype,
    )
    kernel.assert_called_once()
    primitive.assert_not_called()
    unfused.assert_not_called()
    np.testing.assert_array_equal(result.real_coeffs, expected.real_coeffs)
    np.testing.assert_array_equal(result.interval_coeffs.lower, outputs[1])
    np.testing.assert_array_equal(result.interval_coeffs.upper, outputs[2])
