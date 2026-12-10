"""Precision selection at arithmetic construction and operand planning."""

import jax
import jax.numpy as jnp
import pytest

from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.types import Interval

jax.config.update("jax_enable_x64", True)


def arithmetic(mode, dtype, backend):
    point = jnp.zeros(1, dtype=dtype)
    return TaylorEnclosureArithmetic(
        2,
        Interval(point, point),
        precision_mode=mode,
        composition_algorithm="generic",
        composition_implementation=backend,
    )


@pytest.mark.parametrize("backend", ["jax", "warp"])
@pytest.mark.parametrize(
    "mode, storage",
    [
        (None, jnp.float32),
        (None, jnp.float64),
        ("fp32", jnp.float32),
        ("fp64", jnp.float64),
    ],
)
def test_compute_dtype(backend, mode, storage):
    actual = arithmetic(mode, storage, backend)
    assert actual.compute_dtype(storage) == storage


def test_unknown_precision_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown precision_mode"):
        arithmetic("bf16", jnp.float32, "jax")


@pytest.mark.parametrize("mode, storage", [("fp32", jnp.float64), ("fp64", jnp.float32)])
def test_warp_checks_actual_operand_dtype(mode, storage):
    arithmetic_dtype = jnp.float64 if mode == "fp64" else jnp.float32
    with pytest.raises(ValueError, match="storage"):
        arithmetic(mode, arithmetic_dtype, "warp").compute_dtype(storage)
