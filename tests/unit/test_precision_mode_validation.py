"""Precision selection at arithmetic construction and operand planning."""

import jax
import jax.numpy as jnp
import pytest

from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.types import Interval

jax.config.update("jax_enable_x64", True)


def arithmetic(mode, dtype):
    point = jnp.zeros(1, dtype=dtype)
    return TaylorEnclosureArithmetic(
        2,
        Interval(point, point),
        precision_mode=mode,
        composition_algorithm="generic",
    )


@pytest.mark.parametrize(
    "mode, storage",
    [
        (None, jnp.float32),
        (None, jnp.float64),
        ("fp32", jnp.float32),
        ("fp64", jnp.float64),
    ],
)
def test_validate_storage_dtype(mode, storage):
    actual = arithmetic(mode, storage)
    actual.validate_storage_dtype(storage)


def test_unknown_precision_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown precision_mode"):
        arithmetic("bf16", jnp.float32)


@pytest.mark.parametrize("mode, storage", [("fp32", jnp.float64), ("fp64", jnp.float32)])
def test_precision_mode_checks_actual_operand_dtype(mode, storage):
    arithmetic_dtype = jnp.float64 if mode == "fp64" else jnp.float32
    with pytest.raises(ValueError, match="storage"):
        arithmetic(mode, arithmetic_dtype).validate_storage_dtype(storage)
