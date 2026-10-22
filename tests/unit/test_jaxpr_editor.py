"""Black-box behavior tests for JAXPR replacement."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.extend as jex
import jax.numpy as jnp
import numpy as np
import pytest
from jax import core as jax_core

from jnp_bounds import jaxpr_editor

X = jnp.asarray(0.7, dtype=jnp.float32)
Y = jnp.asarray(2.0, dtype=jnp.float32)


def jaxpr_of(fn: Callable[..., Any], *args: Any) -> jex.core.Jaxpr:
    return jax.make_jaxpr(fn)(*args).jaxpr


def eval_scalar_jaxpr(jaxpr: jex.core.Jaxpr, *args: Any) -> Any:
    (out,) = jax_core.eval_jaxpr(jaxpr, (), *args)
    return out


def neg_neg(x: Any) -> Any:
    return jnp.negative(jnp.negative(x))


def add_literal(x: Any) -> Any:
    return x + 1.0


def primitive_names(jaxpr: jex.core.Jaxpr) -> list[str]:
    return [eqn.primitive.name for eqn in jaxpr.eqns]


def test_replace_single_primitive_changes_behavior() -> None:
    pattern = jaxpr_of(lambda x: jnp.sin(x), X)
    replacement = jaxpr_of(lambda x: jnp.cos(x), X)
    subject = jaxpr_of(lambda x: 2.0 * jnp.sin(x), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X)

    np.testing.assert_allclose(actual, 2.0 * jnp.cos(X), rtol=1e-6, atol=1e-6)
    assert primitive_names(rewritten).count("cos") == 1
    assert "sin" not in primitive_names(rewritten)


def test_replace_binary_primitive_preserves_input_boundary() -> None:
    pattern = jaxpr_of(lambda x, y: x + y, X, Y)
    replacement = jaxpr_of(lambda x, y: x * y, X, Y)
    subject = jaxpr_of(lambda a, b: (a + b) - 1.0, X, Y)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X, Y)

    np.testing.assert_allclose(actual, (X * Y) - 1.0, rtol=1e-6, atol=1e-6)


def test_replace_multi_op_pattern_when_contiguous() -> None:
    pattern = jaxpr_of(lambda x: jnp.exp(jnp.log(x)), X)
    # Avoid identity replacement: current replacement remapping does not create
    # alias equations for pattern input -> pattern output rewrites.
    replacement = jaxpr_of(neg_neg, X)
    subject = jaxpr_of(lambda x: 3.0 * jnp.exp(jnp.log(x)), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X)

    np.testing.assert_allclose(actual, 3.0 * X, rtol=1e-6, atol=1e-6)
    names = primitive_names(rewritten)
    assert "log" not in names
    assert "exp" not in names


def test_replace_does_not_match_interrupted_noncontiguous_ops() -> None:
    pattern = jaxpr_of(lambda x: jnp.exp(jnp.log(x)), X)
    replacement = jaxpr_of(neg_neg, X)
    subject = jaxpr_of(lambda x: jnp.exp(jnp.log(x) + 1.0), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)

    np.testing.assert_allclose(
        eval_scalar_jaxpr(rewritten, X),
        jnp.exp(jnp.log(X) + 1.0),
        rtol=1e-6,
        atol=1e-6,
    )
    assert primitive_names(rewritten) == primitive_names(subject)


def test_replace_matches_array_literal_patterns() -> None:
    """Typed-array literals (e.g. jax.nn.gelu's sqrt(1/2)) are hashable and matchable."""
    pattern = jaxpr_of(add_literal, X)
    replacement = jaxpr_of(neg_neg, X)

    rewritten = jaxpr_editor.replace(pattern, replacement, jaxpr_of(add_literal, X))
    assert primitive_names(rewritten) == ["neg", "neg"]
    other = jaxpr_of(lambda x: x + 2.0, X)
    assert primitive_names(jaxpr_editor.replace(pattern, replacement, other)) == ["add"]


def test_replace_replacement_with_internal_intermediate_uses_fresh_variables() -> None:
    pattern = jaxpr_of(lambda x: x * x, X)
    replacement = jaxpr_of(lambda x: jnp.sin(x) * jnp.sin(x), X)
    subject = jaxpr_of(lambda x: 5.0 + (x * x), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X)

    np.testing.assert_allclose(
        actual,
        5.0 + jnp.sin(X) * jnp.sin(X),
        rtol=1e-6,
        atol=1e-6,
    )
    names = primitive_names(rewritten)
    assert names.count("sin") == 2
    assert "mul" in names


def test_replace_rewrites_repeated_non_overlapping_matches() -> None:
    pattern = jaxpr_of(lambda x: jnp.sin(x), X)
    replacement = jaxpr_of(lambda x: jnp.cos(x), X)
    subject = jaxpr_of(lambda x: jnp.sin(x) + jnp.sin(x + 1.0), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X)

    np.testing.assert_allclose(
        actual,
        jnp.cos(X) + jnp.cos(X + 1.0),
        rtol=1e-6,
        atol=1e-6,
    )
    assert primitive_names(rewritten).count("cos") == 2
    assert "sin" not in primitive_names(rewritten)


def test_replace_leaves_subject_behavior_unchanged_when_pattern_absent() -> None:
    pattern = jaxpr_of(lambda x: jnp.sin(x), X)
    replacement = jaxpr_of(lambda x: jnp.cos(x), X)
    subject = jaxpr_of(lambda x: jnp.tanh(x) + 1.0, X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)

    np.testing.assert_allclose(
        eval_scalar_jaxpr(rewritten, X),
        eval_scalar_jaxpr(subject, X),
        rtol=1e-6,
        atol=1e-6,
    )
    assert primitive_names(rewritten) == primitive_names(subject)


def test_replace_rejects_input_and_output_arity_mismatches() -> None:
    pattern = jaxpr_of(lambda x: jnp.sin(x), X)
    subject = jaxpr_of(lambda x: jnp.sin(x), X)
    two_input_replacement = jaxpr_of(lambda x, y: x + y, X, Y)
    two_output_replacement = jaxpr_of(lambda x: (jnp.sin(x), jnp.cos(x)), X)

    with pytest.raises(ValueError):
        jaxpr_editor.replace(pattern, two_input_replacement, subject)
    with pytest.raises(ValueError):
        jaxpr_editor.replace(pattern, two_output_replacement, subject)


def test_replace_rejects_pattern_and_replacement_constvars() -> None:
    captured = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    arg = jnp.asarray([3.0, 4.0], dtype=jnp.float32)
    pattern_with_const = jaxpr_of(lambda x: x + captured, arg)
    replacement_with_const = jaxpr_of(lambda x: x + captured, arg)
    pattern_without_const = jaxpr_of(lambda x: jnp.sin(x), arg)
    replacement_without_const = jaxpr_of(lambda x: jnp.cos(x), arg)
    subject = jaxpr_of(lambda x: jnp.sin(x), arg)

    assert pattern_with_const.constvars
    assert replacement_with_const.constvars
    with pytest.raises(NotImplementedError):
        jaxpr_editor.replace(pattern_with_const, replacement_without_const, subject)
    with pytest.raises(NotImplementedError):
        jaxpr_editor.replace(pattern_without_const, replacement_with_const, subject)
