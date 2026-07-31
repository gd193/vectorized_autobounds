# Black-box `jaxpr_editor.replace` test plan

## Goal

Add a tractable `tests/unit/test_jaxpr_editor.py` suite that exercises `jnp_bounds.jaxpr_editor.replace()` through its public API using tiny JAX functions and behavior assertions. Avoid brittle full-JAXPR string snapshots, private variable counts, or JAX internals beyond stable primitive names for narrow no-op/change checks.

## Local helpers

```python
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.extend as jex
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import jaxpr_editor


def jaxpr_of(fn: Callable[..., Any], *args: Any) -> jex.core.Jaxpr:
    return jax.make_jaxpr(fn)(*args).jaxpr


def eval_scalar_jaxpr(jaxpr: jex.core.Jaxpr, *args: Any) -> Any:
    (out,) = jax.core.eval_jaxpr(jaxpr, (), *args)
    return out


def eval_jaxpr_outputs(jaxpr: jex.core.Jaxpr, *args: Any) -> list[Any]:
    return list(jax.core.eval_jaxpr(jaxpr, (), *args))


def primitive_names(jaxpr: jex.core.Jaxpr) -> list[str]:
    return [eqn.primitive.name for eqn in jaxpr.eqns]


X = jnp.asarray(0.7, dtype=jnp.float32)
Y = jnp.asarray(2.0, dtype=jnp.float32)
```

## Proposed tests

### 1. Single primitive replacement changes behavior

```python
def test_replace_single_primitive_changes_behavior() -> None:
    pattern = jaxpr_of(lambda x: jnp.sin(x), X)
    replacement = jaxpr_of(lambda x: jnp.cos(x), X)
    subject = jaxpr_of(lambda x: 2.0 * jnp.sin(x), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X)

    np.testing.assert_allclose(actual, 2.0 * jnp.cos(X), rtol=1e-6, atol=1e-6)
    assert primitive_names(rewritten).count("cos") == 1
    assert "sin" not in primitive_names(rewritten)
```

Coverage: basic JAXPR-to-graph conversion, contiguous one-op match, replacement splicing, graph-to-JAXPR conversion.

### 2. Binary primitive replacement preserves input boundary

```python
def test_replace_binary_primitive_preserves_input_boundary() -> None:
    pattern = jaxpr_of(lambda x, y: x + y, X, Y)
    replacement = jaxpr_of(lambda x, y: x * y, X, Y)
    subject = jaxpr_of(lambda a, b: (a + b) - 1.0, X, Y)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X, Y)

    np.testing.assert_allclose(actual, (X * Y) - 1.0, rtol=1e-6, atol=1e-6)
```

Coverage: multiple invars, replacement invars remapped to matched subject variables.

### 3. Multi-op contiguous pattern is replaced

```python
def test_replace_multi_op_pattern_when_contiguous() -> None:
    pattern = jaxpr_of(lambda x: jnp.exp(jnp.log(x)), X)
    replacement = jaxpr_of(lambda x: x, X)
    subject = jaxpr_of(lambda x: 3.0 * jnp.exp(jnp.log(x)), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X)

    np.testing.assert_allclose(actual, 3.0 * X, rtol=1e-6, atol=1e-6)
    names = primitive_names(rewritten)
    assert "log" not in names
    assert "exp" not in names
```

Coverage: operation-window length greater than one, output boundary remapping.

### 4. Non-contiguous/interrupted equivalent shape is not replaced

```python
def test_replace_does_not_match_interrupted_noncontiguous_ops() -> None:
    pattern = jaxpr_of(lambda x: jnp.exp(jnp.log(x)), X)
    replacement = jaxpr_of(lambda x: x, X)
    subject = jaxpr_of(lambda x: jnp.exp(jnp.log(x) + 1.0), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)

    np.testing.assert_allclose(
        eval_scalar_jaxpr(rewritten, X),
        jnp.exp(jnp.log(X) + 1.0),
        rtol=1e-6,
        atol=1e-6,
    )
    assert primitive_names(rewritten) == primitive_names(subject)
```

Coverage: documents current contiguous sequence semantics; prevents accidental assumption of DAG isomorphism.

### 5. Literal pattern matches equal literal only

```python
def test_replace_literal_pattern_matches_equal_literal_only() -> None:
    pattern = jaxpr_of(lambda x: x + 1.0, X)
    replacement = jaxpr_of(lambda x: x - 1.0, X)
    subject_equal = jaxpr_of(lambda x: 2.0 * (x + 1.0), X)
    subject_different = jaxpr_of(lambda x: 2.0 * (x + 2.0), X)

    rewritten_equal = jaxpr_editor.replace(pattern, replacement, subject_equal)
    rewritten_different = jaxpr_editor.replace(pattern, replacement, subject_different)

    np.testing.assert_allclose(
        eval_scalar_jaxpr(rewritten_equal, X),
        2.0 * (X - 1.0),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        eval_scalar_jaxpr(rewritten_different, X),
        2.0 * (X + 2.0),
        rtol=1e-6,
        atol=1e-6,
    )
```

Coverage: `_can_bind` literal equality semantics through public API.

### 6. Replacement with internal intermediate uses fresh variables

```python
def test_replace_replacement_with_internal_intermediate_uses_fresh_variables() -> None:
    pattern = jaxpr_of(lambda x: x * x, X)
    replacement = jaxpr_of(lambda x: (x + 1.0) * (x + 1.0), X)
    subject = jaxpr_of(lambda x: 5.0 + (x * x), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X)

    np.testing.assert_allclose(actual, 5.0 + (X + 1.0) * (X + 1.0), rtol=1e-6, atol=1e-6)
    names = primitive_names(rewritten)
    assert names.count("add") >= 2  # surrounding add plus replacement internal add
    assert "mul" in names
```

Coverage: replacement graph offset/freshening and internal variable preservation.

### 7. Repeated non-overlapping matches are replaced greedily

```python
def test_replace_rewrites_repeated_non_overlapping_matches() -> None:
    pattern = jaxpr_of(lambda x: jnp.sin(x), X)
    replacement = jaxpr_of(lambda x: jnp.cos(x), X)
    subject = jaxpr_of(lambda x: jnp.sin(x) + jnp.sin(x + 1.0), X)

    rewritten = jaxpr_editor.replace(pattern, replacement, subject)
    actual = eval_scalar_jaxpr(rewritten, X)

    np.testing.assert_allclose(actual, jnp.cos(X) + jnp.cos(X + 1.0), rtol=1e-6, atol=1e-6)
    assert primitive_names(rewritten).count("cos") == 2
    assert "sin" not in primitive_names(rewritten)
```

Coverage: left-to-right global replacement over all matching windows, not just first match.

### 8. No-op when pattern absent

```python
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
```

Coverage: no-match preservation without relying on full JAXPR textual equality.

### 9. Input arity mismatch is rejected

```python
def test_replace_rejects_input_arity_mismatch() -> None:
    pattern = jaxpr_of(lambda x: jnp.sin(x), X)
    replacement = jaxpr_of(lambda x, y: x + y, X, Y)
    subject = jaxpr_of(lambda x: jnp.sin(x), X)

    with pytest.raises(ValueError, match="same number of inputs"):
        jaxpr_editor.replace(pattern, replacement, subject)
```

Coverage: public validation before graph conversion.

### 10. Output arity mismatch is rejected

```python
def test_replace_rejects_output_arity_mismatch() -> None:
    pattern = jaxpr_of(lambda x: jnp.sin(x), X)
    replacement = jaxpr_of(lambda x: (jnp.sin(x), jnp.cos(x)), X)
    subject = jaxpr_of(lambda x: jnp.sin(x), X)

    with pytest.raises(ValueError, match="same number of outputs"):
        jaxpr_editor.replace(pattern, replacement, subject)
```

Coverage: output arity validation. If the exact message differs, drop `match=` rather than weakening the exception type.

### 11. Pattern constvars are rejected

```python
def test_replace_rejects_pattern_constvars() -> None:
    captured = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    arg = jnp.asarray([3.0, 4.0], dtype=jnp.float32)

    pattern = jaxpr_of(lambda x: x + captured, arg)
    replacement = jaxpr_of(lambda x: x, arg)
    subject = jaxpr_of(lambda x: x + captured, arg)

    assert pattern.constvars
    with pytest.raises(NotImplementedError, match="constvars"):
        jaxpr_editor.replace(pattern, replacement, subject)
```

Coverage: unsupported constvars in pattern.

### 12. Replacement constvars are rejected

```python
def test_replace_rejects_replacement_constvars() -> None:
    captured = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    arg = jnp.asarray([3.0, 4.0], dtype=jnp.float32)

    pattern = jaxpr_of(lambda x: x, arg)
    replacement = jaxpr_of(lambda x: x + captured, arg)
    subject = jaxpr_of(lambda x: x, arg)

    assert replacement.constvars
    with pytest.raises(NotImplementedError, match="constvars"):
        jaxpr_editor.replace(pattern, replacement, subject)
```

Coverage: unsupported constvars in replacement.

## Optional production smoke test

Keep this out of `test_jaxpr_editor.py` unless desired as a follow-up. If added, place in `tests/unit/test_autobounds_jaxpr_rewrite.py` or append to `tests/unit/test_intermediate_enclosures.py`.

```python
def test_rewrite_jaxpr_replaces_registered_softplus_with_autobound_primitive() -> None:
    from jnp_bounds import autobounds

    x = jnp.asarray([0.25, -0.5], dtype=jnp.float32)
    original = jax.make_jaxpr(lambda u: jax.nn.softplus(u))(x).jaxpr
    rewritten = autobounds._rewrite_jaxpr(original)

    names = primitive_names(rewritten)
    assert any("softplus" in name and "autobound" in name for name in names)
```

This should remain a smoke test only. Do not snapshot full JAXPRs because JAX decompositions and primitive params are version-sensitive.

## Implementation order

1. Add helpers and tests 1, 2, 8, 9, 10 first.
2. Add contiguity/literal/internal-intermediate tests 3–6.
3. Add constvar rejection tests 11–12 after verifying captured arrays actually produce `constvars` under the active JAX version.
4. Optionally add the production rewrite smoke test if the primitive name is stable enough in this repo.

## Notes and pitfalls

- Use scalar or small vector `jnp.float32` values to avoid dtype-config noise.
- Evaluate rewritten JAXPRs with `jax.core.eval_jaxpr(rewritten, (), *args)`.
- Prefer `np.testing.assert_allclose` for behavior checks.
- Primitive-name checks are acceptable as secondary assertions, but behavior should be the main oracle.
- Do not test empty patterns; current pure graph replacement has an infinite-loop risk for empty pattern windows.
- Do not assert exact `primitive_names` for functions JAX may lower differently across versions, except for simple primitives like `sin`, `cos`, `add`, `mul`, `log`, and `exp`.
