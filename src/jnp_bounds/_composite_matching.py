"""Exact composite recognition for tracing, retaining original Jaxpr metadata."""

from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.extend as jex
import numpy as np


def _match_avals(a0: Any, a1: Any) -> bool:
    return (
        type(a0) is type(a1)
        and a0.dtype == a1.dtype
        and a0.weak_type == a1.weak_type
        and a0.shape == a1.shape
    )


def equivalent(v0: Any, v1: Any) -> bool:
    if isinstance(v0, jax.core.Tracer) or isinstance(v1, jax.core.Tracer):
        return False
    if isinstance(v0, jex.core.ClosedJaxpr):
        return (
            isinstance(v1, jex.core.ClosedJaxpr)
            and len(v0.consts) == len(v1.consts)
            and all(equivalent(a, b) for a, b in zip(v0.consts, v1.consts, strict=True))
            and _same_jaxpr(v0.jaxpr, v1.jaxpr)
        )
    if isinstance(v0, jex.core.Jaxpr):
        return isinstance(v1, jex.core.Jaxpr) and _same_jaxpr(v0, v1)
    if isinstance(v0, Mapping):
        return (
            isinstance(v1, Mapping)
            and v0.keys() == v1.keys()
            and all(equivalent(v0[k], v1[k]) for k in v0)
        )
    if isinstance(v0, (tuple, list)):
        return (
            type(v0) is type(v1)
            and len(v0) == len(v1)
            and all(equivalent(a, b) for a, b in zip(v0, v1, strict=True))
        )
    if v0 is v1:
        return True
    if callable(v0) or callable(v1):
        # Unknown derivative thunks and Python functions have no structural contract.
        return False
    if (
        hasattr(v0, "dtype")
        or hasattr(v1, "dtype")
        or isinstance(v0, (float, complex))
        or isinstance(v1, (float, complex))
    ):
        try:
            a, b = np.asarray(v0), np.asarray(v1)
            return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        except TypeError, ValueError:
            return False
    try:
        return type(v0) is type(v1) and bool(v0 == v1)
    except TypeError, ValueError:
        return False


def _params_equivalent(e0: jex.core.JaxprEqn, e1: jex.core.JaxprEqn) -> bool:
    p0, p1 = e0.params, e1.params
    if e0.primitive is e1.primitive is jex.core.primitives.jit_p:
        # Only jit's top-level name is diagnostic. Nested mappings and other
        # primitives may use the same key to select mathematical semantics.
        p0 = {k: v for k, v in p0.items() if k != "name"}
        p1 = {k: v for k, v in p1.items() if k != "name"}
    return equivalent(p0, p1)


def _bind_atom(
    a: jex.core.Var | jex.core.Literal,
    b: jex.core.Var | jex.core.Literal,
    mapping: dict[jex.core.Var, jex.core.Var],
    reverse: dict[jex.core.Var, jex.core.Var],
) -> bool:
    if not _match_avals(a.aval, b.aval):
        return False
    if isinstance(a, jex.core.Literal):
        return isinstance(b, jex.core.Literal) and equivalent(a.val, b.val)
    if type(a) is not type(b) or not isinstance(b, jex.core.Var):
        return False
    if a in mapping:
        return mapping[a] == b
    if b in reverse:
        return False
    mapping[a], reverse[b] = b, a
    return True


def _match_equations(
    pattern: Sequence[jex.core.JaxprEqn],
    subject: Sequence[jex.core.JaxprEqn],
    mapping: dict[jex.core.Var, jex.core.Var],
    reverse: dict[jex.core.Var, jex.core.Var],
) -> bool:
    if len(pattern) != len(subject):
        return False
    for e0, e1 in zip(pattern, subject, strict=True):
        if (
            e0.primitive is not e1.primitive
            or e0.effects != e1.effects
            or not _params_equivalent(e0, e1)
            or len(e0.invars) != len(e1.invars)
            or len(e0.outvars) != len(e1.outvars)
            or not all(
                _bind_atom(a, b, mapping, reverse)
                for a, b in zip((*e0.invars, *e0.outvars), (*e1.invars, *e1.outvars), strict=True)
            )
        ):
            return False
    return True


def match_equations(
    pattern: Sequence[jex.core.JaxprEqn], subject: Sequence[jex.core.JaxprEqn]
) -> dict[jex.core.Var, jex.core.Var] | None:
    """Return an injective Var mapping for an exact contiguous composite span."""
    mapping, reverse = {}, {}
    return mapping if _match_equations(pattern, subject, mapping, reverse) else None


def _same_jaxpr(j0: jex.core.Jaxpr, j1: jex.core.Jaxpr) -> bool:
    if (
        j0.effects != j1.effects
        or len(j0.constvars) != len(j1.constvars)
        or len(j0.invars) != len(j1.invars)
        or len(j0.outvars) != len(j1.outvars)
    ):
        return False
    mapping, reverse = {}, {}
    for aa, bb in ((j0.constvars, j1.constvars), (j0.invars, j1.invars)):
        if not all(_bind_atom(a, b, mapping, reverse) for a, b in zip(aa, bb, strict=True)):
            return False
    return _match_equations(j0.eqns, j1.eqns, mapping, reverse) and all(
        _bind_atom(a, b, mapping, reverse) for a, b in zip(j0.outvars, j1.outvars, strict=True)
    )
