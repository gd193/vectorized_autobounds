"""Exact Jaxpr matching without reconstructing equations or dropping metadata."""

from collections.abc import Mapping
from typing import Any

import jax
import jax.extend as jex
import numpy as np

from jnp_bounds.utils import graph_editor


def _match_avals(a0, a1, ignore_shape=False):
    return (
        type(a0) is type(a1)
        and a0.dtype == a1.dtype
        and a0.weak_type == a1.weak_type
        and (ignore_shape or a0.shape == a1.shape)
    )


def _equiv(v0: Any, v1: Any, *, ignore_shape=False) -> bool:
    if isinstance(v0, jax.core.Tracer) or isinstance(v1, jax.core.Tracer):
        return False
    if isinstance(v0, jex.core.ClosedJaxpr):
        return (
            isinstance(v1, jex.core.ClosedJaxpr)
            and len(v0.consts) == len(v1.consts)
            and all(_equiv(a, b) for a, b in zip(v0.consts, v1.consts, strict=True))
            and _same_jaxpr_up_to_variable_renaming(v0.jaxpr, v1.jaxpr, ignore_shape)
        )
    if isinstance(v0, jex.core.Jaxpr):
        return isinstance(v1, jex.core.Jaxpr) and _same_jaxpr_up_to_variable_renaming(
            v0, v1, ignore_shape
        )
    if isinstance(v0, Mapping):
        return (
            isinstance(v1, Mapping)
            and v0.keys() == v1.keys()
            and all(_equiv(v0[k], v1[k], ignore_shape=ignore_shape) for k in v0)
        )
    if isinstance(v0, (tuple, list)):
        return (
            type(v0) is type(v1)
            and len(v0) == len(v1)
            and all(_equiv(a, b, ignore_shape=ignore_shape) for a, b in zip(v0, v1, strict=True))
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
        except (TypeError, ValueError):
            return False
    try:
        return type(v0) is type(v1) and bool(v0 == v1)
    except (TypeError, ValueError):
        return False


def _jaxpr_eqn_params_equiv(e0, e1, *, ignore_shape=False) -> bool:
    p0, p1 = e0.params, e1.params
    if e0.primitive is e1.primitive is jex.core.primitives.jit_p:
        # Only jit's top-level name is diagnostic. Nested mappings and other
        # primitives may use the same key to select mathematical semantics.
        p0 = {k: v for k, v in p0.items() if k != "name"}
        p1 = {k: v for k, v in p1.items() if k != "name"}
    return _equiv(p0, p1, ignore_shape=ignore_shape)


class _EqnData:
    __hash__ = None

    def __init__(self, eqn):
        self.eqn = eqn

    def __eq__(self, other):
        return (
            isinstance(other, _EqnData)
            and self.eqn.primitive is other.eqn.primitive
            and self.eqn.effects == other.eqn.effects
            and _jaxpr_eqn_params_equiv(self.eqn, other.eqn)
        )


def match_equations(pattern, subject):
    """Return an injective Var mapping for an exact contiguous equation match."""

    def atom_key(atom):
        if isinstance(atom, jex.core.Literal):
            value = np.asarray(atom.val)
            return (True, value.dtype.str, value.shape, value.tobytes(), atom.aval.weak_type)
        return (False, id(atom))

    atoms = {}

    def operation(eqn):
        for atom in (*eqn.invars, *eqn.outvars):
            atoms[atom_key(atom)] = atom
        return graph_editor.Operation(
            _EqnData(eqn), tuple(map(atom_key, eqn.invars)), tuple(map(atom_key, eqn.outvars))
        )

    p, s = tuple(map(operation, pattern)), tuple(map(operation, subject))

    def can_bind(u, v):
        a, b = atoms[u], atoms[v]
        if not _match_avals(a.aval, b.aval):
            return False
        if isinstance(a, jex.core.Literal):
            return isinstance(b, jex.core.Literal) and _equiv(a.val, b.val)
        return type(a) is type(b)

    mapping = graph_editor.match(p, s, can_bind)
    if mapping is None:
        return None
    return {atoms[u]: atoms[v] for u, v in mapping.items() if not u[0]}


def _same_jaxpr_up_to_variable_renaming(j0, j1, ignore_shape=False) -> bool:
    if (
        j0.effects != j1.effects
        or len(j0.eqns) != len(j1.eqns)
        or len(j0.constvars) != len(j1.constvars)
        or len(j0.invars) != len(j1.invars)
        or len(j0.outvars) != len(j1.outvars)
    ):
        return False
    mapping, reverse = {}, {}

    def check(a, b):
        if not _match_avals(a.aval, b.aval, ignore_shape):
            return False
        if isinstance(a, jex.core.Literal):
            return isinstance(b, jex.core.Literal) and _equiv(a.val, b.val)
        if type(a) is not type(b):
            return False
        if a in mapping:
            return mapping[a] == b
        if b in reverse:
            return False
        mapping[a], reverse[b] = b, a
        return True

    for aa, bb in ((j0.constvars, j1.constvars), (j0.invars, j1.invars)):
        if not all(check(a, b) for a, b in zip(aa, bb, strict=True)):
            return False
    for e0, e1 in zip(j0.eqns, j1.eqns, strict=True):
        if (
            e0.primitive is not e1.primitive
            or e0.effects != e1.effects
            or not _jaxpr_eqn_params_equiv(e0, e1, ignore_shape=ignore_shape)
            or len(e0.invars) != len(e1.invars)
            or len(e0.outvars) != len(e1.outvars)
            or not all(
                check(a, b)
                for a, b in zip((*e0.invars, *e0.outvars), (*e1.invars, *e1.outvars), strict=True)
            )
        ):
            return False
    return all(check(a, b) for a, b in zip(j0.outvars, j1.outvars, strict=True))
