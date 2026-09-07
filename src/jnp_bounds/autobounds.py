# Copyright 2023 The autobound Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Code for computing Taylor enclosures in JAX."""

import dataclasses
import inspect
from collections.abc import Callable
from typing import Any

import jax
import jax.extend as jex
import jax.numpy as jnp
from jax import tree_util

from jnp_bounds import (
    enclosure_arithmetic,
    intermediate_enclosures,
    interval_arithmetic,
    jaxpr_editor,
)

# from vectorized_autobounds import polynomials_jnp as polynomials
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import (
    DtypePolicy,
    IntermediateEnclosure,
    Interval,
    IntervalInput,
    MixedIntervalPolynomial,
    TaylorEnclosure,
    jax_NDArray,
)
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache


@dataclasses.dataclass
class TaylorBounds:
    """Upper and lower bounds on a function, valid over a trust region."""

    x0: jnp.ndarray
    # x_trust_region: Interval
    polynomial_enclosure: TaylorEnclosure

    def __call__(self, x: jnp.ndarray) -> IntervalInput:
        # Your call to the function, which is now part of the object
        return ipoly.eval(self.polynomial_enclosure, x - self.x0)

    # --- PyTree Protocol Implementation ---
    def tree_flatten(self):
        """Flattens the object into a list of children and auxiliary data."""
        # Children are the dynamic parts (JAX arrays)
        # children = (self.x0, self.x_trust_region, self.polynomial_enclosure)
        children = (self.x0, self.polynomial_enclosure)
        aux_data = None
        return children, aux_data

    @classmethod
    def tree_unflatten(
        cls, aux_data: None, children: tuple[jax_NDArray, TaylorEnclosure]
    ):
        """Reconstructs the object from auxiliary data and children."""
        x0, polynomial_enclosure = children

        # return cls(x0, x_trust_region, polynomial_enclosure)
        return cls(x0, polynomial_enclosure)


# Register the class with JAX's PyTree utility
tree_util.register_pytree_node_class(TaylorBounds)


def taylor_bounds(
    f: Callable[..., Any],
    max_degree: int,
    propagate_trust_regions: bool = False,
    precision_mode: str | None = None,
    trace_hook: Callable[..., None] | None = None,
    composition_algorithm: enclosure_arithmetic.CompositionAlgorithm | None = None,
    composition_implementation: enclosure_arithmetic.CompositionImplementation
    | None = None,
) -> Callable[..., TaylorBounds]:
    """Returns version of f that returns a TaylorBounds object.

    Args:
      f: function whose **last positional argument** is the bounded input ``x``.
        Earlier positional arguments (e.g. ``params``) are treated as runtime
        constants of the bound walk — they are passed through to the returned
        ``bound_fn`` and become invars of the traced jaxpr, so the same
        ``bound_fn`` works for any param value at the same shape without
        retracing or XLA recompile. Either signature works:

          ``f(x)``                 → ``bound_fn(x0, x_trust_region=...)``
          ``f(params, x)``         → ``bound_fn(params, x0, x_trust_region=...)``
          ``f(p1, p2, ..., x)``    → ``bound_fn(p1, ..., x0, x_trust_region=...)``

        ``params`` may be any pytree; it is flattened to leaves before being
        handed to the bound walk.
      max_degree: the maximum degree TaylorEnclosure for the returned function
      propagate_trust_regions: if True, trust regions are propagated through the
        Jaxpr, rather than being computed from higher-degree enclosures.  This
        results in tighter bounds at the cost of additional memory.
      precision_mode: only meaningful for Warp implementations. One of:

        * ``None`` (default): compute_dtype matches storage dtype — current
          behaviour. Works for fp32 or fp64 input.
        * ``"fp32"``: storage = fp32, compute = fp32. Errors on fp64 input.
        * ``"mixed"``: storage = fp32, compute = fp64 — strictly tighter
          bounds than ``"fp32"`` at ~30–50% kernel cost on consumer GPUs.
          Errors on fp64 input (use ``"fp64"`` for fp64-everywhere).
        * ``"fp64"``: storage = fp64, compute = fp64. Errors on fp32 input.

        ``ValueError`` is raised on mode/dtype mismatches — no silent
        demotion.
      trace_hook: optional diagnostic callback invoked once per jaxpr eqn as
        ``hook(eqn, invar_intermediates, outvar_intermediates, trust_region)``.
        Fires at trace time, so values are concrete only under an eager call.
        ``None`` (default) adds no work to the walk.
      composition_algorithm: mathematical composition strategy. Defaults to
        the existing polynomial-composition algorithm.
      composition_implementation: implementation of the standard algorithm:
        ``"jax"``, ``"warp"``, or ``"warp_fused"``.

    Returns:
      A function ``bound_fn`` whose positional args mirror those of ``f``
      (last is ``x0``), plus ``x_trust_region`` / ``trust_region_size``
      keywords. Returns a ``TaylorBounds`` such that
      ``f(*params, x) in bound(x - x0)`` for all ``x`` in the trust region.

    Note on numerical equivalence:
      With params closed-over (``f(x)``), JAX const-folds matmuls against
      them. With params lifted (``f(p, x)``), matmuls happen at runtime —
      on Ampere+/Blackwell GPUs JAX defaults to TF32 for fp32 dot_general,
      which differs from the const-folded fp32 path by ~1e-3 relative.
      For bit-equivalent bounds, set
      ``jax.config.update('jax_default_matmul_precision', 'highest')``
      or use ``precision_mode='mixed'`` (storage fp32, compute fp64).
    """
    if max_degree < 0:
        raise ValueError(max_degree)
    if max_degree == 0 and propagate_trust_regions:
        raise ValueError((max_degree, propagate_trust_regions))

    # Count how many positional params ``f`` declares; all but the last are
    # runtime constants (``params``) of the bound walk. ``n_f_param_args=0``
    # means the legacy single-arg ``f(x)`` case — bound_fn keeps the
    # original ``(x0, x_trust_region, trust_region_size)`` calling
    # convention. With ``f(params, x)``, bound_fn becomes
    # ``(params, x0, x_trust_region=, trust_region_size=)``.
    try:
        _sig = inspect.signature(f)
        _n_f_pos = sum(
            1
            for p in _sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        )
        n_f_param_args = max(0, _n_f_pos - 1)
    except (ValueError, TypeError):
        n_f_param_args = 0  # safe fallback for builtins / C funcs

    def bound_fun(
        *pos_args: Any,
        x_trust_region: Interval | None = None,
        trust_region_size: jnp.ndarray | None = None,
    ) -> TaylorBounds:
        """Computes Taylor bounds on f around x0 over the given trust region.

        Positional layout: ``(params..., x0[, x_trust_region[, trust_region_size]])``.
        For legacy ``f(x)``, ``params...`` is empty so ``bound_fn(x0, x_tr, ts)``
        is unchanged.
        """
        if len(pos_args) < n_f_param_args + 1:
            raise ValueError(
                f"bound_fn expected at least {n_f_param_args + 1} positional args "
                f"({n_f_param_args} param(s) + x0), got {len(pos_args)}"
            )
        f_param_args = pos_args[:n_f_param_args]
        x0 = pos_args[n_f_param_args]
        # Allow trust_region kwargs to also be passed positionally for
        # backwards compat (legacy `bound_fn(x0, x_tr, ts)` calls).
        extras = pos_args[n_f_param_args + 1 :]
        if len(extras) >= 1 and x_trust_region is None:
            x_trust_region = extras[0]
        if len(extras) >= 2 and trust_region_size is None:
            trust_region_size = extras[1]
        if len(extras) > 2:
            raise ValueError(f"too many positional args: {len(pos_args)}")

        if trust_region_size is not None and x_trust_region is not None:
            raise ValueError(
                "Only one of x_trust_region or trust_region_size should be provided"
            )
        elif trust_region_size is not None:
            assert trust_region_size.ndim == 0 or trust_region_size.shape == x0.shape
            trust_region = Interval(
                -jnp.ones_like(x0) * trust_region_size / 2.0,
                jnp.ones_like(x0) * trust_region_size / 2.0,
            )
        elif x_trust_region is not None:
            assert x_trust_region.lower.shape == x0.shape
            trust_region = interval_arithmetic.subtract(x_trust_region, x0)
        else:
            raise ValueError(
                "Either x_trust_region or trust_region_size must be provided"
            )

        # Build a single dtype policy at the bound-walk entry; arithmetic
        # carries it on .policy for allocation sites downstream to use
        # instead of bare `jnp.array([])` / `jnp.zeros(...)` calls. Closes
        # the dtype-leak class (fp64 leak under x64=True with fp32 input).
        policy = DtypePolicy.from_x0(x0, precision_mode=precision_mode)
        arithmetic = enclosure_arithmetic.TaylorEnclosureArithmetic(
            max_degree,
            trust_region,
            precision_mode=precision_mode,
            policy=policy,
            composition_algorithm=composition_algorithm,
            composition_implementation=composition_implementation,
        )
        primitive_to_enclosure_fun = intermediate_enclosures.pushforward_funs(
            arithmetic
        )

        # degree_0_arithmetic = enclosure_arithmetic.TaylorEnclosureArithmetic(0, trust_region)
        # primitive_to_enclosure_fun0 = intermediate_enclosures.pushforward_funs(degree_0_arithmetic)

        closed_jaxpr = jax.make_jaxpr(f)(*f_param_args, x0)
        jaxpr = _rewrite_jaxpr(closed_jaxpr.jaxpr)

        # Constvars: anything ``f`` still closes over (rare once params are
        # lifted to runtime args, but supported for completeness).
        var_to_intermediate = {
            var: intermediate_enclosures.constant_intermediate_enclosure(
                jnp.asarray(val)
            )
            for var, val in zip(jaxpr.constvars, closed_jaxpr.consts)
        }
        # All invars except the last correspond to runtime ``f_param_args``
        # (flattened across pytrees). They are treated as constant intermediate
        # enclosures of the bound walk — same role as constvars in the legacy
        # path, but their values come from ``bound_fn`` arguments rather than
        # being baked into the trace, so changing them does not retrigger any
        # XLA compile.
        flat_param_leaves, _ = jax.tree_util.tree_flatten(f_param_args)
        n_param_invars = len(jaxpr.invars) - 1
        if n_param_invars != len(flat_param_leaves):
            raise ValueError(
                f"jaxpr has {len(jaxpr.invars)} invars (expected "
                f"{len(flat_param_leaves)} param leaves + 1 for x0); "
                f"f signature mismatch"
            )
        for var, val in zip(jaxpr.invars[:-1], flat_param_leaves):
            var_to_intermediate[var] = (
                intermediate_enclosures.constant_intermediate_enclosure(
                    jnp.asarray(val)
                )
            )

        # Pin all created arrays to x0's dtype. Otherwise under x64=True with
        # fp32 input, jnp.array([]) defaults to fp64 and silently widens
        # downstream concatenations — broke mixed-precision dispatch since
        # the warp kernel expected fp32 storage but received fp64.
        if x0.ndim == 0:
            identity = jnp.asarray(1.0, dtype=x0.dtype)
        elif x0.ndim == 1:
            identity = jnp.asarray(
                dim_degree_to_exponents_cache.static[(x0.shape[0], 1)][0][1:],
                dtype=x0.dtype,
            )
        else:
            raise NotImplementedError(x0.ndim)
        if max_degree > 0:
            x0_enclosure = MixedIntervalPolynomial.create(
                real_coeffs=jnp.vstack((x0, identity)),
                interval_coeffs=Interval(
                    jnp.array([], dtype=x0.dtype), jnp.array([], dtype=x0.dtype)
                ),
                dim=x0.shape[0] if x0.ndim > 0 else 1,
            )
        else:
            raise NotImplementedError("max_degree=0 not implemented yet")
            # x0_enclosure = MixedIntervalPolynomial.create(trust_region.reshape(1, *trust_region.shape), trust_region.shape[-1])

        assert len(closed_jaxpr.consts) == len(jaxpr.constvars)
        # x0 is the LAST invar (param invars precede it); bind its enclosure here.
        var_to_intermediate[jaxpr.invars[-1]] = (
            intermediate_enclosures.IntermediateEnclosure(enclosure=x0_enclosure)
        )

        for eqn in jaxpr.eqns:
            invar_intermediates = [
                intermediate_enclosures.get_intermediate(invar, var_to_intermediate)
                for invar in eqn.invars
            ]
            has_non_constant_invars = any(
                not intermediate.is_constant() for intermediate in invar_intermediates
            )
            if has_non_constant_invars:
                fun = primitive_to_enclosure_fun.get(eqn.primitive)
                if fun is None:
                    raise NotImplementedError(eqn.primitive)
                outvar_enclosures = fun(
                    *invar_intermediates, outvars=eqn.outvars, **eqn.params
                )
                if len(eqn.outvars) == 1:
                    outvar_enclosures = (outvar_enclosures,)
                if propagate_trust_regions:
                    raise NotImplementedError(
                        "propagate_trust_regions=True not implemented yet"
                    )
                    fun0 = primitive_to_enclosure_fun0.get(eqn.primitive)
                    assert fun0 is not None
                    assert all(i.trust_region is not None for i in invar_intermediates)
                    invar_degree_0_intermediates = [
                        _IntermediateEnclosure(
                            enclosure=types.TaylorEnclosure(
                                (intermediate.trust_region,)
                            )
                        )
                        for intermediate in invar_intermediates
                    ]
                    outvar_degree_0_enclosures_a = fun0(
                        *invar_degree_0_intermediates, outvars=eqn.outvars, **eqn.params
                    )
                    if len(eqn.outvars) == 1:
                        outvar_degree_0_enclosures_a = [outvar_degree_0_enclosures_a]
                    assert len(outvar_degree_0_enclosures_a) == len(outvar_enclosures)
                    outvar_degree_0_enclosures_b = [
                        enclosure_arithmetic.enclose_enclosure(
                            enclosure, trust_region, 0, jnp
                        )
                        for enclosure in outvar_enclosures
                    ]
                    outvar_trust_regions = [
                        _intersect_intervals(a[0], b[0])
                        for a, b in zip(
                            outvar_degree_0_enclosures_a, outvar_degree_0_enclosures_b
                        )
                    ]
                    for i, (a, b) in enumerate(outvar_trust_regions):
                        # It should always be the case that the actual value of the ith
                        # output of a function (y0 below) is inside the associated trust
                        # region.  But this invariant may not hold due to floating
                        # point roundoff error, so we enforce it here.
                        #
                        # TODO(mstreeter): add a test case that fails if we remove this.
                        y0 = outvar_enclosures[i][0]
                        outvar_trust_regions[i] = (
                            jnp.minimum(y0, a),
                            jnp.maximum(y0, b),
                        )  # pytype: disable=wrong-arg-types
                else:
                    outvar_trust_regions = (None,) * len(outvar_enclosures)  # type: ignore

                outvar_intermediates = tuple(
                    IntermediateEnclosure(enclosure=e, trust_region=r)
                    for r, e in zip(outvar_trust_regions, outvar_enclosures)  # type: ignore
                )
            else:
                invar_values = tuple(
                    intermediate.constant_value()
                    for intermediate in invar_intermediates
                )
                vals = eqn.primitive.bind(*invar_values, **eqn.params)
                if len(eqn.outvars) == 1:
                    vals = (vals,)
                outvar_intermediates = [
                    intermediate_enclosures.constant_intermediate_enclosure(v)
                    for v in vals
                ]

            if trace_hook is not None:
                trace_hook(eqn, invar_intermediates, outvar_intermediates, trust_region)

            for var, intermediate in zip(eqn.outvars, outvar_intermediates):
                if isinstance(var, jex.core.DropVar):
                    continue  # skip unused output variables
                assert var not in var_to_intermediate
                arithmetic._validate_taylor_enclosure(intermediate.enclosure)  # type: ignore

                var_to_intermediate[var] = intermediate

        assert len(jaxpr.outvars) == 1
        output_intermediate = intermediate_enclosures.get_intermediate(
            jaxpr.outvars[0], var_to_intermediate
        )
        return TaylorBounds(x0=x0, polynomial_enclosure=output_intermediate.enclosure)

    return bound_fun


def _rewrite_jaxpr(jaxpr: jex.core.Jaxpr) -> jex.core.Jaxpr:
    """Rewrite a Jaxpr to make is suitable for use by taylor_bounds()."""
    for rule_generator in intermediate_enclosures._JAXPR_REWRITE_RULES:  # type: ignore
        pattern, replacement = rule_generator()
        jaxpr = jaxpr_editor.replace(pattern, replacement, jaxpr)
    return jaxpr
