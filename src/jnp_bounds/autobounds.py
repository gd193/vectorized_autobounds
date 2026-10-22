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
import math
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Literal, cast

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
from jnp_bounds.primitives import bindings, catalog, dispatch
from jnp_bounds.types import (
    DtypePolicy,
    IntermediateEnclosure,
    Interval,
    IntervalInput,
    IntervalRep,
    MidpointRadius,
    MixedIntervalPolynomial,
    ScalarRadius,
    TaylorEnclosure,
    jax_NDArray,
)
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PreparedParameters:
    """Parameter snapshot and matching absolute matrices; use prepare_parameters."""

    values: Any
    absolute_matrices: Any


def prepare_parameters(parameters: Any) -> PreparedParameters:
    """Prepare shared matrix operands outside the query JIT.

    Pass the result in place of a parameter argument to a taylor_bounds function.
    Both trees are runtime operands, not embedded XLA constants. Rebuild this
    snapshot whenever parameters change. Only direct matrix parameter operands
    reuse these magnitudes; matrices computed inside f retain ordinary arithmetic.
    """
    values = jax.tree.map(jnp.asarray, parameters)
    magnitudes = jax.tree.map(lambda v: jnp.abs(v) if v.ndim >= 2 else None, values)
    return PreparedParameters(values, magnitudes)


@dataclasses.dataclass
class TaylorBounds:
    """Upper and lower bounds on a function, valid over a trust region."""

    x0: jnp.ndarray
    polynomial_enclosure: TaylorEnclosure
    batched: bool = False

    def __call__(self, x: jnp.ndarray) -> IntervalInput:
        if self.batched:
            if x.shape != self.x0.shape:
                raise ValueError("Batched bounds expect one point per query, matching x0.shape")
            return jax.vmap(ipoly.eval, in_axes=(1, 0))(self.polynomial_enclosure, x - self.x0)
        return ipoly.eval(self.polynomial_enclosure, x - self.x0)

    # --- PyTree Protocol Implementation ---
    def tree_flatten(self):
        """Flattens the object into a list of children and auxiliary data."""
        children = (self.x0, self.polynomial_enclosure)
        aux_data = self.batched
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data: bool, children: tuple[jax_NDArray, TaylorEnclosure]):
        """Reconstructs the object from auxiliary data and children."""
        x0, polynomial_enclosure = children

        return cls(x0, polynomial_enclosure, batched=aux_data)


# Register the class with JAX's PyTree utility
tree_util.register_pytree_node_class(TaylorBounds)


def taylor_bounds(
    f: Callable[..., Any],
    max_degree: int,
    precision_mode: str | None = None,
    trace_hook: Callable[..., None] | None = None,
    composition_algorithm: Literal["softplus_cheap"] | None = None,
    composition_implementation: enclosure_arithmetic.CompositionImplementation | None = None,
    batched: bool = False,
    interval_representation: Literal["endpoints", "midpoint_radius", "scalar_radius"] | None = None,
    providers: Mapping[str, str] | None = None,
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
        handed to the bound walk. For repeated queries, pass
        ``prepare_parameters(params)`` in place of ``params`` to reuse absolute
        matrices. Prepare outside JIT and rebuild when parameters change.
      max_degree: the maximum degree TaylorEnclosure for the returned function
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
        Batched walks expose coefficients as ``[C,B,...]`` and regions as
        ``[B,D]``; shared intermediates remain unbatched. Values are tracers
        under JIT.
        ``None`` (default) adds no work to the walk.
      composition_algorithm: mathematical composition strategy. Defaults to
        the standard algorithm. ``"softplus_cheap"`` selects quadratic
        Softplus composition: cheap in 1D, secant transfer in higher dimensions,
        and degree-three 1D composition with fixed coefficients below degree
        three. Warp also specializes degree-one transfer in dimensions 1–3.
        Other JAX cases use standard composition with stable Softplus primitives.
        Warp supports only these optimized Softplus paths; unsupported cases raise.
      composition_implementation: backend for the selected algorithm:
        ``"jax"``, ``"warp"``, or ``"warp_fused"``.
      batched: interpret independent queries with centers shaped ``[B, D]``.
        Coefficients stay ``[C, B, *output_shape]`` throughout the walk; parameters
        are shared. Regions match centers; widths may be scalar, ``[B, 1]``,
        or ``[B, D]``. The returned bound evaluates one point per query.
        Supported by JAX and optimized Warp Softplus composition.

      interval_representation: Static storage choice, "endpoints",
        "midpoint_radius", or "scalar_radius". Scalar-radius boxes share one
        radius across each output vector, retaining independent queries and
        coefficients. None preserves an explicit region's representation,
        or uses endpoints when constructing a region from its width.
      providers: primitive -> provider id for every primitive in this bound;
        primitives left out use their default provider (``primitives.catalog``).

    Returns:
      A function ``bound_fn`` whose positional args mirror those of ``f``
      (last is ``x0``), plus ``x_trust_region`` / ``trust_region_size``
      keywords. Returns a ``TaylorBounds`` such that
      ``f(*params, x) in bound(x)`` for all ``x`` in the trust region.

    Note on numerical equivalence:
      With params closed-over (``f(x)``), JAX const-folds matmuls against
      them. With params lifted (``f(p, x)``), matmuls happen at runtime —
      on Ampere+/Blackwell GPUs JAX defaults to TF32 for fp32 dot_general,
      which differs from the const-folded fp32 path by ~1e-3 relative.
      For bit-equivalent bounds, set
      ``jax.config.update('jax_default_matmul_precision', 'highest')``
      or use ``precision_mode='mixed'`` (storage fp32, compute fp64).
    """
    representations = {
        "endpoints": Interval,
        "midpoint_radius": MidpointRadius,
        "scalar_radius": ScalarRadius,
    }
    if interval_representation is not None and interval_representation not in representations:
        raise ValueError(f"Unknown interval representation {interval_representation!r}")
    interval_type = representations.get(interval_representation)
    if max_degree < 0:
        raise ValueError(max_degree)

    if (
        batched
        and composition_implementation in ("warp", "warp_fused")
        and max_degree not in (1, 2, 3)
    ):
        raise ValueError("Coefficient-major Warp batching requires degree 1, 2, or 3")
    providers = catalog.providers(providers)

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
        x_trust_region: IntervalRep | None = None,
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
        supplied_params = pos_args[:n_f_param_args]
        f_param_args = tuple(
            p.values if isinstance(p, PreparedParameters) else p for p in supplied_params
        )
        flat_magnitudes = []
        for p in supplied_params:
            values = p.values if isinstance(p, PreparedParameters) else p
            leaves, structure = jax.tree.flatten(values)
            magnitudes = (
                structure.flatten_up_to(p.absolute_matrices)
                if isinstance(p, PreparedParameters)
                else [None] * len(leaves)
            )
            for value, magnitude in zip(leaves, magnitudes, strict=True):
                if magnitude is not None and (
                    magnitude.shape != value.shape or magnitude.dtype != value.dtype
                ):
                    raise ValueError("Prepared matrix must match parameter shape and dtype")
            flat_magnitudes.extend(magnitudes)
        x0 = pos_args[n_f_param_args]
        if batched and (x0.ndim != 2 or 0 in x0.shape):
            raise ValueError("Batched x0 must have nonempty shape [B, D]")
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
            raise ValueError("Only one of x_trust_region or trust_region_size should be provided")
        elif trust_region_size is not None:
            allowed_shapes = ((), x0.shape, (x0.shape[0], 1)) if batched else ((), x0.shape)
            if trust_region_size.shape not in allowed_shapes:
                raise ValueError(f"trust_region_size must have shape in {allowed_shapes}")
            trust_region = interval_arithmetic.from_endpoints(
                -jnp.ones_like(x0) * trust_region_size / 2.0,
                jnp.ones_like(x0) * trust_region_size / 2.0,
                like=interval_type,
            )
        elif x_trust_region is not None:
            interval_arithmetic.validate(x_trust_region)
            if x_trust_region.shape != x0.shape:
                raise ValueError("x_trust_region must match x0.shape")
            if interval_type is not None:
                x_trust_region = interval_arithmetic.convert(x_trust_region, interval_type)
            trust_region = interval_arithmetic.subtract(x_trust_region, x0)
        else:
            raise ValueError("Either x_trust_region or trust_region_size must be provided")

        # Build a single dtype policy at the bound-walk entry; arithmetic
        # carries it on .policy for allocation sites downstream to use
        # instead of bare `jnp.array([])` / `jnp.zeros(...)` calls. Closes
        # the dtype-leak class (fp64 leak under x64=True with fp32 input).
        policy = DtypePolicy.from_x0(x0, precision_mode=precision_mode)

        def make_arithmetic(region: IntervalRep) -> enclosure_arithmetic.TaylorEnclosureArithmetic:
            return enclosure_arithmetic.TaylorEnclosureArithmetic(
                max_degree,
                region,
                precision_mode=precision_mode,
                policy=policy,
                composition_algorithm=composition_algorithm,
                composition_implementation=composition_implementation,
                providers=providers,
            )

        # Validate configuration even when the graph returns an input or constant.
        base_arithmetic = make_arithmetic(trust_region[0] if batched else trust_region)
        base_rules = intermediate_enclosures.pushforward_funs(base_arithmetic)
        batched_rules = (
            intermediate_enclosures.batched_elementwise_funs(base_arithmetic, trust_region)
            if batched
            else {}
        )
        # Trace the original single-query function, preserving JAX promotion semantics.
        query_spec = jax.ShapeDtypeStruct(
            x0.shape[1:] if batched else x0.shape,
            x0.dtype,
            weak_type=getattr(x0, "weak_type", False),
        )
        closed_jaxpr = jax.make_jaxpr(f)(*f_param_args, query_spec)
        jaxpr = _rewrite_jaxpr(closed_jaxpr.jaxpr)

        # Constvars: anything ``f`` still closes over (rare once params are
        # lifted to runtime args, but supported for completeness).
        var_to_intermediate = {
            var: intermediate_enclosures.constant_intermediate_enclosure(
                jnp.asarray(val), like=trust_region
            )
            for var, val in zip(jaxpr.constvars, closed_jaxpr.consts, strict=True)
        }
        # All invars except the last correspond to runtime ``f_param_args``
        # (flattened across pytrees). They are treated as constant intermediate
        # enclosures of the bound walk — same role as constvars in the legacy
        # path, but their values come from ``bound_fn`` arguments rather than
        # being baked into the trace, so changing them does not retrigger any
        # XLA compile.
        # pow_p binds its exponent operand only when it is static: a literal or a
        # closed-over constant, possibly converted or reshaped, never a runtime
        # parameter or a traced value. Resolved lazily, at trace time.
        static_consts = dict(zip(jaxpr.constvars, closed_jaxpr.consts, strict=True))
        producers = {var: eqn for eqn in jaxpr.eqns for var in eqn.outvars}

        def static_value(operand):
            if isinstance(operand, jex.core.Literal):
                return operand.val
            if operand in static_consts:
                return static_consts[operand]
            eqn = producers.get(operand)
            if eqn is None or eqn.primitive not in _STATIC_SHAPE_PRIMITIVES:
                return None
            value = static_value(eqn.invars[0])
            if value is None:
                return None
            with jax.ensure_compile_time_eval():
                return eqn.primitive.bind(value, **eqn.params)

        def rule_params_of(eqn: jex.core.JaxprEqn) -> dict:
            if eqn.primitive is not jax.lax.pow_p:
                return eqn.params
            return dict(eqn.params, exponent=static_value(eqn.invars[1]))

        flat_param_leaves, _ = jax.tree_util.tree_flatten(f_param_args)
        n_param_invars = len(jaxpr.invars) - 1
        if n_param_invars != len(flat_param_leaves):
            raise ValueError(
                f"jaxpr has {len(jaxpr.invars)} invars (expected "
                f"{len(flat_param_leaves)} param leaves + 1 for x0); "
                f"f signature mismatch"
            )
        for var, val in zip(jaxpr.invars[:-1], flat_param_leaves, strict=True):
            var_to_intermediate[var] = intermediate_enclosures.constant_intermediate_enclosure(
                jnp.asarray(val), like=trust_region
            )

        var_to_magnitude = {
            var: magnitude
            for var, magnitude in zip(jaxpr.invars[:-1], flat_magnitudes, strict=True)
            if magnitude is not None
        }

        def identity_enclosure(center: jax_NDArray) -> MixedIntervalPolynomial:
            if center.ndim != (2 if batched else 1):
                raise NotImplementedError("The bounded input must be a vector [D]")
            dim = center.shape[-1]
            identity = jnp.asarray(
                dim_degree_to_exponents_cache.static[(dim, 1)][0][1:], dtype=center.dtype
            )
            if batched:
                identity = jnp.broadcast_to(identity[:, None, :], (dim, *center.shape))
            empty = jnp.empty((0, *center.shape), dtype=center.dtype)
            return MixedIntervalPolynomial.create(
                real_coeffs=jnp.concatenate((center[None], identity), axis=0),
                interval_coeffs=interval_arithmetic.from_point(empty, like=trust_region),
                dim=dim,
            )

        if max_degree == 0:
            raise NotImplementedError("max_degree=0 not implemented yet")
        x0_enclosure = identity_enclosure(x0)

        assert len(closed_jaxpr.consts) == len(jaxpr.constvars)
        # x0 is the LAST invar (param invars precede it); bind its enclosure here.
        var_to_intermediate[jaxpr.invars[-1]] = intermediate_enclosures.IntermediateEnclosure(
            enclosure=x0_enclosure
        )

        query_vars = {jaxpr.invars[-1]} if batched else set()
        # JAX axis specifications are integer pytree prefixes, not array values.
        query_axes = IntermediateEnclosure(cast(Any, 1), cast(Any, 0))
        bias_fusions = (
            intermediate_enclosures.softplus_bias_fusions(jaxpr)
            if trace_hook is None
            and max_degree == 2
            and composition_algorithm == "softplus_cheap"
            and composition_implementation in ("warp", "warp_fused")
            and precision_mode in (None, "fp32" if x0.dtype == jnp.float32 else "fp64")
            else {}
        )
        producer_fusions = (
            intermediate_enclosures.softplus_matmul_fusions(jaxpr)
            if trace_hook is None
            and max_degree == 2
            and composition_algorithm == "softplus_cheap"
            and composition_implementation == "warp_fused"
            and precision_mode in (None, "fp32")
            and x0.dtype == jnp.float32
            and x0.shape[-1] == 3
            and isinstance(trust_region, MidpointRadius)
            else {}
        )

        def compose_activation(
            inner: MixedIntervalPolynomial, bias: jax_NDArray | None, index: int, mapped: bool
        ) -> tuple[MixedIntervalPolynomial, jex.core.Var, int]:
            from jnp_bounds.warp_kernels.api import compose_enclosure

            activation = jaxpr.eqns[index]
            binding = bindings.ELEMENTWISE[activation.primitive]
            selected = dispatch.plan(
                binding.primitive, inner, base_arithmetic.selection, binding.params
            )
            assert isinstance(selected, dispatch.WarpPlan)
            consumer = producer_fusions.get(index)
            prepare_size = 0
            contract = None
            target, last_index = activation.outvars[0], index
            if consumer is not None:
                k = 1 - consumer.invars.index(activation.outvars[0])
                point_var = consumer.invars[k]
                value = intermediate_enclosures.get_intermediate(
                    point_var, var_to_intermediate, like=trust_region
                )
                output = cast(jax.core.ShapedArray, consumer.outvars[0].aval)
                if value.is_constant() and not (
                    isinstance(point_var, jex.core.Var) and point_var in query_vars
                ):
                    point = value.constant_value()
                    if (
                        inner.num_real_coeffs == 4
                        and inner.num_interval_coeffs in (0, 6)
                        and inner.basis == "monomial"
                        and isinstance(inner.interval_coeffs, MidpointRadius)
                        and point.ndim == 2
                        and point.dtype == inner.dtype == output.dtype
                    ):
                        axes = consumer.params["dimension_numbers"][0][1 - k]
                        input_shape = cast(jax.core.ShapedArray, activation.outvars[0].aval).shape
                        prepare_size = math.prod(input_shape[d] for d in axes)
                        if prepare_size:
                            contract = partial(
                                ipoly.matmul_by_point,
                                point=point,
                                point_abs=var_to_magnitude.get(point_var),
                                polynomial_on_left=k == 1,
                                output_shape=output.shape,
                                output_dtype=output.dtype,
                                **consumer.params,
                            )
                            target, last_index = consumer.outvars[0], index + 1
            result = compose_enclosure(
                inner,
                trust_region,
                primitive=binding.primitive,
                provider=selected.provider,
                algorithm=selected.algorithm,
                params=selected.params,
                bias=bias,
                batched=mapped,
                fused=selected.fused,
                prepare_matmul=prepare_size,
            )
            if contract is not None:
                result = (
                    jax.vmap(contract, in_axes=1, out_axes=1)(result)
                    if mapped
                    else contract(result)
                )
            assert isinstance(result, MixedIntervalPolynomial)
            return result, target, last_index

        skip_through = -1
        for eqn_index, eqn in enumerate(jaxpr.eqns):
            if eqn_index <= skip_through:
                continue
            invar_intermediates = [
                intermediate_enclosures.get_intermediate(
                    invar, var_to_intermediate, like=trust_region
                )
                for invar in eqn.invars
            ]
            mapped = any(isinstance(var, jex.core.Var) and var in query_vars for var in eqn.invars)

            if (
                eqn_index in producer_fusions
                and invar_intermediates[0].enclosure.num_real_coeffs == 4
                and invar_intermediates[0].enclosure.num_interval_coeffs in (0, 6)
                and invar_intermediates[0].enclosure.basis == "monomial"
            ):
                inner = invar_intermediates[0].enclosure
                enclosure, outvar, skip_through = compose_activation(inner, None, eqn_index, mapped)
                base_arithmetic._validate_taylor_enclosure(enclosure)  # pyright: ignore[reportPrivateUsage]
                var_to_intermediate[outvar] = IntermediateEnclosure(enclosure=enclosure)
                if mapped:
                    query_vars.add(outvar)
                continue

            activation = bias_fusions.get(eqn_index)
            if activation is not None:
                point_indices = [
                    i
                    for i, value in enumerate(invar_intermediates)
                    if value.is_constant()
                    and not (
                        isinstance(eqn.invars[i], jex.core.Var) and eqn.invars[i] in query_vars
                    )
                ]
                if len(point_indices) == 1:
                    k = point_indices[0]
                    bias = invar_intermediates[k].constant_value()
                    inner = invar_intermediates[1 - k].enclosure
                    dim = x0.shape[-1]
                    feature_shape = inner.data_shape[1:] if mapped else inner.data_shape
                    eligible = (
                        inner.num_real_coeffs == dim + 1
                        and inner.num_interval_coeffs in (0, dim * (dim + 1) // 2)
                        and inner.basis == "monomial"
                        and bias.dtype == inner.dtype
                        and jnp.broadcast_shapes(bias.shape, feature_shape) == feature_shape
                    )
                    if eligible:
                        enclosure, outvar, skip_through = compose_activation(
                            inner, bias, eqn_index + 1, mapped
                        )
                        base_arithmetic._validate_taylor_enclosure(enclosure)  # pyright: ignore[reportPrivateUsage]
                        var_to_intermediate[outvar] = IntermediateEnclosure(enclosure=enclosure)
                        if mapped:
                            query_vars.add(outvar)
                        continue

            def propagate(
                region: IntervalRep, *inputs: IntermediateEnclosure, eqn: jex.core.JaxprEqn = eqn
            ) -> tuple[IntermediateEnclosure, ...]:
                if any(not i.is_constant() for i in inputs):
                    arithmetic = make_arithmetic(region) if batched else base_arithmetic
                    rules = (
                        intermediate_enclosures.pushforward_funs(arithmetic)
                        if batched
                        else base_rules
                    )
                    fun = rules.get(eqn.primitive)
                    if fun is None:
                        raise NotImplementedError(eqn.primitive)
                    rule_params = rule_params_of(eqn)
                    if eqn.primitive == jax.lax.dot_general_p:
                        magnitudes = [
                            var_to_magnitude[var]
                            for var, value in zip(eqn.invars, inputs, strict=True)
                            if isinstance(var, jex.core.Var)
                            and var in var_to_magnitude
                            and value.is_constant()
                        ]
                        if len(magnitudes) == 1:
                            rule_params = dict(rule_params, point_abs=magnitudes[0])
                    enclosures = fun(*inputs, outvars=eqn.outvars, **rule_params)
                    if isinstance(enclosures, MixedIntervalPolynomial):
                        enclosures = (enclosures,)
                    for enclosure in enclosures:
                        arithmetic._validate_taylor_enclosure(enclosure)  # pyright: ignore[reportPrivateUsage]
                    return tuple(IntermediateEnclosure(enclosure=e) for e in enclosures)
                vals = eqn.primitive.bind(*(i.constant_value() for i in inputs), **eqn.params)
                if len(eqn.outvars) == 1:
                    vals = (vals,)
                return tuple(
                    intermediate_enclosures.constant_intermediate_enclosure(v, like=region)
                    for v in vals
                )

            if (
                mapped
                and eqn.primitive in batched_rules
                and any(not i.is_constant() for i in invar_intermediates)
            ):
                enclosure = batched_rules[eqn.primitive](
                    *invar_intermediates, **rule_params_of(eqn)
                )
                base_arithmetic._validate_taylor_enclosure(enclosure)  # pyright: ignore[reportPrivateUsage]
                outvar_intermediates = (IntermediateEnclosure(enclosure=enclosure),)
            elif mapped:
                # Query dependence is independent of polynomial degree: x**0
                # remains mapped even though its enclosure has one coefficient.
                input_axes = tuple(
                    query_axes if isinstance(var, jex.core.Var) and var in query_vars else None
                    for var in eqn.invars
                )
                outvar_intermediates = jax.vmap(
                    propagate,
                    in_axes=(0, *input_axes),
                    out_axes=tuple(query_axes for _ in eqn.outvars),
                )(trust_region, *invar_intermediates)
            else:
                outvar_intermediates = propagate(trust_region, *invar_intermediates)

            # The graph's output shape identifies feature axes independently
            # of coefficient/query layout, including scalar-valued batches.
            # Opaque structural transforms may use aligned working radii;
            # restore compact storage at each bound-walk boundary.
            compact_intermediates = []
            for var, value in zip(eqn.outvars, outvar_intermediates, strict=True):
                polynomial = value.enclosure
                if isinstance(polynomial.interval_coeffs, ScalarRadius):
                    top = interval_arithmetic.scalar_radius_compact(
                        interval_arithmetic.scalar_radius_expand(polynomial.interval_coeffs),
                        vector_axis=-1 if var.aval.shape else None,
                    )
                    value = IntermediateEnclosure(
                        MixedIntervalPolynomial(
                            polynomial.real_coeffs, top, basis=polynomial.basis
                        ),
                        value.trust_region,
                    )
                compact_intermediates.append(value)
            outvar_intermediates = tuple(compact_intermediates)

            if trace_hook is not None:
                trace_hook(eqn, invar_intermediates, outvar_intermediates, trust_region)

            for var, intermediate in zip(eqn.outvars, outvar_intermediates, strict=True):
                if isinstance(var, jex.core.DropVar):
                    continue  # skip unused output variables
                assert var not in var_to_intermediate

                var_to_intermediate[var] = intermediate
                if mapped:
                    query_vars.add(var)

        assert len(jaxpr.outvars) == 1
        output_intermediate = intermediate_enclosures.get_intermediate(
            jaxpr.outvars[0], var_to_intermediate, like=trust_region
        )
        enclosure = output_intermediate.enclosure
        if batched and not (
            isinstance(jaxpr.outvars[0], jex.core.Var) and jaxpr.outvars[0] in query_vars
        ):

            def broadcast_queries(a: jax_NDArray) -> jax_NDArray:
                return jnp.broadcast_to(a[:, None], (a.shape[0], x0.shape[0], *a.shape[1:]))

            enclosure = jax.tree.map(broadcast_queries, enclosure)
        return TaylorBounds(x0=x0, polynomial_enclosure=enclosure, batched=batched)

    return bound_fun


# Unary value-preserving primitives a static pow_p exponent may pass through.
_STATIC_SHAPE_PRIMITIVES = frozenset(
    [
        jax.lax.broadcast_in_dim_p,
        jax.lax.convert_element_type_p,
        jax.lax.reshape_p,
        jax.lax.squeeze_p,
    ]
)


def _rewrite_jaxpr(jaxpr: jex.core.Jaxpr) -> jex.core.Jaxpr:
    """Rewrite a Jaxpr to make is suitable for use by taylor_bounds()."""
    for rule_generator in bindings.REWRITE_RULES:
        pattern, replacement = rule_generator()
        jaxpr = jaxpr_editor.replace(pattern, replacement, jaxpr)
    return jaxpr
