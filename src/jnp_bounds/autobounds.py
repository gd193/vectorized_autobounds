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
from collections.abc import Callable, Mapping
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import tree_util

from jnp_bounds import (
    enclosure_arithmetic,
    intermediate_enclosures,
    interpreter,
    interval_arithmetic,
    tracing,
)
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.primitives import bindings, catalog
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
    composition_algorithm: Literal["softplus_cheap", "specialized"] | None = None,
    composition_implementation: enclosure_arithmetic.CompositionImplementation | None = None,
    batched: bool = False,
    interval_representation: Literal["endpoints", "midpoint_radius", "scalar_radius"] | None = None,
    providers: Mapping[str, str] | None = None,
    optimize: bool = True,
) -> Callable[..., Any]:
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
        * ``"mixed"``: unsupported by the retained Warp kernels.
        * ``"fp64"``: storage = fp64, compute = fp64. Errors on fp32 input.

        ``ValueError`` is raised on mode/dtype mismatches — no silent
        demotion.
      trace_hook: optional diagnostic callback for each executed graph operation:
        ``hook(operation, inputs, outputs, trust_region)``.
        ``operation.eqns`` contains its original Jaxpr equations, including
        fused groups. Use ``optimize=False`` to inspect unfused intermediates.
        Batched walks expose coefficients as ``[C,B,...]`` and regions as
        ``[B,D]``; shared intermediates remain unbatched. Values are tracers
        under JIT.
        ``None`` (default) adds no work to the walk.
      composition_algorithm: mathematical composition strategy. Defaults to
        the standard algorithm. ``"softplus_cheap"`` selects quadratic
        Softplus composition: cheap in 1D, secant transfer in higher dimensions,
        and degree-three 1D composition with fixed coefficients below degree
        three. Warp also specializes degree-one transfer in dimensions 1–3.
        ``"specialized"`` combines these with registered activation transfers,
        degree-two exp/log secant transfer and sharp degree-two 1D reciprocal
        composition. Other cases use the provider's generic composition where
        supported. Warp never falls back
        to JAX for an unsupported provider or layout.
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
      optimize: enable graph fusion independently of diagnostic observation.

    Returns:
      A function ``bound_fn`` whose positional args mirror those of ``f``
      (last is ``x0``), plus ``x_trust_region`` / ``trust_region_size``
      keyword-only options. Returns the output pytree of ``f``, with each array
      replaced by a ``TaylorBounds``. A single array output produces one bound.
      Each leaf encloses the corresponding output over the trust region.

    Note on numerical equivalence:
      With params closed-over (``f(x)``), JAX const-folds matmuls against
      them. With params lifted (``f(p, x)``), matmuls happen at runtime —
      on Ampere+/Blackwell GPUs JAX defaults to TF32 for fp32 dot_general,
      which differs from the const-folded fp32 path by ~1e-3 relative.
      For bit-equivalent bounds, set
      ``jax.config.update('jax_default_matmul_precision', 'highest')``
      when comparing the two parameter-passing forms.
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

    registry = bindings.snapshot()
    capture = jax.make_jaxpr(f, return_shape=True)

    def bound_fun(
        *pos_args: Any,
        x_trust_region: IntervalRep | None = None,
        trust_region_size: jnp.ndarray | None = None,
    ) -> Any:
        """Bound f(*parameters, x) with keyword-only trust-region options."""
        if not pos_args:
            raise ValueError("bound_fn requires a bounded input as its last positional argument")
        supplied_params, x0 = pos_args[:-1], pos_args[-1]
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
        if batched:
            if x0.ndim != 2 or 0 in x0.shape:
                raise ValueError("Batched x0 must have nonempty shape [B, D]")
        elif x0.ndim != 1 or not x0.shape[0]:
            raise NotImplementedError("The bounded input must be a nonempty vector [D]")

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
        if max_degree == 0:
            raise NotImplementedError("max_degree=0 not implemented yet")
        query_spec = jax.ShapeDtypeStruct(
            x0.shape[1:] if batched else x0.shape,
            x0.dtype,
            weak_type=getattr(x0, "weak_type", False),
        )
        closed_jaxpr, output_spec = capture(*f_param_args, query_spec)
        graph = tracing.plan(closed_jaxpr, registry)
        flat_param_leaves = jax.tree.leaves(f_param_args)
        inputs = tuple(
            interpreter.Value(
                intermediate_enclosures.constant_intermediate_enclosure(
                    jnp.asarray(value), dim=base_arithmetic.dim, like=trust_region
                ),
                magnitude=magnitude,
            )
            for value, magnitude in zip(flat_param_leaves, flat_magnitudes, strict=True)
        )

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

        context = interpreter.Context(
            arithmetic=base_arithmetic,
            make_arithmetic=make_arithmetic,
            region=trust_region,
            registry=registry,
            batched=batched,
            optimize=optimize,
            trace_hook=trace_hook,
        )
        results = interpreter.evaluate(
            graph,
            (
                *inputs,
                interpreter.Value(
                    IntermediateEnclosure(
                        identity_enclosure(x0),
                        Interval(*interval_arithmetic.endpoints(x_trust_region))
                        if x_trust_region is not None
                        else interval_arithmetic.add(
                            Interval(*interval_arithmetic.endpoints(trust_region)), x0
                        ),
                    ),
                    mapped=batched,
                ),
            ),
            context,
        )

        def output_bound(value: interpreter.Value) -> TaylorBounds:
            enclosure = value.intermediate.enclosure
            if batched and not value.mapped:
                enclosure = jax.tree.map(
                    lambda a: jnp.broadcast_to(a[:, None], (a.shape[0], x0.shape[0], *a.shape[1:])),
                    enclosure,
                )
            return TaylorBounds(x0=x0, polynomial_enclosure=enclosure, batched=batched)

        return jax.tree.unflatten(
            jax.tree.structure(output_spec), [output_bound(value) for value in results]
        )

    return bound_fun
