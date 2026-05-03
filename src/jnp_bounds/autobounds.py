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
from typing import Callable, Tuple, Optional

from jnp_bounds import interval_arithmetic
from jnp_bounds import enclosure_arithmetic
#from vectorized_autobounds import polynomials_jnp as polynomials
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds import intermediate_enclosures
from jnp_bounds.types import *
from jnp_bounds import jaxpr_editor
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache

import jax
import jax.extend as jex
import jax.numpy as jnp
from jax import tree_util

@dataclasses.dataclass
class TaylorBounds:
    """Upper and lower bounds on a function, valid over a trust region."""
    x0: jnp.ndarray
    #x_trust_region: Interval
    polynomial_enclosure: TaylorEnclosure

    def __call__(self, x: jnp.ndarray) -> IntervalInput:
        # Your call to the function, which is now part of the object
        return ipoly.eval(self.polynomial_enclosure, x-self.x0)

    # --- PyTree Protocol Implementation ---
    def tree_flatten(self):
        """Flattens the object into a list of children and auxiliary data."""
        # Children are the dynamic parts (JAX arrays)
        #children = (self.x0, self.x_trust_region, self.polynomial_enclosure)
        children = (self.x0, self.polynomial_enclosure)
        aux_data = None
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: Tuple[jax_NDArray, TaylorEnclosure]):
        """Reconstructs the object from auxiliary data and children."""
        x0, polynomial_enclosure = children

        #return cls(x0, x_trust_region, polynomial_enclosure)
        return cls(x0, polynomial_enclosure)

# Register the class with JAX's PyTree utility
tree_util.register_pytree_node_class(TaylorBounds)


def taylor_bounds(
    f: Callable[[jnp.ndarray], jnp.ndarray],
    max_degree: int,
    propagate_trust_regions: bool = False,
    use_warp: bool = False,
    precision_mode: Optional[str] = None,
) -> Callable[[jnp.ndarray, Optional[Interval], Optional[jnp.ndarray]], TaylorBounds]:
  """Returns version of f that returns a TaylorBounds object.

  Args:
    f: a function that takes a jnp.ndarray as input, and returns a jnp.array
    max_degree: the maximum degree TaylorEnclosure for the returned function to
      return
    propagate_trust_regions: if True, trust regions are propagated through the
      Jaxpr, rather than being computed from higher-degree enclosures.  This
      results in tighter bounds at the cost of additional memory.
    use_warp: if True, route compose ops through Warp GPU kernels.
    precision_mode: only meaningful when ``use_warp=True``. One of:

      * ``None`` (default): compute_dtype matches storage dtype — current
        behaviour. Works for fp32 or fp64 input.
      * ``"fp32"``: storage = fp32, compute = fp32. Errors on fp64 input.
      * ``"mixed"``: storage = fp32, compute = fp64 — strictly tighter
        bounds than ``"fp32"`` at ~30–50% kernel cost on consumer GPUs.
        Errors on fp64 input (use ``"fp64"`` for fp64-everywhere).
      * ``"fp64"``: storage = fp64, compute = fp64. Errors on fp32 input.

      ``ValueError`` is raised on mode/dtype mismatches — no silent
      demotion.

  Returns:
    a function that takes as input a jnp.ndarray x0, and either a trust region
    Interval(min_vals, max_vals) or a trust region size jnp.ndarray, and return a TaylorBounds object `bound` such that
    `bound.polynomial_enclosure` is a TaylorEnclosure g of degree at most max_degree,
    such that:
        f(x) in g(x-x0) for all x with min_vals <= x <= max_vals
  """
  if max_degree < 0:
    raise ValueError(max_degree)
  if max_degree == 0 and propagate_trust_regions:
    raise ValueError((max_degree, propagate_trust_regions))

  jaxpr_factory = jax.make_jaxpr(f)



  def bound_fun(x0: jax_NDArray, x_trust_region: Optional[Interval] = None, trust_region_size: Optional[jnp.ndarray] = None) -> TaylorBounds:
    """Computes Taylor bounds on f around x0 over the given trust region."""
  
    if trust_region_size is not None and x_trust_region is not None:
        raise ValueError("Only one of x_trust_region or trust_region_size should be provided")
    elif trust_region_size is not None:
        assert (trust_region_size.ndim == 0 or trust_region_size.shape == x0.shape)
        trust_region = Interval(
            -jnp.ones_like(x0) * trust_region_size/2.,
            jnp.ones_like(x0) * trust_region_size/2.
        )
    elif x_trust_region is not None:
        assert x_trust_region.lower.shape == x0.shape
        trust_region = interval_arithmetic.subtract(x_trust_region, x0)
    else:
        raise ValueError("Either x_trust_region or trust_region_size must be provided")

    arithmetic = enclosure_arithmetic.TaylorEnclosureArithmetic(
        max_degree, trust_region,
        use_warp_enclosure=use_warp,
        precision_mode=precision_mode)
    primitive_to_enclosure_fun = intermediate_enclosures.pushforward_funs(arithmetic)

    #degree_0_arithmetic = enclosure_arithmetic.TaylorEnclosureArithmetic(0, trust_region, use_warp_enclosure=use_warp)
    #primitive_to_enclosure_fun0 = intermediate_enclosures.pushforward_funs(degree_0_arithmetic)

    closed_jaxpr = jaxpr_factory(x0)
    jaxpr = _rewrite_jaxpr(closed_jaxpr.jaxpr)
    var_to_intermediate = {
      var: intermediate_enclosures.constant_intermediate_enclosure(jnp.asarray(val))
      for var, val in zip(jaxpr.constvars, closed_jaxpr.consts)
    }

    # Pin all created arrays to x0's dtype. Otherwise under x64=True with
    # fp32 input, jnp.array([]) defaults to fp64 and silently widens
    # downstream concatenations — broke mixed-precision dispatch since
    # the warp kernel expected fp32 storage but received fp64.
    if x0.ndim == 0:
      identity = jnp.asarray(1., dtype=x0.dtype)
    elif x0.ndim == 1:
      identity = jnp.asarray(
          dim_degree_to_exponents_cache.static[(x0.shape[0], 1)][0][1:],
          dtype=x0.dtype)
    else:
      raise NotImplementedError(x0.ndim)
    if max_degree > 0:
      x0_enclosure = MixedIntervalPolynomial.create(
        real_coeffs=jnp.vstack((x0, identity)),
        interval_coeffs=Interval(jnp.array([], dtype=x0.dtype),
                                  jnp.array([], dtype=x0.dtype)),
        dim=x0.shape[0] if x0.ndim > 0 else 1
      )
    else:
      raise NotImplementedError("max_degree=0 not implemented yet")
      #x0_enclosure = MixedIntervalPolynomial.create(trust_region.reshape(1, *trust_region.shape), trust_region.shape[-1])

    assert len(closed_jaxpr.consts) == len(jaxpr.constvars)
    var_to_intermediate[jaxpr.invars[0]] = intermediate_enclosures.IntermediateEnclosure(enclosure=TaylorEnclosure(x0_enclosure))

    for eqn in jaxpr.eqns:
      invar_intermediates = [intermediate_enclosures.get_intermediate(invar, var_to_intermediate) for invar in eqn.invars]
      has_non_constant_invars = any(not intermediate.is_constant() for intermediate in invar_intermediates)
      if has_non_constant_invars:
        fun = primitive_to_enclosure_fun.get(eqn.primitive)
        if fun is None:
          raise NotImplementedError(eqn.primitive)
        outvar_enclosures = fun(*invar_intermediates, outvars=eqn.outvars, **eqn.params)
        if len(eqn.outvars) == 1:
          outvar_enclosures = (outvar_enclosures,)
        if propagate_trust_regions:
          raise NotImplementedError("propagate_trust_regions=True not implemented yet")
          fun0 = primitive_to_enclosure_fun0.get(eqn.primitive)
          assert fun0 is not None
          assert all(i.trust_region is not None for i in invar_intermediates)
          invar_degree_0_intermediates = [
              _IntermediateEnclosure(
                  enclosure=types.TaylorEnclosure((intermediate.trust_region,)))
              for intermediate in invar_intermediates
          ]
          outvar_degree_0_enclosures_a = fun0(*invar_degree_0_intermediates,
                                              outvars=eqn.outvars,
                                              **eqn.params)
          if len(eqn.outvars) == 1:
            outvar_degree_0_enclosures_a = [outvar_degree_0_enclosures_a]
          assert len(outvar_degree_0_enclosures_a) == len(outvar_enclosures)
          outvar_degree_0_enclosures_b = [
              enclosure_arithmetic.enclose_enclosure(enclosure, trust_region,
                                                     0, jnp)
              for enclosure in outvar_enclosures
          ]
          outvar_trust_regions = [
              _intersect_intervals(a[0], b[0])
              for a, b in zip(outvar_degree_0_enclosures_a,
                              outvar_degree_0_enclosures_b)
          ]
          for i, (a, b) in enumerate(outvar_trust_regions):
            # It should always be the case that the actual value of the ith
            # output of a function (y0 below) is inside the associated trust
            # region.  But this invariant may not hold due to floating
            # point roundoff error, so we enforce it here.
            #
            # TODO(mstreeter): add a test case that fails if we remove this.
            y0 = outvar_enclosures[i][0]
            outvar_trust_regions[i] = (jnp.minimum(y0, a), jnp.maximum(y0, b))  # pytype: disable=wrong-arg-types
        else:
          outvar_trust_regions = (None,) * len(outvar_enclosures) # type: ignore

        outvar_intermediates = tuple(
            IntermediateEnclosure(enclosure=e, trust_region=r)
            for r, e in zip(outvar_trust_regions, outvar_enclosures) # type: ignore
        )
      else:
        invar_values = tuple(intermediate.constant_value()
                             for intermediate in invar_intermediates)
        vals = eqn.primitive.bind(*invar_values, **eqn.params)
        if len(eqn.outvars) == 1:
          vals = (vals,)
        outvar_intermediates = [intermediate_enclosures.constant_intermediate_enclosure(v) for v in vals]

      for var, intermediate in zip(eqn.outvars, outvar_intermediates):
        if var.count == -1:
          continue  # skip unused output variables
        assert var not in var_to_intermediate
        arithmetic._validate_taylor_enclosure(intermediate.enclosure) # type: ignore

        var_to_intermediate[var] = intermediate

    assert len(jaxpr.outvars) == 1
    output_intermediate = intermediate_enclosures.get_intermediate(jaxpr.outvars[0], var_to_intermediate)
    return TaylorBounds(x0=x0, polynomial_enclosure=output_intermediate.enclosure)

  return bound_fun


# ─── MLP fast-path entry ─────────────────────────────────────────────

# Contract for the TinyNN fast path. Kernel constants are hardwired in
# src/jnp_bounds/warp_kernels/fused_neural_field_tc/tinynn_dense_single.py
# — keep these in sync.
_TINYNN_DIM = 3
_TINYNN_SUPPORTED_D_HIDDEN = (32, 64, 128)
_TINYNN_MAX_DEGREE = 2
_TINYNN_ACTIVATIONS = ("swish",)


def _extract_weights_biases(params):
  """Accept Params(weights=..., biases=...), tuple, or list of (W, b) pairs."""
  if hasattr(params, "weights") and hasattr(params, "biases"):
    return list(params.weights), list(params.biases)
  if isinstance(params, tuple) and len(params) == 2:
    Ws, bs = params
    return list(Ws), list(bs)
  raise TypeError(
      "taylor_bounds_mlp expects params with .weights/.biases attrs or a "
      f"(weights, biases) tuple; got {type(params).__name__}"
  )


def _autodetect_d_hidden(params) -> int:
  """Infer d_hidden from the first hidden weight matrix shape."""
  Ws, _ = _extract_weights_biases(params)
  if len(Ws) < 2:
    raise ValueError("Cannot autodetect d_hidden from <2 weight matrices")
  import numpy as _np
  W1 = _np.asarray(Ws[1])
  if W1.shape[0] != W1.shape[1]:
    raise ValueError(
        f"hidden weight matrix Ws[1] shape {W1.shape} is not square — "
        "TinyNN contract requires uniform d_hidden across hidden layers"
    )
  return int(W1.shape[0])


def _validate_tinynn_contract(params, depth, max_degree, activation, d_hidden):
  if max_degree != _TINYNN_MAX_DEGREE:
    raise ValueError(
        f"use_tinynn=True requires max_degree={_TINYNN_MAX_DEGREE}, got {max_degree}"
    )
  if activation not in _TINYNN_ACTIVATIONS:
    raise ValueError(
        f"use_tinynn=True requires activation in {_TINYNN_ACTIVATIONS}, got {activation!r}"
    )
  if depth < 3:
    raise ValueError(f"use_tinynn=True requires depth >= 3, got {depth}")
  if d_hidden not in _TINYNN_SUPPORTED_D_HIDDEN:
    raise ValueError(
        f"use_tinynn=True requires d_hidden in {_TINYNN_SUPPORTED_D_HIDDEN}, "
        f"got {d_hidden}"
    )
  Ws, bs = _extract_weights_biases(params)
  if len(Ws) != depth or len(bs) != depth:
    raise ValueError(
        f"params has {len(Ws)} weight matrices, {len(bs)} biases, expected {depth}"
    )
  import numpy as _np
  W0 = _np.asarray(Ws[0])
  if sorted(W0.shape) != [_TINYNN_DIM, d_hidden]:
    raise ValueError(
        f"layer 0 W shape {W0.shape} does not match TinyNN contract "
        f"(dim={_TINYNN_DIM}, d_hidden={d_hidden})"
    )
  for i, W in enumerate(Ws[1:-1], start=1):
    Wi = _np.asarray(W)
    if sorted(Wi.shape) != [d_hidden, d_hidden]:
      raise ValueError(
          f"hidden layer {i} W shape {Wi.shape} != ({d_hidden},{d_hidden})"
      )
  Wlast = _np.asarray(Ws[-1])
  if d_hidden not in Wlast.shape:
    raise ValueError(
        f"output layer W shape {Wlast.shape} has no d_hidden={d_hidden} axis"
    )


def _apply_mlp(params, x, activation):
  Ws, bs = _extract_weights_biases(params)
  act = getattr(jax.nn, activation)
  for i, (W, b) in enumerate(zip(Ws, bs)):
    x = x @ W + b
    if i < len(Ws) - 1:
      x = act(x)
  return x


def _mip_to_taylor_bounds(mip: 'MixedIntervalPolynomial', x0_batch) -> 'TaylorBounds':
  """Wrap a batched MixedIntervalPolynomial as a TaylorBounds."""
  return TaylorBounds(x0=x0_batch, polynomial_enclosure=TaylorEnclosure(mip))


def taylor_bounds_mlp(
    params,
    depth: int,
    batch_size: int,
    max_degree: int = 2,
    activation: str = "swish",
    use_tinynn: bool = False,
    eps_widening_bits=None,
    matmul_kind: str = "bf16x9_ozaki",
    d_hidden: int = None,
    use_fused: bool = False,
    precision_mode: Optional[str] = None,
) -> Callable[[jnp.ndarray, Interval], TaylorBounds]:
  """Batched MLP-only entry point for Taylor bounds.

  Two backends, same return signature, callers swap with one flag:

    * ``use_tinynn=True``  — fp16 TC fast path
      (``fused_taylor_bounds_tinynn_jit``). All kernel calls live inside
      one ``@jax.jit`` envelope. Requires the TinyNN contract:
      ``dim=3, d_hidden=32, max_degree=2, activation='swish', depth>=3``.
      Bounds are widened by ``eps_widening_bits`` per layer (default
      γ=1.0 yields valid bounds at D=9, 0/200 sampled violations).

    * ``use_tinynn=False`` — sugar over today's general-purpose path:
      ``taylor_bounds(lambda x: _apply_mlp(params, x), max_degree,
      use_warp=True)`` wrapped with ``jax.jit(jax.vmap(...))`` over the
      batch dimension. Same numerics as today.

  Args:
    params: ``.weights/.biases`` attrs or a ``(weights, biases)`` tuple.
    depth: number of Dense layers (length of ``params.weights``).
    batch_size: samples per call. Static — varying batch recompiles
      the inner jit (lru_cached on (depth, batch, eps_bits)).
    max_degree: Taylor degree. ``use_tinynn=True`` requires 2.
    activation: ``"swish"`` only for ``use_tinynn=True``; for the
      fallback, any ``jax.nn.*`` name.
    use_tinynn: opt into the fast path. False → general-purpose path.
    eps_widening_bits: only used by the fast path. γ_k = d_hidden·2^-bits.
    precision_mode: forwarded to ``taylor_bounds`` on the general-purpose
      path. Ignored by the TinyNN fast path (which has its own
      ``matmul_kind`` precision selector); a non-None value with
      ``use_tinynn=True`` raises ``ValueError`` to flag the misuse.

  Returns:
    ``bound_fn(x_batch, trust_region) -> TaylorBounds`` where
    ``x_batch.shape == (batch_size, dim)`` and ``trust_region`` is an
    :class:`Interval` over the input dim. The returned ``TaylorBounds``
    has batch dimension baked into ``x0`` and ``polynomial_enclosure``.
  """
  if use_tinynn:
    if precision_mode is not None:
      raise ValueError(
          "precision_mode is not supported by the TinyNN fast path; "
          "the TinyNN path uses ``matmul_kind`` for precision control. "
          "Pass precision_mode only with use_tinynn=False.")
    detected_d_hidden = _autodetect_d_hidden(params)
    if d_hidden is None:
      d_hidden = detected_d_hidden
    elif d_hidden != detected_d_hidden:
      raise ValueError(
          f"d_hidden={d_hidden} disagrees with auto-detected "
          f"{detected_d_hidden} from params.weights[1].shape"
      )
    _validate_tinynn_contract(params, depth, max_degree, activation, d_hidden)
    # Local import to avoid hard-coupling autobounds.py to the warp
    # kernel module (which pulls in warp + cuda init at import time).
    from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_pipeline_jit import (
        prepare_weights_tinynn_jit,
    )
    w = prepare_weights_tinynn_jit(
        params, depth, matmul_kind=matmul_kind, d_hidden=d_hidden,
    )

    # use_fused=True selects the single-launch fused-MLP path. It falls
    # back to the per-layer path internally for unsupported (d_hidden,
    # matmul_kind) combos. Default False keeps today's behavior.
    if use_fused:
      from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_fused_pipeline import (
          fused_taylor_bounds_tinynn_jit_fused as _bounds_impl,
      )
    else:
      from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_pipeline_jit import (
          fused_taylor_bounds_tinynn_jit as _bounds_impl,
      )

    def bound_fn(x_batch: jnp.ndarray, trust_region: Interval) -> TaylorBounds:
      mip = _bounds_impl(
          w, x_batch, trust_region, batch_size, depth,
          activation=activation, eps_widening_bits=eps_widening_bits,
          matmul_kind=matmul_kind, d_hidden=d_hidden,
      )
      return _mip_to_taylor_bounds(mip, jnp.asarray(x_batch))

    return bound_fn

  # Fallback: general-purpose path under jit+vmap. We transpose the
  # polynomial-enclosure axes from vmap's natural (B, n_coef, d_out)
  # to (n_coef, B, d_out) to match the TinyNN fast path. Callers see
  # one consistent shape regardless of which backend ran.
  def f(x): return _apply_mlp(params, x, activation)
  per_sample = taylor_bounds(f, max_degree, propagate_trust_regions=False,
                              use_warp=True, precision_mode=precision_mode)
  batched = jax.jit(jax.vmap(per_sample, in_axes=(0, None, None)))

  def bound_fn(x_batch: jnp.ndarray, trust_region: Interval) -> TaylorBounds:
    raw = batched(x_batch, trust_region, None)
    enc = raw.polynomial_enclosure
    real_t = jnp.swapaxes(enc.real_coeffs, 0, 1)
    lo_t = jnp.swapaxes(enc.interval_coeffs.lower, 0, 1)
    hi_t = jnp.swapaxes(enc.interval_coeffs.upper, 0, 1)
    new_mip = MixedIntervalPolynomial(
        real_coeffs=real_t,
        interval_coeffs=Interval(lower=lo_t, upper=hi_t),
    )
    return TaylorBounds(x0=raw.x0, polynomial_enclosure=TaylorEnclosure(new_mip))

  return bound_fn


def _rewrite_jaxpr(jaxpr: jex.core.Jaxpr) -> jex.core.Jaxpr:
  """Rewrite a Jaxpr to make is suitable for use by taylor_bounds()."""
  for rule_generator in intermediate_enclosures._JAXPR_REWRITE_RULES: # type: ignore
    pattern, replacement = rule_generator()
    jaxpr = jaxpr_editor.replace(pattern, replacement, jaxpr)
  return jaxpr