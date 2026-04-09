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
) -> Callable[[jnp.ndarray, Optional[Interval], Optional[jnp.ndarray]], TaylorBounds]:
  """Returns version of f that returns a TaylorBounds object.

  Args:
    f: a function that takes a jnp.ndarray as input, and returns a jnp.array
    max_degree: the maximum degree TaylorEnclosure for the returned function to
      return
    propagate_trust_regions: if True, trust regions are propagated through the
      Jaxpr, rather than being computed from higher-degree enclosures.  This
      results in tighter bounds at the cost of additional memory.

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

    arithmetic = enclosure_arithmetic.TaylorEnclosureArithmetic(max_degree, trust_region, use_warp_enclosure=use_warp)
    primitive_to_enclosure_fun = intermediate_enclosures.pushforward_funs(arithmetic)

    #degree_0_arithmetic = enclosure_arithmetic.TaylorEnclosureArithmetic(0, trust_region, use_warp_enclosure=use_warp)
    #primitive_to_enclosure_fun0 = intermediate_enclosures.pushforward_funs(degree_0_arithmetic)

    closed_jaxpr = jaxpr_factory(x0)
    jaxpr = _rewrite_jaxpr(closed_jaxpr.jaxpr)
    var_to_intermediate = {
      var: intermediate_enclosures.constant_intermediate_enclosure(jnp.asarray(val))
      for var, val in zip(jaxpr.constvars, closed_jaxpr.consts)
    }

    if x0.ndim == 0:
      identity = jnp.asarray(1.)
    elif x0.ndim == 1:
      identity = jnp.asarray(dim_degree_to_exponents_cache.static[(x0.shape[0], 1)][0][1:])
    else:
      raise NotImplementedError(x0.ndim)
    if max_degree > 0:
      x0_enclosure = MixedIntervalPolynomial.create(
        real_coeffs=jnp.vstack((x0, identity)),
        interval_coeffs=Interval(jnp.array([]), jnp.array([])),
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


def _rewrite_jaxpr(jaxpr: jex.core.Jaxpr) -> jex.core.Jaxpr:
  """Rewrite a Jaxpr to make is suitable for use by taylor_bounds()."""
  for rule_generator in intermediate_enclosures._JAXPR_REWRITE_RULES: # type: ignore
    pattern, replacement = rule_generator()
    jaxpr = jaxpr_editor.replace(pattern, replacement, jaxpr)
  return jaxpr