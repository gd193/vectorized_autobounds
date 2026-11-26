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

"""Code for performing arithmetic on Taylor enclosures."""

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.primitives import catalog, dispatch
from jnp_bounds.types import (
    IntermediateEnclosure,
    IntervalInput,
    IntervalRep,
    MixedIntervalPolynomial,
    ScalarRadius,
    TaylorEnclosure,
)

# Explicit modes select (storage, compute) for Warp arithmetic.
_PRECISION_MODES = {
    "fp32": (jnp.float32, jnp.float32),
    "mixed": (jnp.float32, jnp.float64),
    "fp64": (jnp.float64, jnp.float64),
}
CompositionImplementation = dispatch.Backend


class TaylorEnclosureArithmetic:
    """Taylor enclosure arithmetic via jax.numpy backend.

    Given a specified trust region and maximum polynomial degree D,
    this class allows you to perform arithmetic operations on
    TaylorEnclosures, and get back TaylorEnclosures of degree <= D.

    What does it mean to perform arithmetic operations on Taylor enclosures?
    Let op(arg_0(x), arg_1(x)) be some binary operation (such as addition or
    multiplication).  Let enclosure_i be a Taylor enclosure for arg_i:

        arg_i(x) in enclosure_i(x)  for x-x0 in trust_region.

    Then, op(enclosure_0, enclosure_1) is a Taylor enclosure f, such that:

        op(arg_0(x), arg_1(x)) in f(x)  for x-x0 in trust_region.

    Inputs are MixedIntervalPolynomial instances. Construct the trust region
    through an interval representation such as Interval(lower, upper).
    """

    def __init__(
        self,
        max_degree: int,
        trust_region: IntervalRep,
        *,
        composition_algorithm: dispatch.Algorithm,
        precision_mode: str | None = None,
        input_dtype: Any | None = None,
        composition_implementation: CompositionImplementation | None = None,
        providers: Mapping[str, str] | catalog.Providers | None = None,
    ):
        """Initializer.

        Args:
          max_degree: the maximum degree polynomial output by any of the functions
            in this class
          trust_region: an interval that contains x-x0 (not x!).
          composition_algorithm: required mathematical composition strategy:
            ``"generic"`` uses generic polynomial composition throughout.
            ``"specialized"`` selects registered primitive-specific transfers. Missing specializations use
            generic composition where supported. See ``primitives.dispatch``.
          composition_implementation: backend for the selected algorithm:
            ``"jax"`` or ``"warp"``. Warp settings also
            route supported products (see ``multiply``).
          providers: primitive -> provider id; other primitives use their
            default provider (see ``primitives.catalog``).
          precision_mode: one of "fp32", "mixed", "fp64", or None (default,
            compute_dtype = storage_dtype — no behavioural change). "mixed"
            is rejected by the optimized Warp kernels, which require matching
            storage and compute dtypes.
            Only used by Warp implementations; ignored by JAX.
          input_dtype: bounded input dtype, if the region arithmetic promoted it.
        """
        self.max_degree = max_degree
        self.trust_region = trust_region
        self.composition_implementation = composition_implementation or "jax"
        self.selection = dispatch.Selection(
            degree=max_degree,
            dim=self.dim,
            algorithm=composition_algorithm,
            backend=self.composition_implementation,
            providers=catalog.providers(providers),
        )
        if precision_mode is not None and precision_mode not in _PRECISION_MODES:
            raise ValueError(
                f"unknown precision_mode {precision_mode!r}; "
                f"expected one of {tuple(_PRECISION_MODES)} or None"
            )
        self.precision_mode = precision_mode
        if precision_mode == "mixed":
            dtype = trust_region.dtype if input_dtype is None else input_dtype
            if dtype != jnp.float32:
                raise ValueError(f"precision_mode='mixed' requires fp32 input, got {dtype}")

    @property
    def dim(self) -> int:
        return self.trust_region.shape[0]

    def add(self, a: TaylorEnclosure, b: TaylorEnclosure) -> TaylorEnclosure:
        """Returns the (possibly-truncated) sum of two TaylorEnclosures."""
        sum_ab = ipoly.add(a, b)
        return self._truncate_if_necessary(sum_ab)

    def arbitrary_bilinear(
        self,
        a: TaylorEnclosure,
        b: TaylorEnclosure,
        pairwise_bilinear: Callable[[IntervalInput, IntervalInput], IntervalInput],
        output_data_shape: tuple[int],
    ) -> TaylorEnclosure:
        """Applies an arbitrary bilinear operation to two TaylorEnclosures.

        Args:
          a: a TaylorEnclosure
          b: a TaylorEnclosure
          pairwise_batched_bilinear: a callable that takes parameters (u, v, p, q),
            and returns the result of applying some underlying operation 'bilinear'
            to various pairs of arguments, where the first argument is indexed by
            the last p dimensions of u, and the second argument is indexed by the
            last q dimensions of v.

            In the special case p=q=1,

                pairwise_batched_bilinear(u, v, 1, 1)[..., i, j]

                    == bilinear(u[..., i], v[..., j])  for all i, j.

            In the general case, for all tuples I = (i_1, i_2, ..., i_p), and
            J = (j_1, j_2, ..., j_q),

                pairwise_batched_bilinear(u, v, p, q)[(...,) + I + J]

                    == bilinear(u[(...,) + I], v[(...,) + J]) .

        Returns:
          a TaylorEnclosure c, such that for x-x0 in self.trust_region:

            arg_0 in a(x) and arg_1 in b(x) ==> bilinear(arg0, arg1) in c(x)

          where 'bilinear' is pairwise_batched_bilinear's underlying operation.
        """
        # Our goal is to compute a Taylor enclosure for bilinear(a, b), where:
        #
        #    a = sum_i <a[i], (x-x0)^i>
        #    b = sum_j <b[j], (x-x0)^j>
        #
        # Here, we use ^ to denote self.set_arithmetic.outer_power, and we use
        # <u, v> to denote self.set_arithmetic.tensordot(u, v, v.ndim).
        #
        # Using bilinearity, we can show:
        #
        #    bilinear(a, b)
        #        == sum_{i, j} bilinear(<a[i], (x-x0)^i>, <b[i], (x-x0)^j>).
        #
        # Thus, it suffices to compute a Taylor enclosure for each term, and then
        # sum those up.
        #
        # How do we compute a Taylor enclosure for each term?  It can be shown that:
        #
        #     bilinear(<a[i], (x-x0)^i>, <b[j], (x-x0)^j>)
        #     == bilinear(pairwise_batched_bilinear(a[i], b[j], i*x_ndim, j*x_ndim),
        #                 (x-x0)^(i+j)) .
        #
        # If i + j <= self.max_degree, we use simply use this formula to return
        # the coefficient for term (i, j).  Otherwise, we make use of the trust
        # region to enclose the left hand side in terms of (x-x0)^self.max_degree.
        self._validate_taylor_enclosure(a)
        self._validate_taylor_enclosure(b)
        bil_result_polynomial = ipoly.arbitrary_bilinear(
            a, b, pairwise_bilinear, output_data_shape=output_data_shape
        )
        return self._truncate_if_necessary(bil_result_polynomial)

    def divide(self, a: TaylorEnclosure, b: TaylorEnclosure) -> TaylorEnclosure:
        raise NotImplementedError("Division is not yet implemented.")

    def compute_dtype(self, storage_dtype):
        """Resolve arithmetic precision for the operand being planned."""
        if self.precision_mode is None or self.selection.backend == "jax":
            return storage_dtype
        expected, compute = _PRECISION_MODES[self.precision_mode]
        if storage_dtype != expected:
            raise ValueError(
                f"precision_mode={self.precision_mode!r} requires {jnp.dtype(expected)} "
                f"storage, got {storage_dtype}"
            )
        return compute

    def value_range(self, enclosure):
        """Polynomial-derived value range when no independent interval is available."""
        result = ipoly.enclose_in_trust_region(enclosure, self.trust_region, 0).interval_coeffs[0]
        return interval_arithmetic.from_endpoints(*interval_arithmetic.endpoints(result))

    def get_elementwise_fun(
        self,
        primitive: str,
        *,
        params: catalog.Params = (),
        query_region: IntervalRep | None = None,
        return_intermediate: bool = False,
    ) -> Callable:
        """Elementwise catalog primitive on TaylorEnclosures, planned by primitives.dispatch.

        params are its static parameters; with query_region, coefficients are
        [C,B,...] and the region [B,D]. return_intermediate also propagates the
        provider's value range; Warp returns it from the composition kernel.
        """

        def func(arg_enclosure: TaylorEnclosure, arg_trust_region: IntervalRep | None = None):
            self._validate_taylor_enclosure(arg_enclosure)
            region = self.trust_region if query_region is None else query_region
            for name, value in (("Region", region), ("Supplied value range", arg_trust_region)):
                if value is not None:
                    interval_arithmetic.validate(value)
                    if value.dtype != arg_enclosure.dtype:
                        raise TypeError(f"{name} must have the coefficient dtype")
            if arg_enclosure.interval_coeffs.dtype != arg_enclosure.dtype:
                raise TypeError("Fixed and interval coefficients must share a dtype")
            if (
                arg_trust_region is not None
                and jnp.broadcast_shapes(arg_trust_region.shape, arg_enclosure.data_shape)
                != arg_enclosure.data_shape
            ):
                raise ValueError("Supplied value range must broadcast to the polynomial data shape")
            selected = dispatch.plan(
                primitive,
                arg_enclosure,
                self.selection,
                params,
                compute_dtype=self.compute_dtype(arg_enclosure.dtype),
            )
            enclosure, image = selected.launch(
                arg_enclosure,
                region,
                arg_trust_region,
                batched=query_region is not None,
                return_value_range=return_intermediate,
            )
            self._validate_taylor_enclosure(enclosure)
            return IntermediateEnclosure(enclosure, image) if return_intermediate else enclosure

        return func

    def multiply(
        self,
        a: TaylorEnclosure,
        b: TaylorEnclosure,
    ) -> TaylorEnclosure:
        """Returns elementwise product of two TaylorEnclosures.

        A point operand scales the other. Otherwise JAX uses the generic
        polynomial product; Warp implementations multiply in one kernel and
        raise for operands the kernel does not support.
        """
        self._validate_taylor_enclosure(a)
        self._validate_taylor_enclosure(b)
        for point, poly in ((a, b), (b, a)):
            if (
                point.num_coeffs == point.num_real_coeffs == 1
                and jnp.broadcast_shapes(point.data_shape, poly.data_shape) == poly.data_shape
            ):
                return ipoly.scalar_multiply(poly, point.real_coeffs[0])
        if self.composition_implementation != "jax":
            if not self._warp_product(a, b):
                raise NotImplementedError(
                    f"No {self.composition_implementation} product at degree {self.max_degree}, "
                    f"dimension {self.dim}, precision_mode {self.precision_mode!r} for layouts "
                    f"{(a.num_real_coeffs, a.num_interval_coeffs)} and "
                    f"{(b.num_real_coeffs, b.num_interval_coeffs)} (see supported_product)"
                )
            from jnp_bounds.warp_kernels.api import multiply_enclosures

            return multiply_enclosures(a, b, self.trust_region, degree=self.max_degree)
        product = ipoly.multiply_interval_polynomials(a, b)
        return self._truncate_if_necessary(product)

    def _warp_product(self, a: TaylorEnclosure, b: TaylorEnclosure) -> bool:
        from jnp_bounds.warp_kernels.api import supported_product

        compute = self.compute_dtype(a.dtype)
        return jnp.dtype(compute) == jnp.dtype(a.dtype) and supported_product(a, b, self.max_degree)

    def negative(self, a: TaylorEnclosure) -> TaylorEnclosure:
        """Returns the negative of a TaylorEnclosure."""
        self._validate_taylor_enclosure(a)
        return MixedIntervalPolynomial(
            real_coeffs=-a.real_coeffs,
            interval_coeffs=interval_arithmetic.negative(a.interval_coeffs),
            dim=a.dim,
            basis=a.basis,
        )

    def subtract(self, a: TaylorEnclosure, b: TaylorEnclosure) -> TaylorEnclosure:
        self._validate_taylor_enclosure(a)
        self._validate_taylor_enclosure(b)
        return self.add(a, self.negative(b))

    def _truncate_if_necessary(self, a: MixedIntervalPolynomial) -> TaylorEnclosure:
        return ipoly.enclose_in_trust_region(a, self.trust_region, self.max_degree)

    def _validate_taylor_enclosure(self, a: TaylorEnclosure):
        if a.dim != self.dim:
            raise ValueError(f"Polynomial dimension {a.dim} does not match arithmetic {self.dim}")
        degree_a = a.degree
        if degree_a > self.max_degree:
            raise ValueError((degree_a, self.max_degree, a))


def map_over_enclosure(
    a: TaylorEnclosure,
    fun: Callable[[jnp.ndarray], jnp.ndarray],
    *,
    interval_fun: Callable[[IntervalRep], IntervalRep] | None = None,
) -> TaylorEnclosure:
    """Map shape/index transforms, or an explicit native interval operation."""
    mapped_fun = jax.vmap(fun)
    new_interval_coeffs = (
        interval_arithmetic.map_structure(mapped_fun, a.interval_coeffs)
        if interval_fun is None
        else jax.vmap(interval_fun)(a.interval_coeffs)
    )
    if isinstance(new_interval_coeffs, ScalarRadius):
        new_interval_coeffs = interval_arithmetic.scalar_radius_compact(
            interval_arithmetic.scalar_radius_expand(new_interval_coeffs),
            vector_axis=-1 if new_interval_coeffs.ndim > 1 else None,
        )
    return MixedIntervalPolynomial(
        real_coeffs=mapped_fun(a.real_coeffs),
        interval_coeffs=new_interval_coeffs,
        dim=a.dim,
        basis=a.basis,
    )
