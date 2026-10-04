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

from collections.abc import Callable
from typing import Any, Literal, Protocol, cast

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import (
    DtypePolicy,
    ElementwiseTaylorEnclosure,
    IntervalInput,
    IntervalRep,
    MixedIntervalPolynomial,
    TaylorEnclosure,
    jax_NDArray,
)
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_coeff_len_to_degree_cache,
)

# Mixed-precision modes accepted by ``TaylorEnclosureArithmetic``:
#   "fp32"   storage = fp32, compute = fp32 (current fp32 path)
#   "mixed"  storage = fp32, compute = fp64 (per-thread arithmetic in fp64,
#                                           strictly tighter than "fp32"
#                                           at modest cost)
#   "fp64"   storage = fp64, compute = fp64 (current fp64 path)
# When ``precision_mode is None`` (the default), compute_dtype is chosen
# to match storage dtype — no behavioural change vs. pre-mixed-precision
# code.
_PRECISION_MODES = ("fp32", "mixed", "fp64")
_COMPOSITION_IMPLEMENTATIONS = ("jax", "warp", "warp_fused")
CompositionImplementation = Literal["jax", "warp", "warp_fused"]


class CompositionAlgorithm(Protocol):
    """Strategy for composing an outer and inner Taylor enclosure."""

    def __call__(
        self,
        arithmetic: "TaylorEnclosureArithmetic",
        elementwise_enclosure: ElementwiseTaylorEnclosure,
        arg_enclosure: TaylorEnclosure,
        dim_arg_enclosure: int,
    ) -> MixedIntervalPolynomial: ...


def _standard_composition_algorithm(
    arithmetic: "TaylorEnclosureArithmetic",
    elementwise_enclosure: ElementwiseTaylorEnclosure,
    arg_enclosure: TaylorEnclosure,
    dim_arg_enclosure: int,
) -> MixedIntervalPolynomial:
    return arithmetic.compose_standard_enclosures(
        elementwise_enclosure, arg_enclosure, dim_arg_enclosure
    )


def _resolve_compute_dtype(precision_mode: str | None, storage_dtype: Any) -> Any:
    """Map (precision_mode, storage_dtype) -> compute_dtype, validating combos.

    None and matching modes return ``storage_dtype`` (no-op refactor).
    "mixed" requires fp32 storage and returns fp64. Mode/dtype mismatches
    raise ValueError — no silent demotion (per the design doc).
    """
    is_f32 = jnp.issubdtype(storage_dtype, jnp.float32)
    is_f64 = jnp.issubdtype(storage_dtype, jnp.float64)
    if precision_mode is None:
        return storage_dtype
    if precision_mode == "fp32":
        if not is_f32:
            raise ValueError(f"precision_mode='fp32' requires fp32 input, got {storage_dtype}")
        return jnp.float32
    if precision_mode == "fp64":
        if not is_f64:
            raise ValueError(f"precision_mode='fp64' requires fp64 input, got {storage_dtype}")
        return jnp.float64
    if precision_mode == "mixed":
        if not is_f32:
            raise ValueError(
                f"precision_mode='mixed' requires fp32 storage; "
                f"got {storage_dtype}. Use 'fp64' for fp64-everywhere."
            )
        return jnp.float64
    raise ValueError(
        f"unknown precision_mode {precision_mode!r}; expected one of {_PRECISION_MODES} or None"
    )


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

    Example usage:
      import jax.numpy as jnp
      trust_region = (jnp.zeros((3,)), jnp.array([1, 2, 3]))
      arithmetic = TaylorEnclosureArithmetic(2, trust_region)
      arithmetic.power(
          TaylorEnclosure((0, 1),
          4
      )  # ==> quadratic TaylorEnclosure of x**4, valid for x in trust_region
    """

    composition_algorithm: CompositionAlgorithm
    composition_implementation: CompositionImplementation

    def __init__(
        self,
        max_degree: int,
        trust_region: IntervalRep,
        precision_mode: str | None = None,
        policy: DtypePolicy | None = None,
        composition_algorithm: CompositionAlgorithm | Literal["softplus_cheap"] | None = None,
        composition_implementation: CompositionImplementation | None = None,
    ):
        """Initializer.

        Args:
          max_degree: the maximum degree polynomial output by any of the functions
            in this class
          trust_region: an interval that contains x-x0 (not x!).
          composition_algorithm: mathematical composition strategy. Defaults to
            the standard algorithm. ``"softplus_cheap"`` specializes degree-two
            Softplus: cheap in 1D, secant transfer in higher dimensions, plus
            degree-three 1D inputs with fixed constant/linear/quadratic terms.
            Warp also specializes degree-one transfer in dimensions 1–3.
            Specialized Warp arithmetic uses native f32/f64 precision.
            JAX uses the standard path for unsupported cases. Warp raises
            NotImplementedError; legacy Warp kernels have been removed.
          composition_implementation: backend for the selected algorithm:
            ``"jax"``, ``"warp"``, or ``"warp_fused"``.
          precision_mode: one of "fp32", "mixed", "fp64", or None (default,
            compute_dtype = storage_dtype — no behavioural change). "mixed"
            is rejected by the optimized Warp kernels, which require matching
            storage and compute dtypes.
            Only used by Warp implementations; ignored by JAX.
          policy: dtype policy threaded through allocation sites in the bound
            walk. If None, derived from ``trust_region.dtype`` and
            ``precision_mode``.
        """
        self.max_degree = max_degree
        self.trust_region = trust_region
        if composition_implementation is None:
            composition_implementation = "jax"
        if composition_implementation not in _COMPOSITION_IMPLEMENTATIONS:
            raise ValueError(
                f"unknown composition_implementation {composition_implementation!r}; "
                f"expected one of {_COMPOSITION_IMPLEMENTATIONS}"
            )
        self.softplus_cheap = composition_algorithm == "softplus_cheap"
        if self.softplus_cheap:
            composition_algorithm = None
        if composition_algorithm is not None and not callable(composition_algorithm):
            raise TypeError("composition_algorithm must be callable")
        self.composition_algorithm = (
            _standard_composition_algorithm
            if composition_algorithm is None
            else composition_algorithm
        )
        self.composition_implementation = composition_implementation
        if precision_mode is not None and precision_mode not in _PRECISION_MODES:
            raise ValueError(
                f"unknown precision_mode {precision_mode!r}; "
                f"expected one of {_PRECISION_MODES} or None"
            )
        self.precision_mode = precision_mode
        if policy is None:
            policy = DtypePolicy.from_x0(trust_region, precision_mode)
        self.policy = policy

    @property
    def dim(self) -> int:
        # return self.trust_region.shape[-1]
        return self.trust_region.shape[0]

    def add(self, a: TaylorEnclosure, b: TaylorEnclosure) -> TaylorEnclosure:
        """Returns the (possibly-truncated) sum of two TaylorEnclosures."""
        sum_ab = ipoly.add(a, b, self.dim)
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
            a, b, pairwise_bilinear, output_data_shape=output_data_shape, dim=self.dim
        )
        return self._truncate_if_necessary(bil_result_polynomial)

    def compose_enclosures(
        self,
        elementwise_enclosure: ElementwiseTaylorEnclosure,
        arg_enclosure: TaylorEnclosure,
        dim_arg_enclosure: int,
    ) -> MixedIntervalPolynomial:
        """Compose enclosures using the configured mathematical strategy."""
        self._validate_taylor_enclosure(arg_enclosure)
        if dim_arg_enclosure != self.dim:
            raise ValueError((dim_arg_enclosure, self.dim))
        return self.composition_algorithm(
            self, elementwise_enclosure, arg_enclosure, dim_arg_enclosure
        )

    def compose_standard_enclosures(
        self,
        elementwise_enclosure: ElementwiseTaylorEnclosure,
        arg_enclosure: TaylorEnclosure,
        dim_arg_enclosure: int,
    ) -> MixedIntervalPolynomial:
        """Existing polynomial-composition algorithm and its implementations."""
        self._validate_taylor_enclosure(arg_enclosure)
        if dim_arg_enclosure != self.dim:
            raise ValueError((dim_arg_enclosure, self.dim))

        if self.composition_implementation != "jax":
            raise NotImplementedError("Generic Warp polynomial composition was removed; select JAX")

        return ipoly.compose_polynomials(
            elementwise_enclosure,
            arg_enclosure,
            dim_arg_enclosure,
        )

    def divide(self, a: TaylorEnclosure, b: TaylorEnclosure) -> TaylorEnclosure:
        raise NotImplementedError("Division is not yet implemented.")

    def get_elementwise_fun(
        self,
        get_elementwise_enclosure: Callable[[jax_NDArray, IntervalRep, int], TaylorEnclosure],
        *,
        query_region: IntervalRep | None = None,
    ) -> Callable[[TaylorEnclosure, IntervalRep | None], TaylorEnclosure]:
        """Returns elementwise function that inputs/output TaylorEnclosures."""

        def func(
            arg_enclosure: TaylorEnclosure, arg_trust_region: IntervalRep | None = None
        ) -> TaylorEnclosure:
            self._validate_taylor_enclosure(arg_enclosure)

            from jnp_bounds.primitive_enclosures import softplus_enclosure

            if (
                self.softplus_cheap
                and get_elementwise_enclosure is softplus_enclosure
                and self.composition_implementation != "jax"
                and arg_enclosure.basis == "monomial"
            ):
                from jnp_bounds.warp_kernels.api import (
                    compose_enclosure,
                    supported_composition_layouts,
                )

                layout = (arg_enclosure.num_real_coeffs, arg_enclosure.num_interval_coeffs)
                if layout in supported_composition_layouts(self.dim, self.max_degree):
                    return compose_enclosure(
                        arg_enclosure,
                        self.trust_region if query_region is None else query_region,
                        degree=self.max_degree,
                        batched=query_region is not None,
                        fused=self.composition_implementation == "warp_fused",
                        compute_dtype=_resolve_compute_dtype(
                            self.precision_mode, arg_enclosure.dtype
                        ),
                    )

            if (
                self.softplus_cheap
                and get_elementwise_enclosure is softplus_enclosure
                and self.composition_implementation == "jax"
                and self.max_degree == 3
                and self.dim == 1
                and arg_enclosure.basis == "monomial"
                and arg_enclosure.num_real_coeffs == 3
                and arg_enclosure.num_interval_coeffs in (0, 1)
            ):
                from jnp_bounds._softplus_composition import compose_softplus_cubic

                return compose_softplus_cubic(
                    arg_enclosure, self.trust_region, get_elementwise_enclosure, arg_trust_region
                )

            use_softplus_cheap = (
                self.composition_implementation == "jax"
                and self.softplus_cheap
                and get_elementwise_enclosure is softplus_enclosure
                and self.max_degree == 2
                and arg_enclosure.num_real_coeffs == self.dim + 1
                and (
                    arg_enclosure.num_interval_coeffs == self.dim * (self.dim + 1) // 2
                    or (
                        arg_enclosure.num_interval_coeffs == 0
                        and (self.dim > 1 or self.composition_implementation != "jax")
                    )
                )
                and arg_enclosure.basis == "monomial"
            )
            if query_region is not None and not use_softplus_cheap:
                raise NotImplementedError(
                    "Batched Warp requires specialized Softplus: degree 1/2 in 1–3D or degree 3 in 1D"
                )
            if use_softplus_cheap:
                from jnp_bounds._softplus_composition import (
                    compose_softplus_cheap,
                    compose_softplus_secant,
                    softplus_cheap_argument_range,
                )

                if self.dim > 1:
                    # A supplied full-value range cannot replace the linear-path
                    # domain needed by the secant decomposition. Recompute both.
                    return compose_softplus_secant(
                        arg_enclosure, self.trust_region, get_elementwise_enclosure
                    )

                elemental_region = softplus_cheap_argument_range(
                    arg_enclosure, self.trust_region, arg_trust_region
                )
                x0 = arg_enclosure.real_coeffs[0]
                elementwise_enclosure = jax.vmap(
                    get_elementwise_enclosure, in_axes=(0, 0, None), out_axes=1
                )(x0, elemental_region, self.max_degree)
                return compose_softplus_cheap(
                    cast(ElementwiseTaylorEnclosure, elementwise_enclosure),
                    arg_enclosure,
                    self.trust_region,
                )

            if self.composition_implementation != "jax":
                raise NotImplementedError(
                    "Warp supports only optimized Softplus with composition_algorithm="
                    "'softplus_cheap': degree 1/2 in 1–3D, degree 3 in 1D, "
                    "and supported monomial coefficient layouts"
                )

            if arg_trust_region is None:
                # TODO: CPU fusion of this range into Softplus can trigger LLVM
                # onlyFirstLaneUsed compile blowups; static monomials/point products
                # did not fix it. See scratch_space/static_range_probe.md.
                degree_0_enclosure = ipoly.enclose_in_trust_region(
                    arg_enclosure, self.trust_region, 0
                )
                if (
                    degree_0_enclosure.num_real_coeffs != 0
                    or degree_0_enclosure.num_interval_coeffs != 1
                ):
                    raise ValueError(degree_0_enclosure)
                arg_trust_region = degree_0_enclosure.interval_coeffs[0]
            x0 = arg_enclosure[0]
            if interval_arithmetic.is_interval(x0):
                x0 = interval_arithmetic.endpoints(x0)[0]
            if arg_trust_region.ndim == 0:
                raise ValueError(
                    arg_trust_region.ndim
                )  # x0 is a scalar, need to implement without vmap
            else:
                # axis 0 is the coefficient axis of the polynomial, so we vmap over axis 1 else the coefficents get mixed up
                elementwise_enclosure = jax.vmap(
                    get_elementwise_enclosure, in_axes=(0, 0, None), out_axes=1
                )(x0, arg_trust_region, self.max_degree)
                elementwise_enclosure = cast(ElementwiseTaylorEnclosure, elementwise_enclosure)
                # compose enclosures handles vmap internally (might change it in the future to be consistent with other functions)
                composition_enclosure = self.compose_enclosures(
                    elementwise_enclosure, arg_enclosure, self.dim
                )
                # composition_enclosure = jax.vmap(self.compose_enclosures, in_axes=(1, 1, None), out_axes=1)(elementwise_enclosure, arg_enclosure, self.dim)
                return jax.vmap(self._truncate_if_necessary, in_axes=(1,), out_axes=(1))(
                    composition_enclosure
                )

        return func

    def multiply(
        self,
        a: TaylorEnclosure,
        b: TaylorEnclosure,
    ) -> TaylorEnclosure:
        """Returns elementwise product of two TaylorEnclosures."""
        self._validate_taylor_enclosure(a)
        self._validate_taylor_enclosure(b)
        product = ipoly.multiply_interval_polynomials(a, b, self.dim)
        return self._truncate_if_necessary(product)

    def negative(self, a: TaylorEnclosure) -> TaylorEnclosure:
        """Returns the negative of a TaylorEnclosure."""
        self._validate_taylor_enclosure(a)
        return MixedIntervalPolynomial.create(
            real_coeffs=-a.real_coeffs,
            interval_coeffs=interval_arithmetic.negative(a.interval_coeffs),
        )

    def power(self, a: TaylorEnclosure, p: float) -> TaylorEnclosure:
        """Returns a TaylorEnclosure for a**p, of degree <= self.max_degree."""
        self._validate_taylor_enclosure(a)
        if p >= 0 and p.is_integer():
            result = ipoly.integer_power(a, round(p), self.dim)
            return self._truncate_if_necessary(result)
        else:
            raise NotImplementedError("Non-integer powers are not yet implemented.")

    def subtract(self, a: TaylorEnclosure, b: TaylorEnclosure) -> TaylorEnclosure:
        self._validate_taylor_enclosure(a)
        self._validate_taylor_enclosure(b)
        return self.add(a, self.negative(b))

    def _truncate_if_necessary(self, a: MixedIntervalPolynomial) -> TaylorEnclosure:
        return ipoly.enclose_in_trust_region(a, self.trust_region, self.max_degree)

    def _validate_taylor_enclosure(self, a: TaylorEnclosure):
        degree_a = dim_coeff_len_to_degree_cache[(self.dim, a.num_coeffs)]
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
    return MixedIntervalPolynomial.create(
        real_coeffs=mapped_fun(a.real_coeffs), interval_coeffs=new_interval_coeffs
    )
