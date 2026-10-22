"""Core types used in this package."""

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol, Union, cast, runtime_checkable

import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, Num, UInt

from jnp_bounds.polynomial_layout import layout_from_coeff_len

jax_NDArray = Num[Array, "*any"]
jax_IndexArray = UInt[Array, "*any"]
jax_NDMatrix = Num[Array, "*any"]
Number = float | int
Numeric = Number | jax_NDArray
IntervalInput = Union["IntervalRep", jax_NDArray]
IndexInput = int | slice | jax_IndexArray
Axis = int | Sequence[int] | None


# ─── Dtype policy ─────────────────────────────────────────────────────
#
# Single source of truth for storage/compute dtypes through the bound
# walk. Construct once at the bound-fun entry; thread through allocation
# sites via the `arithmetic` object; all `jnp.zeros`/`jnp.array([])`
# inside the walk go through `.zeros()`/`.empty()` instead of bare jax
# calls. This kills the `jnp.array([])` → fp64 leak class under
# x64=True by construction.


@dataclasses.dataclass(frozen=True)
class DtypePolicy:
    """Storage and compute dtypes for the bound walk.

    storage_dtype: dtype of arrays held between bound-walk steps and
        passed to/from warp kernels. fp32 in mixed mode, fp32/fp64
        otherwise.
    compute_dtype: dtype of in-register arithmetic inside warp compose
        kernels. fp64 in mixed mode (with fp32 storage), else equals
        storage_dtype.
    """

    storage_dtype: jnp.dtype
    compute_dtype: jnp.dtype

    def zeros(self, shape) -> jnp.ndarray:
        return jnp.zeros(shape, dtype=self.storage_dtype)

    def empty(self) -> jnp.ndarray:
        return jnp.array([], dtype=self.storage_dtype)

    def array(self, val) -> jnp.ndarray:
        return jnp.asarray(val, dtype=self.storage_dtype)

    def cast_compute(self, x: jnp.ndarray) -> jnp.ndarray:
        return x.astype(self.compute_dtype)

    def cast_storage(self, x: jnp.ndarray) -> jnp.ndarray:
        return x.astype(self.storage_dtype)

    @classmethod
    def from_x0(
        cls, x0: "jnp.ndarray | IntervalRep", precision_mode: str | None = None
    ) -> "DtypePolicy":
        """Build a policy from x0's dtype + the precision_mode flag.

        precision_mode='mixed' → storage=x0.dtype (must be fp32),
        compute=fp64. Else storage=compute=x0.dtype.
        """
        storage = jnp.dtype(x0.dtype)
        if precision_mode == "mixed":
            if storage != jnp.dtype(jnp.float32):
                raise ValueError(f"precision_mode='mixed' requires fp32 input; got {storage}")
            compute = jnp.dtype(jnp.float64)
        else:
            compute = storage
        return cls(storage_dtype=storage, compute_dtype=compute)


# ─── Polynomial-basis tag ─────────────────────────────────────────────
#
# Reserved string-typed enum carried on `MixedIntervalPolynomial`. Only
# "monomial" is implemented today; the tag exists so future Bernstein /
# Chebyshev impls can register parallel compose kernels keyed on basis
# without disturbing the monomial path.

PolynomialBasis = Literal["monomial", "bernstein", "chebyshev"]


# ─── Structural protocols ─────────────────────────────────────────────
#
# Document the bound walk's data contract via mypy-checkable protocols.
# `Interval` (below) and `MixedIntervalPolynomial` (below) satisfy these
# structurally without inheritance; future representations slot in by
# implementing the same shape.


@runtime_checkable
class IntervalRep(Protocol):
    """Storage-independent interval tensor, separately registered as a JAX pytree.

    Native arithmetic and endpoint conversion belong to its registered backend
    in ``interval_arithmetic``. No endpoint storage is required by this contract.

    Dynamic leaves share the logical dtype. Aligned representations also share
    the logical shape; compact representations document their storage axes and
    validate them in their backend. Leading query/coefficient vmaps preserve
    those axes; mapping a compressed vector axis requires an aligned view.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> jnp.dtype: ...

    @property
    def ndim(self) -> int: ...

    def __getitem__(self, idx: Any) -> "IntervalRep": ...

    def tree_flatten(self) -> tuple[Any, Any]: ...

    @classmethod
    def tree_unflatten(cls, aux_data: Any, children: Any) -> "IntervalRep": ...


class PolynomialEnclosureRep(Protocol):
    """Polynomial enclosure: real coefficients, interval-valued
    coefficients, plus a basis tag for dispatch. Satisfied
    structurally by `MixedIntervalPolynomial`.
    """

    real_coeffs: jax_NDArray
    interval_coeffs: "IntervalRep"
    basis: PolynomialBasis


# An interval is represented as a pair (a, b) of jax arrays of the same shape.
# It represents the set of jnp arrays {x: a <= x <= b}, where the inequalities
# are elementwise.
@register_pytree_node_class
class Interval:
    """
    Represents an interval [lower, upper].

    This class is a JAX Pytree, making it compatible with jit, grad, vmap, etc.
    """

    def __init__(self, lower: jax_NDArray, upper: jax_NDArray):
        self.lower = lower
        self.upper = upper

    def __repr__(self):
        # Use a context manager to temporarily set numpy print options for clarity
        with jnp.printoptions(precision=3, suppress=True):
            return f"Interval(lower={self.lower},\n         upper={self.upper})"

    # --- JAX PyTree registration methods ---
    def tree_flatten(self):
        """Specifies how to flatten the class for JAX."""
        children = (self.lower, self.upper)  # The JAX-traceable attributes
        aux_data = None  # Static data (e.g., config)
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jax_NDArray, jax_NDArray]):
        """Specifies how to re-create the class from flattened data."""
        # Create a blank instance of the class
        obj = cls.__new__(cls)
        # Manually set the attributes
        obj.lower = children[0]
        obj.upper = children[1]

        return obj

    @property
    def width(self):
        """Returns the width of the interval."""
        return self.upper - self.lower

    @property
    def shape(self):
        """Returns the shape of the interval."""
        return self.lower.shape

    @property
    def ndim(self):
        """Returns the number of dimensions of the interval."""
        return self.lower.ndim

    @property
    def dtype(self):
        return self.lower.dtype

    def __getitem__(self, idx: Any) -> "Interval":
        """Supports indexing and slicing."""
        return Interval(self.lower[idx], self.upper[idx])

    def at_set(self, idx: int | slice, value: "Interval") -> "Interval":
        """Functional equivalent of __setitem__: returns a new Interval with updated elements."""
        new_lower = self.lower.at[idx].set(value.lower)
        new_upper = self.upper.at[idx].set(value.upper)
        return Interval(lower=new_lower, upper=new_upper)

    def reshape(self, *shape: int) -> "Interval":
        """Returns a reshaped copy of the interval."""
        return Interval(self.lower.reshape(*shape), self.upper.reshape(*shape))


@register_pytree_node_class
class MidpointRadius:
    """Interval {x: |x-midpoint| <= radius}, with aligned array leaves.

    Radius is nonnegative. A finite midpoint and infinite radius denote the
    whole real line; NaN denotes invalid input. Numerical conversion and
    arithmetic belong to interval_arithmetic, not to this storage object.
    """

    def __init__(self, midpoint: jax_NDArray, radius: jax_NDArray):
        self.midpoint, self.radius = midpoint, radius

    def tree_flatten(self):
        return (self.midpoint, self.radius), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)

    @property
    def shape(self):
        return self.midpoint.shape

    @property
    def dtype(self):
        return self.midpoint.dtype

    @property
    def ndim(self):
        return self.midpoint.ndim

    def __getitem__(self, index):
        return type(self)(self.midpoint[index], self.radius[index])


@register_pytree_node_class
class ScalarRadius:
    """Equal-radius box with one radius per vector, independent of leading axes.

    By default midpoint has shape ``(..., D)`` and radius ``(..., 1)``.
    ``vector_axis=None`` represents scalar-valued batches without grouping any
    query/coefficient axis. Otherwise vector_axis is a negative axis index;
    the corresponding radius dimension is one. Leading-axis vmap works
    directly. Expand to aligned storage before mapping the vector axis.
    Constructors accept JAX reconstruction placeholders; use ``ia.validate``
    to check storage shapes at public boundaries.
    """

    def __init__(self, midpoint, radius, vector_axis=-1):
        if hasattr(midpoint, "dtype") and hasattr(midpoint, "shape"):
            # Python scalars adopt the storage dtype. Array scalar casts use
            # the interval backend's directed correction when narrowing.
            radius = (
                jnp.asarray(radius, dtype=midpoint.dtype)
                if isinstance(radius, (int, float))
                else jnp.asarray(radius)
            )
            if radius.ndim == 0 and radius.dtype != midpoint.dtype:
                from jnp_bounds.interval_arithmetic import _scalar_radius_cast

                radius = _scalar_radius_cast(radius, midpoint.dtype)
            if radius.ndim == 0 and midpoint.ndim:
                shape = list(midpoint.shape)
                if vector_axis is not None and -midpoint.ndim <= vector_axis < midpoint.ndim:
                    shape[vector_axis] = 1
                radius = jnp.broadcast_to(radius, tuple(shape))
        self.midpoint, self.radius = midpoint, radius
        ndim = getattr(midpoint, "ndim", None)
        if ndim == 0:
            vector_axis = None
        elif ndim is not None and vector_axis is not None and -ndim <= vector_axis < ndim:
            vector_axis = vector_axis % ndim - ndim
        self.vector_axis = vector_axis

    def tree_flatten(self):
        return (self.midpoint, self.radius), self.vector_axis

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = cls.__new__(cls)
        obj.midpoint, obj.radius = children
        obj.vector_axis = aux_data
        return obj

    @property
    def shape(self):
        return self.midpoint.shape

    @property
    def dtype(self):
        return self.midpoint.dtype

    @property
    def ndim(self):
        return self.midpoint.ndim

    def __getitem__(self, index):
        from jnp_bounds.interval_arithmetic import scalar_radius_compact

        midpoint = self.midpoint[index]
        radius = jnp.broadcast_to(self.radius, self.shape)[index]
        axis = self.vector_axis
        if axis is not None:
            # Basic indexing tracks the vector axis exactly. Advanced indexing
            # keeps aligned radii rather than merging independent batch entries.
            indices = index if isinstance(index, tuple) else (index,)

            def scalar_index(x):
                return isinstance(x, int) or (
                    getattr(x, "ndim", None) == 0 and jnp.issubdtype(x.dtype, jnp.integer)
                )

            if any(
                not (x is None or x is Ellipsis or isinstance(x, slice) or scalar_index(x))
                for x in indices
            ):
                axis = None
            else:
                consumed = sum(x is not None and x is not Ellipsis for x in indices)
                expanded = []
                for x in indices:
                    if x is Ellipsis:
                        expanded.extend([slice(None)] * (self.ndim - consumed))
                    else:
                        expanded.append(x)
                if not any(x is Ellipsis for x in indices):
                    expanded.extend([slice(None)] * (self.ndim - consumed))
                source, target, selected = 0, 0, None
                for x in expanded:
                    if x is None:
                        target += 1
                        continue
                    if source == axis % self.ndim and not scalar_index(x):
                        selected = target
                    source += 1
                    target += not scalar_index(x)
                axis = None if selected is None else selected - midpoint.ndim
        return scalar_radius_compact(MidpointRadius(midpoint, radius), vector_axis=axis)


@register_pytree_node_class
class MixedIntervalPolynomial:
    """
    A class representing a polynomial with a mix of fixed and interval coefficients.

    This class is designed to efficiently handle polynomials where some coefficients are fixed
    by not waisting memory on zero-width intervals. It is registered as a pytree node class to
    integrate seamlessly with JAX's functional programming model (jit, vmap, grad, etc.).

    The coefficient axis is always zero. For explicit query batches, each
    coefficient has shape ``(B, *output_shape)``: arrays are ``[C, B, ...]``.
    Single-query arithmetic operates on ``[C, *output_shape]`` by mapping B
    with ordinary ``vmap(in_axes=1, out_axes=1)``.

    Assume a single coeff has a shape t = (n1, ..., nk)
    Attributes:
        real_coeffs: jnp.ndarray of shape (m, *t) where m is the number of fixed coefficients.
            These are the fixed coefficients of the polynomial.
        interval_coeffs: Interval of shape (l, *t) where l is the number of interval coefficients.
            These are the interval coefficients of the polynomial.
    """

    # Define attributes for type checker
    real_coeffs: jax_NDArray
    interval_coeffs: IntervalRep
    basis: PolynomialBasis

    def __init__(
        self,
        real_coeffs: jax_NDArray,
        interval_coeffs: IntervalRep,
        basis: PolynomialBasis = "monomial",
    ):
        self.real_coeffs = real_coeffs
        if (
            isinstance(interval_coeffs, ScalarRadius)
            and getattr(interval_coeffs.midpoint, "ndim", None) == 1
            and interval_coeffs.vector_axis is not None
        ):
            interval_coeffs = ScalarRadius(
                interval_coeffs.midpoint,
                jnp.broadcast_to(interval_coeffs.radius, interval_coeffs.shape),
                vector_axis=None,
            )
        self.interval_coeffs = interval_coeffs
        self.basis = basis

    def __repr__(self):
        # Use a context manager to temporarily set numpy print options for clarity
        with jnp.printoptions(precision=3, suppress=True):
            return (
                f"MixedIntervalPolynomial(real_coeffs={self.real_coeffs}, "
                f"interval_coeffs={self.interval_coeffs}, basis={self.basis!r})"
            )

    # --- JAX PyTree registration methods ---
    def tree_flatten(self):
        """Specifies how to flatten the class for JAX. ``basis`` is a
        static string tag, carried as auxiliary data (not a child)."""
        children = (self.real_coeffs, self.interval_coeffs)
        aux_data = {"basis": self.basis}
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children: tuple[jax_NDArray, IntervalRep]):
        """Recreate from flattened data. Tolerates older pickles with
        aux_data=None by defaulting basis to 'monomial'."""
        basis = "monomial"
        if isinstance(aux_data, dict):
            basis = aux_data.get("basis", "monomial")
        basis = cast(PolynomialBasis, basis)
        # Order must match tree_flatten
        return cls(real_coeffs=children[0], interval_coeffs=children[1], basis=basis)

    @property
    def num_coeffs(self) -> int:
        return self.real_coeffs.shape[0] + self.interval_coeffs.shape[0]

    @property
    def num_real_coeffs(self) -> int:
        return self.real_coeffs.shape[0]

    @property
    def num_interval_coeffs(self) -> int:
        return self.interval_coeffs.shape[0]

    def __getitem__(self, idx: int) -> jax_NDArray | IntervalRep:
        if not (-self.num_coeffs < idx < self.num_coeffs):
            raise IndexError("Coefficient index out of range.")
        if idx < 0:
            idx = self.num_coeffs + idx
        if idx < self.num_real_coeffs:
            return self.real_coeffs[idx]
        else:
            return self.interval_coeffs[idx - self.num_real_coeffs]

    def degree(self, dim: int) -> int:
        return layout_from_coeff_len(self.basis, dim, self.num_coeffs).degree

    def exponents(self, dim: int) -> jax_NDArray:
        return layout_from_coeff_len(self.basis, dim, self.num_coeffs).exponents_jnp[0]

    @property
    def data_shape(self) -> tuple[int, ...]:
        if self.num_real_coeffs > 0:
            return self.real_coeffs[0].shape
        else:
            return self.interval_coeffs[0].shape

    @property
    def dtype(self):
        if self.num_real_coeffs > 0:
            return self.real_coeffs.dtype
        else:
            return self.interval_coeffs.dtype

    @classmethod
    def create(
        cls,
        real_coeffs: jax_NDArray,
        interval_coeffs: IntervalRep,
        dim: int | None = None,
        basis: PolynomialBasis = "monomial",
    ):
        coeff_len = real_coeffs.shape[0] + interval_coeffs.shape[0]
        if dim is not None:
            layout_from_coeff_len(basis, dim, coeff_len)
        return cls(real_coeffs=real_coeffs, interval_coeffs=interval_coeffs, basis=basis)


# Type aliases for documentation. Both resolve to MixedIntervalPolynomial;
# previously these were `NewType` wrappers, but NewType has no runtime
# semantics — every call site had to write `TaylorEnclosure(mip)` as a
# no-op wrap, which added clutter without adding any check. The aliases
# stay as names so type annotations like `: TaylorEnclosure` keep
# documenting intent; constructions go through `MixedIntervalPolynomial`
# directly.
ElementwiseTaylorEnclosure = MixedIntervalPolynomial
TaylorEnclosure = MixedIntervalPolynomial

# Type for functions that generate enclosures for primitive elementwise
# functions. The callable takes arguments x0, trust_region, and degree,
# and returns an ElementwiseTaylorEnclosure (see primitives.catalog.jax_elemental).
ElementwiseEnclosureGeneratingFunction = Callable[
    [jnp.ndarray, IntervalRep, int], ElementwiseTaylorEnclosure
]


@register_pytree_node_class
class IntermediateEnclosure:
    """An enclosure for some intermediate variable in a Jaxpr expression."""

    enclosure: TaylorEnclosure
    trust_region: IntervalRep | None = None

    def __init__(self, enclosure: TaylorEnclosure, trust_region: IntervalRep | None = None):
        self.enclosure = enclosure
        self.trust_region = trust_region

    def is_constant(self) -> bool:
        """Returns whether self.enclosure represents a constant value."""
        return self.enclosure.num_coeffs == 1

    def constant_value(self) -> IntervalInput:
        if not self.is_constant():
            raise ValueError()
        else:
            return self.enclosure[0]

    def tree_flatten(self):
        children = (self.enclosure, self.trust_region)
        aux_data = None
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[TaylorEnclosure, IntervalRep | None]):
        enclosure, trust_region = children
        return cls(enclosure=enclosure, trust_region=trust_region)

    @classmethod
    def create(cls, enclosure: TaylorEnclosure, trust_region: IntervalRep | None = None):
        return cls(enclosure=enclosure, trust_region=trust_region)


# A pushforward function for an underlying primitive with K inputs and N
# outputs takes K IntermediateEnclosure as arguments, plus kwargs for any
# parameters the primitive has, and returns a tuple of N TaylorEnclosures (or
# in the special case N=1, a single TaylorEnclosure rather than a tuple).
PushforwardFunction = Callable[..., TaylorEnclosure | tuple[TaylorEnclosure, ...]]
