"""Core types used in this package."""
from typing import NewType, Union, Optional, Callable, Sequence, Tuple
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache, dim_coeff_len_to_degree_cache
from jax.tree_util import register_pytree_node_class
import jax.numpy as jnp
from jaxtyping import Array, Num, UInt


jax_NDArray = Num[Array, "*any"]
jax_IndexArray = UInt[Array, "*any"]
jax_NDMatrix = Num[Array, "m n"]
Number = Union[float, int]
Numeric = Union[Number, jax_NDArray]
IntervalInput = Union['Interval', jax_NDArray]
IndexInput = Union[int, slice, jax_IndexArray]
Axis = Union[int, Sequence[int], None]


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
        children = (self.lower, self.upper) # The JAX-traceable attributes
        aux_data = None                     # Static data (e.g., config)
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
    
    def __getitem__(self, idx: Union[int, slice]) -> 'Interval':
        """Supports indexing and slicing."""
        return Interval(self.lower[idx], self.upper[idx])
    
    def at_set(self, idx: Union[int, slice], value: 'Interval') -> 'Interval':
        """Functional equivalent of __setitem__: returns a new Interval with updated elements."""
        new_lower = self.lower.at[idx].set(value.lower)
        new_upper = self.upper.at[idx].set(value.upper)
        return Interval(lower=new_lower, upper=new_upper)
    
    def reshape(self, *shape: int) -> 'Interval':
        """Returns a reshaped copy of the interval."""
        return Interval(self.lower.reshape(*shape), self.upper.reshape(*shape))

    
def to_interval(x: IntervalInput) -> 'Interval':
    """Converts a numeric type to a point Interval."""
    if isinstance(x, Interval):
        return x
    return Interval(x, x)


@register_pytree_node_class
class MixedIntervalPolynomial:
    """
    A class representing a polynomial with a mix of fixed and interval coefficients.

    This class is designed to efficiently handle polynomials where some coefficients are fixed
    by not waisting memory on zero-width intervals. It is registered as a pytree node class to
    integrate seamlessly with JAX's functional programming model (jit, vmap, grad, etc.).

    Assume a single coeff has a shape t = (n1, ..., nk)
    Attributes:
        real_coeffs: jnp.ndarray of shape (m, *t) where m is the number of fixed coefficients.
            These are the fixed coefficients of the polynomial.
        interval_coeffs: Interval of shape (l, *t) where l is the number of interval coefficients.
            These are the interval coefficients of the polynomial.
    """
    # Define attributes for type checker
    real_coeffs: jax_NDArray
    interval_coeffs: Interval

    def __init__(self, real_coeffs: jax_NDArray, interval_coeffs: Interval):
        self.real_coeffs = real_coeffs
        self.interval_coeffs = interval_coeffs

    def __repr__(self):
        # Use a context manager to temporarily set numpy print options for clarity
        with jnp.printoptions(precision=3, suppress=True):
            return (f"MixedIntervalPolynomial(real_coeffs={self.real_coeffs}, interval_coeffs={self.interval_coeffs})")

    # --- JAX PyTree registration methods ---
    def tree_flatten(self):
        """Specifies how to flatten the class for JAX."""
        children = (self.real_coeffs, self.interval_coeffs)
        aux_data = None
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jax_NDArray, Interval]):
        """Specifies how to re-create the class from flattened data."""
        # Order must match tree_flatten
        return cls(real_coeffs=children[0], interval_coeffs=children[1])

    @property
    def num_coeffs(self) -> int:
        return self.real_coeffs.shape[0] + self.interval_coeffs.shape[0]
    
    @property
    def num_real_coeffs(self) -> int:
        return self.real_coeffs.shape[0]

    @property
    def num_interval_coeffs(self) -> int:
        return self.interval_coeffs.shape[0]
    
    def __getitem__(self, idx: int) -> Union[jax_NDArray, Interval]:
        if not (-self.num_coeffs < idx < self.num_coeffs):
            raise IndexError("Coefficient index out of range.")
        if idx < 0:
            idx = self.num_coeffs + idx
        if idx < self.num_real_coeffs:
            return self.real_coeffs[idx]
        else:
            return self.interval_coeffs[idx - self.num_real_coeffs]
    
    def degree(self, dim: int) -> int:
        return dim_coeff_len_to_degree_cache[(dim, self.num_coeffs)]

    def exponents(self, dim: int) -> jax_NDArray:
        degree = self.degree(dim)
        return dim_degree_to_exponents_cache.jnp[(dim, degree)][0]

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
            return self.interval_coeffs.lower.dtype
        

    @classmethod
    def create(cls, real_coeffs: jax_NDArray, interval_coeffs: Interval, dim: Optional[int] = None):
        coeff_len = real_coeffs.shape[0] + interval_coeffs.shape[0]
        if dim is not None:
            try:
                dim_coeff_len_to_degree_cache[(dim, coeff_len)]
            except KeyError:
                raise ValueError(f"Invalid combination of dim={dim} and coeff_len={coeff_len}.")
        return cls(real_coeffs=real_coeffs, interval_coeffs=interval_coeffs)


ElementwiseTaylorEnclosure = NewType('ElementwiseTaylorEnclosure', MixedIntervalPolynomial)
# Type for functions that generate enclosures for primitive elementwise
# functions.  The callable takes arguments x0, trust_region, and degree,
# and returns an ElementwiseTaylorEnclosure (see examples in
# primitive_enclosures.py).
ElementwiseEnclosureGeneratingFunction = Callable[
    [jnp.ndarray, Interval, int],
    ElementwiseTaylorEnclosure
]

TaylorEnclosure = NewType('TaylorEnclosure', MixedIntervalPolynomial)


@register_pytree_node_class
class IntermediateEnclosure:
  """An enclosure for some intermediate variable in a Jaxpr expression."""
  enclosure: TaylorEnclosure
  trust_region: Optional[Interval] = None

  def __init__(self, enclosure: TaylorEnclosure, trust_region: Optional[Interval] = None):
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
  def tree_unflatten(cls, aux_data: None, children: Tuple[TaylorEnclosure, Optional[Interval]]):
    enclosure, trust_region = children
    return cls(enclosure=enclosure, trust_region=trust_region)
  
  @classmethod
  def create(cls, enclosure: TaylorEnclosure, trust_region: Optional[Interval] = None):
    return cls(enclosure=enclosure, trust_region=trust_region)


# A pushforward function for an underlying primitive with K inputs and N
# outputs takes K IntermediateEnclosure as arguments, plus kwargs for any
# parameters the primitive has, and returns a tuple of N TaylorEnclosures (or
# in the special case N=1, a single TaylorEnclosure rather than a tuple).
PushforwardFunction = Callable[
    ...,
    Union[TaylorEnclosure, tuple[TaylorEnclosure, ...]]
]