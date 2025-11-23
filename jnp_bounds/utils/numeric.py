import numpy as np
from numpy.typing import NDArray as np_NDArray
import math

def dim_degree_to_exponents(key: tuple[int, int]) -> tuple[np_NDArray[np.integer], ]:
    dim, degree = key
    exps = np.zeros((math.comb(degree + dim, dim), dim), dtype=np.int64)
    accum_idx = 1
    for deg in range(1, degree + 1):
        sub_exps = np.indices((deg+1, )*dim).reshape(dim, -1).T
        filter = np.sum(sub_exps, axis=1) == deg
        sub_exps = sub_exps[filter]
        #index_sort = np.argsort(np.sum(sub_exps, axis=1))
        #sub_exps = sub_exps[index_sort]
        exps[accum_idx:accum_idx+len(sub_exps)] = sub_exps
        accum_idx += len(sub_exps)
    return (exps, )


def split_inverse_indices(min_num_real_coeffs: int, 
                           inverse_indices: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    inverse_indices_real : list[int] = []
    inverse_indices_intv : list[int] = []
    for idx in inverse_indices:
        if idx < min_num_real_coeffs:
            inverse_indices_real.append(idx)
        else:
            inverse_indices_intv.append(idx - min_num_real_coeffs)
    return tuple(inverse_indices_real), tuple(inverse_indices_intv)


def get_indices_void_view(A: np_NDArray[np.integer], B: np_NDArray[np.integer]) -> np_NDArray[np.intp]:
    # create a void view that treats each row as a single item
    # calculate the total byte size of a row
    dtype_void = np.dtype((np.void, A.dtype.itemsize * A.shape[1]))
    A_void = A.view(dtype_void).ravel()
    B_void = B.view(dtype_void).ravel()

    # Sort A to use binary search
    sort_idx = np.argsort(A_void)
    
    # Find where elements of B fit into the sorted A
    # searchsorted returns the index in the *sorted* array
    idx_in_sorted = np.searchsorted(A_void, B_void, sorter=sort_idx)
    
    # Map back to original indices
    indices = sort_idx[idx_in_sorted]
    
    return indices


def pow_kth_deriv_sign(x_sign: int, p: float, k: int) -> int:
  """Return sign of kth derivative of x**p, for x with given sign."""
  # The kth derivative of x**p at p * (p-1) * ... * (p-k) * x**(p-k)
  # == c * x**(p-k), for c computed below.
  c = 1.
  for i in range(k):
    c *= p - i

  def sign(z: float) -> int:
    if z > 0:
      return 1
    elif z == 0:
      return 0
    else:
      return -1

  if x_sign == 1:
    return sign(c)
  elif x_sign == -1:
    if p == int(p):
      return sign(c) * (1 if (p - k) % 2 == 0 else -1)
    else:
      raise ValueError('x**p undefined for non-integer p when x < 0')
  else:
    raise ValueError(x_sign)