import numpy as np
from numpy.typing import NDArray as np_NDArray


def split_inverse_indices(
    min_num_real_coeffs: int, inverse_indices: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    inverse_indices_real: list[int] = []
    inverse_indices_intv: list[int] = []
    for idx in inverse_indices:
        if idx < min_num_real_coeffs:
            inverse_indices_real.append(idx)
        else:
            inverse_indices_intv.append(idx - min_num_real_coeffs)
    return tuple(inverse_indices_real), tuple(inverse_indices_intv)


def get_indices_void_view(
    A: np_NDArray[np.integer], B: np_NDArray[np.integer]
) -> np_NDArray[np.intp]:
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
    c = 1.0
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
            raise ValueError("x**p undefined for non-integer p when x < 0")
    else:
        raise ValueError(x_sign)
