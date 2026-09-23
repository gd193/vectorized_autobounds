from typing import Any, TypeAlias

import numba as nb
import numpy as np
import scipy
from numba import njit
from numpy.typing import NDArray as np_NDArray

from jnp_bounds.utils.cache_system import CacheSystem, LazyCache
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents,
)
from jnp_bounds.utils.types import (
    PowerHelperCacheKey,
    PowerHelperCacheValueJNP,
    PowerHelperCacheValueNP,
    PowerHelperCacheValueStatic,
)

nb_list: TypeAlias = list[tuple[int, ...]]


@njit
def combinations(n: int, k: int) -> int:
    """
    Calculates the binomial coefficient "n choose k".
    """
    if k < 0 or k > n:
        return 0
    if k == 0 or k == n:
        return 1
    if k > n // 2:
        k = n - k

    res = 1
    for i in range(k):
        res = res * (n - i) // (i + 1)
    return res


@njit
def _fill_k_tuples_recursive(
    out_array: np_NDArray[np.integer],  # The final array to store results
    out_idx: np_NDArray[np.intp],  # The current row index in out_array (passed by ref)
    k_vec_buffer: np_NDArray[np.integer],  # A fixed-size buffer to build one k-tuple
    k_vec_idx: int,  # The current column index in the buffer
    sum_remaining: int,
    terms_remaining: int,
):
    """
    Recursive helper that fills the output array using a fixed-size buffer.
    This avoids the Numba type-inference recursion error.
    """
    # Base case: if only one term is left, it must equal the remaining sum.
    if terms_remaining == 1:
        k_vec_buffer[k_vec_idx] = sum_remaining
        out_array[out_idx[0]] = k_vec_buffer
        out_idx[0] += 1
        return

    # Recursive step: iterate through possible values for the current term.
    for i in range(sum_remaining + 1):
        k_vec_buffer[k_vec_idx] = i
        _fill_k_tuples_recursive(
            out_array,
            out_idx,
            k_vec_buffer,
            k_vec_idx + 1,
            sum_remaining - i,
            terms_remaining - 1,
        )


@njit
def generate_k_tuples_numba(num_terms: int, total_sum: int) -> np_NDArray[np.integer]:
    """
    Numba-optimized version to generate all non-negative integer tuples.
    This version is robust against Numba's type-inference recursion errors.
    """
    if num_terms <= 0 or total_sum < 0:
        # Return an empty array with the correct number of columns if possible
        cols = max(0, num_terms)
        return np.empty((0, cols), dtype=np.int64)

    # Calculate the number of solutions to pre-allocate memory
    num_solutions = combinations(total_sum + num_terms - 1, num_terms - 1)

    # Pre-allocate the output array and the buffer for one k-tuple
    out = np.empty((num_solutions, num_terms), dtype=np.int64)
    k_vec_buffer = np.empty(num_terms, dtype=np.int64)

    # Use a 1-element array for the index to pass it by reference
    out_idx = np.array([0], dtype=np.int64)

    _fill_k_tuples_recursive(out, out_idx, k_vec_buffer, 0, total_sum, num_terms)

    return out


@njit
def _fill_partitions(
    result_list: nb_list, n: int, m: int, k: int, current_partition: tuple[int, ...]
) -> None:  # type: ignore
    """
    Recursive helper to find partitions and append them to a Numba typed list.
    """
    if k == 1:
        if n == 0:
            result_list.append((*current_partition, m))  # type: ignore
        return

    # Loop and recurse
    limit = min(m + 1, n // (k - 1) + 1)
    for z in range(limit):
        _fill_partitions(result_list, n - (k - 1) * z, m - z, k - 1, (*current_partition, z))  # type: ignore


@njit
def iter_partitions_numba(n: int, m: int, k: int) -> np_NDArray[np.int64]:
    """
    Numba-optimized version of _iter_partitions.
    """
    # Numba requires type information for list creation
    result_list: nb_list = nb.typed.List()  # type: ignore
    if n < 0 or m < 0 or k <= 0:
        # Or raise an error, but returning empty is often safer in JIT code
        return np.empty((0, 0), dtype=np.int64)

    # Initial empty partition to start recursion
    initial_partition: tuple[int, ...] = ()

    # In the original code, the yielded tuple seems to be built backwards.
    # We will build it forwards and reverse it at the end to match.
    _fill_partitions(result_list, n, m, k, initial_partition)  # type: ignore

    # Convert the list of tuples to a 2D NumPy array
    if not result_list:
        return np.empty((0, k), dtype=np.int64)

    # Allocate array and fill it
    out_array = np.empty((len(result_list), k), dtype=np.int64)  # type: ignore
    for i, p in enumerate(result_list):  # type: ignore
        # Reverse the tuple to match the original's `p + (z,)` logic
        out_array[i, :] = p[::-1]

    return out_array


def compute_sorted_k_vecs_numba(n_coeff: int, exponent: int):
    """
    Computes k-vectors using the Numba-jitted function and sorts them.
    """
    k_vecs = generate_k_tuples_numba(n_coeff, exponent)

    # Reverse the array to match the original function's sorting
    return k_vecs[::-1]


def _multinomial_coefficient(n: int, ks: np_NDArray[np.integer]) -> np_NDArray[np.float64]:
    """
    numerically stable NUMPY implementation of the multinomial coefficient.
    Args:
        ks: A NUMPY array of non-negative integers (k1, k2, ...).
    Returns:
        The multinomial coefficient (n choose k1, k2, ...), where n = sum(ks).
    """
    # Compute n! and k_i! in log-space using gammaln(x+1) = log(x!)
    log_n_factorial = scipy.special.gammaln(n + 1)
    log_k_factorials = scipy.special.gammaln(ks + 1)
    # The multinomial coefficient in log-space is log(n!) - sum(log(k_i!))
    log_result = log_n_factorial - np.sum(log_k_factorials, axis=1)
    return np.exp(log_result)


def find_mapping_sort(a: np_NDArray[Any], b: np_NDArray[Any]) -> np_NDArray[np.intp]:
    """
    Finds mapping p such that a[p] == b using sorting.
    This is highly efficient and works on all data types.
    """

    # Ensure 'a' and 'b' are C-contiguous, which the 'void' view requires
    a_cont = np.ascontiguousarray(a)
    b_cont = np.ascontiguousarray(b)

    # 1. Create a "void" type that represents a single row.
    #    This allows us to sort/compare entire rows at once.
    dtype_row = np.dtype((np.void, a_cont.dtype.itemsize * a_cont.shape[1]))

    a_void = a_cont.view(dtype_row).flatten()
    b_void = b_cont.view(dtype_row).flatten()

    # 2. Sort 'a_void' and get the indices that would perform the sort
    a_idx = np.argsort(a_void)
    a_sorted = a_void[a_idx]

    # 3. Find the insertion points of b_void elements into a_sorted
    #    This tells us which row in 'a_sorted' matches each row in 'b'
    insert_indices = np.searchsorted(a_sorted, b_void)

    # 4. Map these insertion indices back to the original 'a' indices
    #    This is the final mapping from b -> a
    p = a_idx[insert_indices]

    return p


def get_n_real_coeffs(poly_num_real_coeffs: int, key: PowerHelperCacheKey) -> int:
    k_vecs, unique_exponents, inverse_indices, _ = integer_power_helper_cache.np[key]
    n_real_coeffs = 0
    if poly_num_real_coeffs == len(unique_exponents):
        return poly_num_real_coeffs

    for i in range(len(unique_exponents)):
        res_is_interval = False
        for j in range(len(inverse_indices)):
            none_zero_indices = np.nonzero(k_vecs[j])[0]
            nterms = np.max(none_zero_indices) if len(none_zero_indices) > 0 else 1
            if inverse_indices[j] == i and nterms >= poly_num_real_coeffs:
                res_is_interval = True
                break
        if not res_is_interval:
            n_real_coeffs += 1
        else:
            break

    return n_real_coeffs


def precompute_integer_power_helpers(P: PowerHelperCacheKey) -> PowerHelperCacheValueNP:
    dim, degree, power = P
    coeff_len = dim_degree_to_coeff_len_cache[(dim, degree)]
    k_vecs = compute_sorted_k_vecs_numba(coeff_len, power)
    exponents_multi_index = dim_degree_to_exponents((dim, degree))[0]
    kvec_exponents = np.matmul(k_vecs, exponents_multi_index)
    unique_exponents = dim_degree_to_exponents((dim, degree * power))[0]
    inverse_indices = find_mapping_sort(unique_exponents, kvec_exponents)
    multi_coeff = _multinomial_coefficient(power, k_vecs)
    return k_vecs, unique_exponents, inverse_indices, multi_coeff


integer_power_helper_cache = CacheSystem[
    PowerHelperCacheKey,
    PowerHelperCacheValueNP,
    PowerHelperCacheValueJNP,
    PowerHelperCacheValueStatic,
](master_factory=precompute_integer_power_helpers, debug=False)


def _power_plan(key):
    """Sparse contributions in original factor and per-output accumulation order."""
    dim, degree, power, num_real, centered = key
    helper_key = (dim, degree, power)
    vectors, exponents, destinations, multipliers = integer_power_helper_cache.np[helper_key]
    groups = [[] for _ in exponents]
    for vector, destination, multiplier in zip(vectors, destinations, multipliers, strict=True):
        if centered and vector[0]:
            continue
        factors = tuple((j, int(e)) for j, e in enumerate(vector) if e)
        groups[int(destination)].append((float(multiplier), factors))
    # Preserve the general layout, including identically zero centered slots.
    return get_n_real_coeffs(num_real, helper_key), tuple(tuple(group) for group in groups)


# Python-only metadata: no device arrays or input values belong here.
integer_power_plan_cache = LazyCache(_power_plan, name="IntegerPowerPlan")
