from itertools import combinations
from math import comb

import numpy as np
from numpy.typing import NDArray as np_NDArray

from jnp_bounds.utils.cache_system import LazyCache
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents,
)
from jnp_bounds.utils.numeric import get_indices_void_view
from jnp_bounds.utils.types import (
    PowerHelperCacheKey,
    PowerHelperCacheValueNP,
)


def _multinomial_coefficient(n: int, ks: np_NDArray[np.integer]) -> np_NDArray[np.float64]:
    """Successive binomial choices, rounded once to the cached float64 dtype."""
    multipliers = np.empty(len(ks), dtype=np.float64)
    for i, counts in enumerate(ks):
        remaining = n
        multiplier = 1
        for count in counts[counts != 0]:
            count = int(count)
            multiplier *= comb(remaining, count)
            remaining -= count
        multipliers[i] = multiplier
    return multipliers


def get_n_real_coeffs(poly_num_real_coeffs: int, key: PowerHelperCacheKey) -> int:
    k_vecs, unique_exponents, inverse_indices, _ = integer_power_helper_cache[key]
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
    # Bars split a row of stars into coefficient multiplicities. Reversing
    # their lexicographic order preserves the power plan's accumulation order.
    if power < 0 or coeff_len == 0:
        k_vecs = np.empty((0, coeff_len), dtype=np.int64)
    elif coeff_len == 1:
        k_vecs = np.array([[power]], dtype=np.int64)
    else:
        slots = power + coeff_len - 1
        k_vecs = np.empty((comb(slots, coeff_len - 1), coeff_len), dtype=np.int64)
        for row, bars in zip(k_vecs[::-1], combinations(range(slots), coeff_len - 1), strict=True):
            row[:] = np.diff((-1, *bars, slots)) - 1
    exponents_multi_index = dim_degree_to_exponents((dim, degree))[0]
    kvec_exponents = np.matmul(k_vecs, exponents_multi_index)
    unique_exponents = dim_degree_to_exponents((dim, degree * power))[0]
    inverse_indices = get_indices_void_view(unique_exponents, kvec_exponents)
    multi_coeff = _multinomial_coefficient(power, k_vecs)
    return k_vecs, unique_exponents, inverse_indices, multi_coeff


integer_power_helper_cache = LazyCache(precompute_integer_power_helpers, name="IntegerPowerHelpers")


def _power_plan(key):
    """Sparse contributions in original factor and per-output accumulation order."""
    dim, degree, power, num_real, centered = key
    helper_key = (dim, degree, power)
    vectors, exponents, destinations, multipliers = integer_power_helper_cache[helper_key]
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
