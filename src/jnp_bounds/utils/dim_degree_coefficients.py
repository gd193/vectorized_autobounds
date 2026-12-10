from math import comb
from operator import index

import numpy as np

from jnp_bounds.utils.cache_system import CacheSystem, LazyCache
from jnp_bounds.utils.types import (
    DimCoeffLenCacheKey,
    DimDegreeCacheKey,
    DimDegreeExponentsCacheValueJNP,
    DimDegreeExponentsCacheValueNP,
    DimDegreeExponentsCacheValueStatic,
    DimDegreeLeqDegreeCacheKey,
)


def dim_degree_to_exponents(key: DimDegreeCacheKey) -> DimDegreeExponentsCacheValueNP:
    dim, degree = key
    exps = np.indices((degree + 1,) * dim).reshape(dim, -1).T
    exps = exps[np.sum(exps, axis=1) <= degree]
    # Graded lexicographic order: primary sort by total degree, secondary by
    # lexicographic order of exponent vector.  This guarantees that the first K
    # entries for max_degree=M are identical to those for max_degree=N (N>M),
    # which is required by add() and compose_polynomials().
    total_degrees = np.sum(exps, axis=1)
    sort_keys = (*(exps[:, i] for i in range(dim - 1, -1, -1)), total_degrees)
    index_sort = np.lexsort(sort_keys)
    exps = exps[index_sort]
    return (exps,)


dim_degree_to_exponents_cache = CacheSystem[
    DimDegreeCacheKey,
    DimDegreeExponentsCacheValueNP,
    DimDegreeExponentsCacheValueJNP,
    DimDegreeExponentsCacheValueStatic,
](master_factory=dim_degree_to_exponents)


def dim_degree_to_coeff_len(key: DimDegreeCacheKey) -> int:
    dim, degree = map(index, key)
    if dim < 1 or degree < -1:
        raise ValueError("Require positive dimension and degree >= -1")
    return 0 if degree == -1 else comb(dim + degree, degree)


dim_degree_to_coeff_len_cache = LazyCache[DimDegreeCacheKey, int](
    name="dim_degree_to_coeff_len_cache", factory=dim_degree_to_coeff_len
)


def number_exponents_with_degree_leq_d(key: DimDegreeLeqDegreeCacheKey) -> int:
    dim, degree, leq_degree = key
    return dim_degree_to_coeff_len((dim, min(degree, max(-1, leq_degree))))


dim_degree_leq_degree_cache = LazyCache[DimDegreeLeqDegreeCacheKey, int](
    name="dim_degree_leq_degree_cache", factory=number_exponents_with_degree_leq_d
)


def dim_coeff_len_to_degree(key: DimCoeffLenCacheKey) -> int:
    dim, coeff_len = map(index, key)
    if dim < 1:
        raise ValueError("Require positive dimension")
    if coeff_len <= 1 or dim == 1:
        return max(0, coeff_len - 1)
    lo, hi = 0, 1
    while comb(dim + hi, hi) < coeff_len:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if comb(dim + mid, mid) < coeff_len:
            lo = mid
        else:
            hi = mid
    return hi


dim_coeff_len_to_degree_cache = LazyCache[DimCoeffLenCacheKey, int](
    name="dim_coeff_len_to_degree_cache", factory=dim_coeff_len_to_degree
)
