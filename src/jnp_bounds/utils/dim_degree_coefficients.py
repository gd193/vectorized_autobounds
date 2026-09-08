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
    sort_keys = tuple(exps[:, i] for i in range(dim - 1, -1, -1)) + (total_degrees,)
    index_sort = np.lexsort(sort_keys)
    exps = exps[index_sort]
    return (exps,)


dim_degree_to_exponents_cache = CacheSystem[
    DimDegreeCacheKey,
    DimDegreeExponentsCacheValueNP,
    DimDegreeExponentsCacheValueJNP,
    DimDegreeExponentsCacheValueStatic,
](master_factory=dim_degree_to_exponents, debug=False)


def dim_degree_to_coeff_len(key: DimDegreeCacheKey) -> int:
    exps = dim_degree_to_exponents(key)
    return exps[0].shape[0]


dim_degree_to_coeff_len_cache = LazyCache[DimDegreeCacheKey, int](
    name="dim_degree_to_coeff_len_cache", factory=dim_degree_to_coeff_len, debug=False
)


def number_exponents_with_degree_leq_d(key: DimDegreeLeqDegreeCacheKey) -> int:
    dim, degree, leq_degree = key
    exponents = dim_degree_to_exponents((dim, degree))[0]
    return int(np.sum(np.sum(exponents, axis=1) <= leq_degree))


dim_degree_leq_degree_cache = LazyCache[DimDegreeLeqDegreeCacheKey, int](
    name="dim_degree_leq_degree_cache", factory=number_exponents_with_degree_leq_d, debug=False
)


def dim_coeff_len_to_degree(key: DimCoeffLenCacheKey) -> int:
    dim, coeff_len = key
    degree = 0
    while True:
        exps = dim_degree_to_exponents((dim, degree))[0]
        if exps.shape[0] >= coeff_len:
            return degree
        degree += 1


dim_coeff_len_to_degree_cache = LazyCache[DimCoeffLenCacheKey, int](
    name="dim_coeff_len_to_degree_cache", factory=dim_coeff_len_to_degree, debug=False
)
