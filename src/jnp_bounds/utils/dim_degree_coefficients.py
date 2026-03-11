import numpy as np
from jnp_bounds.utils.cache_system import CacheSystem, LazyCache
from jnp_bounds.utils.types import DimDegreeCacheKey, DimDegreeExponentsCacheValueJNP, DimDegreeExponentsCacheValueNP, DimDegreeExponentsCacheValueStatic
from jnp_bounds.utils.types import DimDegreeLeqDegreeCacheKey, DimCoeffLenCacheKey


def dim_degree_to_exponents(key: DimDegreeCacheKey) -> DimDegreeExponentsCacheValueNP:
    dim, degree = key
    exps = np.indices((degree+1,)*dim).reshape(dim, -1).T
    exps = exps[np.sum(exps, axis=1) <= degree]
    index_sort = np.argsort(np.sum(exps, axis=1))
    exps = exps[index_sort]
    return (exps, )


dim_degree_to_exponents_cache = CacheSystem[
    DimDegreeCacheKey,
    DimDegreeExponentsCacheValueNP,
    DimDegreeExponentsCacheValueJNP,
    DimDegreeExponentsCacheValueStatic
](master_factory=dim_degree_to_exponents, debug=False)


def dim_degree_to_coeff_len(key: DimDegreeCacheKey) -> int:
    exps = dim_degree_to_exponents(key)
    return exps[0].shape[0]

dim_degree_to_coeff_len_cache = LazyCache[DimDegreeCacheKey, int](name="dim_degree_to_coeff_len_cache", factory=dim_degree_to_coeff_len, debug=False)

def number_exponents_with_degree_leq_d(key: DimDegreeLeqDegreeCacheKey) -> int:
    dim, degree, leq_degree = key
    exponents = dim_degree_to_exponents((dim, degree))[0]
    return int(np.sum(np.sum(exponents, axis=1) <= leq_degree))

dim_degree_leq_degree_cache = LazyCache[DimDegreeLeqDegreeCacheKey, int](name="dim_degree_leq_degree_cache", factory=number_exponents_with_degree_leq_d, debug=False)

def dim_coeff_len_to_degree(key: DimCoeffLenCacheKey) -> int:
    dim, coeff_len = key
    degree = 0
    while True:
        exps = dim_degree_to_exponents((dim, degree))[0]
        if exps.shape[0] >= coeff_len:
            return degree
        degree += 1

dim_coeff_len_to_degree_cache = LazyCache[DimCoeffLenCacheKey, int](name="dim_coeff_len_to_degree_cache", factory=dim_coeff_len_to_degree, debug=False)