from typing import Any

import numpy as np
from numpy.typing import NDArray as np_NDArray

from jnp_bounds.utils.cache_system import CacheSystem
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache
from jnp_bounds.utils.types import (
    ReductionDegreeCacheValueJNP,
    ReductionDegreeCacheValueNP,
    ReductionDegreeCacheValueStatic,
    ReductionDegreeKey,
)


def reduce_multi_index(
    multi_index: np_NDArray[np.int64], multi_index_low_deg: np_NDArray[np.int64], max_deg: int
) -> ReductionDegreeCacheValueNP:

    degs = multi_index_low_deg.sum(axis=1)
    low_deg_multi_index_loc = np.where(degs < max_deg)[0]
    location_of_max_deg = np.where(degs == max_deg)[0]
    max_deg_indices = multi_index_low_deg[location_of_max_deg]

    fac_out = np.zeros(multi_index.shape[0], dtype=np.bool)
    factored_out_indices_list: list[Any] = []

    for i in range(max_deg_indices.shape[0]):
        max_deg_index_i = max_deg_indices[i, :]
        factored_out_exponents = multi_index - max_deg_index_i
        valid_fac_out = np.logical_and(
            np.all(factored_out_exponents >= 0, axis=1), np.logical_not(fac_out)
        )

        factored_out_indices = np.where(valid_fac_out)
        factored_out_indices_list.append(
            (
                np.array(location_of_max_deg[i]),
                np.array(factored_out_indices)[0],
                np.array(factored_out_exponents[valid_fac_out]),
            )
        )
        fac_out = np.logical_or(fac_out, valid_fac_out)

    return (low_deg_multi_index_loc, tuple(factored_out_indices_list))


def compute_dim_degree_to_reduction_degree(key: ReductionDegreeKey) -> ReductionDegreeCacheValueNP:
    dim, orig_degree, reduction_degree = key
    multi_index_orig = dim_degree_to_exponents_cache.np[(dim, orig_degree)][0]
    multi_index_red_deg = dim_degree_to_exponents_cache.np[(dim, reduction_degree)][0]
    factored_out_indices_tuple = reduce_multi_index(
        multi_index_orig, multi_index_red_deg, reduction_degree
    )
    return factored_out_indices_tuple


degree_reduction_cache = CacheSystem[
    ReductionDegreeKey,
    ReductionDegreeCacheValueNP,
    ReductionDegreeCacheValueJNP,
    ReductionDegreeCacheValueStatic,
](master_factory=compute_dim_degree_to_reduction_degree, debug=False)
