import numpy as np

from jnp_bounds.utils.cache_system import CacheSystem
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents
from jnp_bounds.utils.numeric import get_indices_void_view
from jnp_bounds.utils.types import (
    BilinearExponentsCacheKey,
    BilinearExponentsCacheValueJNP,
    BilinearExponentsCacheValueNP,
    BilinearExponentsCacheValueStatic,
)


def exponents_bilinear_form_numpy(key: BilinearExponentsCacheKey) -> BilinearExponentsCacheValueNP:
    dim, degree_a, degree_b = key
    exponents_a = dim_degree_to_exponents((dim, degree_a))[0]
    exponents_b = dim_degree_to_exponents((dim, degree_b))[0]
    new_exponents = exponents_a[None, :] + exponents_b[:, None]
    new_exponents = new_exponents.reshape(-1, dim)
    unique_exponents, inverse_indices = np.unique(new_exponents, return_inverse=True, axis=0)
    exponents_correct_order = dim_degree_to_exponents((dim, degree_a + degree_b))[0]
    indeces_sort = get_indices_void_view(unique_exponents, exponents_correct_order)

    inv_perm = np.empty_like(indeces_sort)
    inv_perm[indeces_sort] = np.arange(len(indeces_sort))  # inv_perm[old_pos] = new_pos
    inverse_indices_sort = inv_perm[inverse_indices]
    return new_exponents, exponents_correct_order, inverse_indices_sort


bilinear_exponents_cache = CacheSystem[
    BilinearExponentsCacheKey,
    BilinearExponentsCacheValueNP,
    BilinearExponentsCacheValueJNP,
    BilinearExponentsCacheValueStatic,
](master_factory=exponents_bilinear_form_numpy, debug=False)
