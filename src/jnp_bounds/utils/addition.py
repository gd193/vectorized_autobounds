import numpy as np

from jnp_bounds.utils.cache_system import CacheSystem
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents
from jnp_bounds.utils.types import (
    LowHighAdditionCacheKey,
    LowHighAdditionCacheValueJNP,
    LowHighAdditionCacheValueNP,
    LowHighAdditionCacheValueStatic,
)


def indices_of_low_degree_coefficients_in_higher_degree(
    key: LowHighAdditionCacheKey,
) -> LowHighAdditionCacheValueNP:
    dim, low_degree, high_degree = key
    A = dim_degree_to_exponents((dim, low_degree))[0]
    B = dim_degree_to_exponents((dim, high_degree))[0]
    comparison = A[:, None, :] == B[None, :, :]
    matches_matrix = np.all(comparison, axis=-1)
    is_in_B = np.any(matches_matrix, axis=1)
    # Set unmatched indices to a value M
    indices = np.arange(B.shape[0])
    # If there's a match, use the index; otherwise, use M.
    # Shape is (N, M)
    masked_indices = np.where(matches_matrix, indices, B.shape[0])
    # Get the smallest index (which is the first match) for each row of A.
    # Shape is (N,)
    first_match_index = np.min(masked_indices, axis=-1)
    # Replace the M (or any other non-match value > M-1) with -1 for clarity
    indices_in_B = np.where(is_in_B, first_match_index, -1)
    return (indices_in_B,)


low_high_addition_cache = CacheSystem[
    LowHighAdditionCacheKey,
    LowHighAdditionCacheValueNP,
    LowHighAdditionCacheValueJNP,
    LowHighAdditionCacheValueStatic,
](master_factory=indices_of_low_degree_coefficients_in_higher_degree, debug=False)
