from typing import TypeAlias

import numpy as np
from jaxtyping import Array as jnp_NDArray
from jaxtyping import Int as jnp_Int
from numpy.typing import NDArray as np_NDArray

################### Type Aliases for Caches ###################

################### Dim, Degree, Exponents, Coefficients ###################
DimDegreeCacheKey: TypeAlias = tuple[
    int,  # dim
    int,  # degree
]
DimDegreeExponentsCacheValueNP: TypeAlias = tuple[np_NDArray[np.int64]]
DimDegreeExponentsCacheValueJNP: TypeAlias = tuple[jnp_Int[jnp_NDArray, "n_exponents dim"]]
DimDegreeExponentsCacheValueStatic: TypeAlias = tuple[tuple[list[int], ...]]

DimDegreeLeqDegreeCacheKey: TypeAlias = tuple[
    int,  # dim
    int,  # degree
    int,  # leq_degree
]

DimCoeffLenCacheKey: TypeAlias = tuple[
    int,  # dim
    int,  # coeff_len
]


################### Caches for Integer Power of Polynomials ###################
PowerHelperCacheKey: TypeAlias = tuple[
    int,  # dim
    int,  # degree
    int,  # power
]
PowerHelperCacheValueNP: TypeAlias = tuple[
    np_NDArray[np.integer],  # k_vecs
    np_NDArray[np.integer],  # unique_exponents
    np_NDArray[np.intp],  # inverse_indices
    np_NDArray[np.float64],  # multi_coeff
]

################### Caches for Exponents of Bilinear Forms applied to Polynomials ###################
BilinearExponentsCacheKey: TypeAlias = tuple[
    int,  # dim
    int,  # degree_a
    int,  # degree_b
]
BilinearExponentsCacheValueNP: TypeAlias = tuple[
    np_NDArray[np.integer],  # new_exponents
    np_NDArray[np.integer],  # unique_exponents
    np_NDArray[np.intp],  # inverse_indices
]
BilinearExponentsCacheValueStatic: TypeAlias = tuple[
    tuple[list[int], ...],  # new_exponents
    tuple[list[int], ...],  # unique_exponents
    tuple[int, ...],  # inverse_indices
]


################### Caches for Degree Reduction of Polynomials ###################
ReductionDegreeKey: TypeAlias = tuple[
    int,  # dimension
    int,  # orig degree to reduce
    int,  # reduction degree
]


ReductionDegreeCacheValueNP: TypeAlias = tuple[
    np_NDArray[np.intp],
    tuple[tuple[np_NDArray[np.intp], np_NDArray[np.intp], np_NDArray[np.int64]], ...],
]
ReductionDegreeCacheValueStatic: TypeAlias = tuple[
    tuple[int, ...],
    tuple[tuple[int, tuple[int, ...], tuple[list[int], ...]], ...],
]
