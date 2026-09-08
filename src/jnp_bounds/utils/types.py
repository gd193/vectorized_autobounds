from typing import TypeAlias

import numpy as np
from jaxtyping import Array as jnp_NDArray
from jaxtyping import Float as jnp_Float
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
DimDegreeExponentsCacheValueStatic: TypeAlias = tuple[tuple[int, ...], ...]

DimDegreeLeqDegreeCacheKey: TypeAlias = tuple[
    int,  # dim
    int,  # degree
    int,  # leq_degree
]

DimCoeffLenCacheKey: TypeAlias = tuple[
    int,  # dim
    int,  # coeff_len
]


################### Caches for addition of Polynomails with different Degrees ###################
LowHighAdditionCacheKey: TypeAlias = tuple[
    int,  # dim
    int,  # low_degree
    int,  # high_degree
]
LowHighAdditionCacheValueNP: TypeAlias = tuple[np_NDArray[np.intp]]
LowHighAdditionCacheValueJNP: TypeAlias = tuple[jnp_Int[jnp_NDArray, "n_coeffs_low_degree"]]
LowHighAdditionCacheValueStatic: TypeAlias = tuple[tuple[int, ...]]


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
PowerHelperCacheValueJNP: TypeAlias = tuple[
    jnp_Int[jnp_NDArray, "n_permutations"],  # k_vecs
    jnp_Int[jnp_NDArray, "unique_exponents"],  # unique_exponents
    jnp_Int[jnp_NDArray, "n_permutations"],  # inverse_indices
    jnp_Float[jnp_NDArray, "n_permutations"],  # multi_coeff
]

PowerHelperCacheValueStatic: TypeAlias = tuple[
    tuple[tuple[int, ...], ...],  # k_vecs
    tuple[tuple[int, ...], ...],  # unique_exponents
    tuple[int, ...],  # inverse_indices
    tuple[float, ...],  # multi_coeff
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
BilinearExponentsCacheValueJNP: TypeAlias = tuple[
    jnp_Int[jnp_NDArray, "new_exponents"],  # new_exponents
    jnp_Int[jnp_NDArray, "unique_exponents"],  # unique_exponents
    jnp_Int[jnp_NDArray, "inverse_indices"],  # inverse_indices
]
BilinearExponentsCacheValueStatic: TypeAlias = tuple[
    tuple[tuple[int, ...], ...],  # new_exponents
    tuple[tuple[int, ...], ...],  # unique_exponents
    tuple[int, ...],  # inverse_indices
]


################### Caches for Degree Reduction of Polynomials ###################
ReductionDegreeKey: TypeAlias = tuple[
    int,  # dimension
    int,  # orig degree to reduce
    int,  # reduction degree
]


ReductionDegreeCacheValueNP: TypeAlias = tuple[
    np_NDArray[np.intp],  # indices of multi coeffs in low degree basis
    tuple[
        np_NDArray[np.intp],  # indices of multi coeffs in low degree basis
        np_NDArray[np.intp],  # indices of coefficents to enclose (factor out)
        np_NDArray[np.int64],  # exponents factored out
    ],
]

ReductionDegreeCacheValueJNP: TypeAlias = tuple[
    jnp_Int[jnp_NDArray, "*any"],  # indices of multi coeffs in low degree basis
    tuple[
        jnp_Int[jnp_NDArray, "*any"],  # indices of multi coeffs in low degree basis
        jnp_Int[jnp_NDArray, "*any"],  # indices of coefficents to enclose (factor out)
        jnp_Int[jnp_NDArray, "*any"],  # exponents factored out
    ],
]

ReductionDegreeCacheValueStatic: TypeAlias = tuple[
    tuple[int, ...],  # indices of multi coeffs in low degree basis
    tuple[
        tuple[int, ...],  # indices of multi coeffs in low degree basis
        tuple[int, ...],  # indices of coefficents to enclose (factor out)
        tuple[int, ...],  # exponents factored out
    ],
]
