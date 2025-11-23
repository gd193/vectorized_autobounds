from numpy.typing import NDArray as np_NDArray
import numpy as np
from jaxtyping import Array as jnp_NDArray
from jaxtyping import Int as jnp_Int
from jaxtyping import Float as jnp_Float
from typing import TypeAlias, Tuple


################### Type Aliases for Caches ###################

################### Dim, Degree, Exponents, Coefficients ###################
DimDegreeCacheKey: TypeAlias = Tuple[
    int, # dim
    int  # degree
]
DimDegreeExponentsCacheValueNP: TypeAlias = Tuple[np_NDArray[np.int64]]
DimDegreeExponentsCacheValueJNP: TypeAlias = Tuple[jnp_Int[jnp_NDArray, "n_exponents dim"]]
DimDegreeExponentsCacheValueStatic: TypeAlias = Tuple[Tuple[int, ...], ...]

DimDegreeLeqDegreeCacheKey: TypeAlias = Tuple[
    int, # dim
    int,  # degree
    int, # leq_degree
]

DimCoeffLenCacheKey: TypeAlias = Tuple[
    int, # dim
    int  # coeff_len
]


################### Caches for addition of Polynomails with different Degrees ###################
LowHighAdditionCacheKey: TypeAlias = Tuple[
    int, # dim
    int, # low_degree
    int  # high_degree
]
LowHighAdditionCacheValueNP: TypeAlias = Tuple[np_NDArray[np.intp]]
LowHighAdditionCacheValueJNP: TypeAlias = Tuple[jnp_Int[jnp_NDArray, "n_coeffs_low_degree"]]
LowHighAdditionCacheValueStatic: TypeAlias = Tuple[Tuple[int, ...]]


################### Caches for Integer Power of Polynomials ###################
PowerHelperCacheKey: TypeAlias = Tuple[
    int, # dim
    int, # degree
    int  # power
]
PowerHelperCacheValueNP: TypeAlias = Tuple[
    np_NDArray[np.integer], # k_vecs
    np_NDArray[np.integer], # unique_exponents
    np_NDArray[np.intp],    # inverse_indices
    np_NDArray[np.float64], # multi_coeff
]
PowerHelperCacheValueJNP: TypeAlias = Tuple[
    jnp_Int[jnp_NDArray, "n_permutations"],  # k_vecs
    jnp_Int[jnp_NDArray, "unique_exponents"],  # unique_exponents
    jnp_Int[jnp_NDArray, "n_permutations"], # inverse_indices
    jnp_Float[jnp_NDArray, "n_permutations"], # multi_coeff
]

PowerHelperCacheValueStatic: TypeAlias = Tuple[
    Tuple[Tuple[int, ...], ...], # k_vecs
    Tuple[Tuple[int, ...], ...], # unique_exponents
    Tuple[int, ...],       # inverse_indices
    Tuple[float, ...],     # multi_coeff
]


################### Caches for Exponents of Bilinear Forms applied to Polynomials ###################
BilinearExponentsCacheKey: TypeAlias = Tuple[
    int, # dim
    int, # degree_a
    int, # degree_b
]
BilinearExponentsCacheValueNP: TypeAlias = Tuple[
    np_NDArray[np.integer], # new_exponents
    np_NDArray[np.integer], # unique_exponents
    np_NDArray[np.intp],    # inverse_indices
]
BilinearExponentsCacheValueJNP: TypeAlias = Tuple[
    jnp_Int[jnp_NDArray, "new_exponents"],  # new_exponents
    jnp_Int[jnp_NDArray, "unique_exponents"],  # unique_exponents
    jnp_Int[jnp_NDArray, "inverse_indices"], # inverse_indices
]
BilinearExponentsCacheValueStatic: TypeAlias = Tuple[
    Tuple[Tuple[int, ...], ...], # new_exponents
    Tuple[Tuple[int, ...], ...], # unique_exponents
    Tuple[int, ...],             # inverse_indices
]


################### Caches for Degree Reduction of Polynomials ###################
ReductionDegreeKey: TypeAlias = Tuple[
    int, # dimension
    int, # orig degree to reduce
    int, # reduction degree
]


ReductionDegreeCacheValueNP: TypeAlias = Tuple[
    np_NDArray[np.intp], # indices of multi coeffs in low degree basis
    Tuple[
        np_NDArray[np.intp], # indices of multi coeffs in low degree basis
        np_NDArray[np.intp], # indices of coefficents to enclose (factor out)
        np_NDArray[np.int64],  # exponents factored out
    ]
]

ReductionDegreeCacheValueJNP: TypeAlias = Tuple[
    jnp_Int[jnp_NDArray, "*any"], # indices of multi coeffs in low degree basis
    Tuple[
        jnp_Int[jnp_NDArray, "*any"], # indices of multi coeffs in low degree basis
        jnp_Int[jnp_NDArray, "*any"], # indices of coefficents to enclose (factor out)
        jnp_Int[jnp_NDArray, "*any"],  # exponents factored out
    ]
]

ReductionDegreeCacheValueStatic: TypeAlias = Tuple[
    Tuple[int, ...], # indices of multi coeffs in low degree basis
    Tuple[
        Tuple[int, ...], # indices of multi coeffs in low degree basis
        Tuple[int, ...], # indices of coefficents to enclose (factor out)
        Tuple[int, ...],  # exponents factored out
    ]
]