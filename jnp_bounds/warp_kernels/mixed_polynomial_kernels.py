from jnp_bounds.warp_kernels.utils.types import *


def polynomial_coeffs_sanity_check(real_coeffs: jnp_1d_buffer, intv_lower: jnp_1d_buffer, intv_upper: jnp_1d_buffer):
    """
    Sanity check of polynomial coefficients for kernel generators.
    """
    if intv_lower.shape != intv_upper.shape:
        raise ValueError("Interval lower and upper bound arrays must have the same shape.")
    if len(real_coeffs.shape) > 1 and real_coeffs.shape[1:] != intv_lower.shape[1:]:
        raise ValueError("Real coefficients and interval arrays must have the same data shape.")
    if real_coeffs.dtype != intv_lower.dtype or real_coeffs.dtype != intv_upper.dtype or intv_lower.dtype != intv_upper.dtype:
        raise ValueError("All input arrays must have the same dtype.")