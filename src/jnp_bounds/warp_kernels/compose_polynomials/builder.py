"""
Unified kernel builder for polynomial composition.

Single entry point that dispatches to the correct kernel factory based on
(inner_degree, outer_degree, fused). Replaces direct imports of individual
kernel files.

Usage:
    from jnp_bounds.warp_kernels.compose_polynomials.builder import build_compose_kernel

    # Standalone Group B N=2:
    kernel = build_compose_kernel(data_shape, jnp_dtype, dim,
                                  inner_degree=2, outer_degree=2)

    # Fused Group B N=2 (sigmoid):
    kernel = build_compose_kernel(data_shape, jnp_dtype, dim,
                                  inner_degree=2, outer_degree=2, function_index=3)

    # Standalone Group A (inner=1, outer=3):
    kernel = build_compose_kernel(data_shape, jnp_dtype, dim,
                                  inner_degree=1, outer_degree=3)

    # Fused Group A (inner=1, outer=2, exp):
    kernel = build_compose_kernel(data_shape, jnp_dtype, dim,
                                  inner_degree=1, outer_degree=2, function_index=1)
"""


def build_compose_kernel(
    data_shape: tuple[int, ...],
    jnp_dtype,
    dim: int,
    inner_degree: int,
    outer_degree: int,
    function_index: int | None = None,
    return_jax_ffi_flag: bool = True,
    compute_dtype=None,
    composition_algorithm=None,
    **kwargs,
):
    """
    Build a polynomial composition kernel.

    Dispatches to the correct kernel factory based on the degree combination
    and whether an elementwise function index is provided (fused vs standalone).

    Supported combinations:
      Group A (inner=1, outer>1): exact composition, no degree reduction
      Group B (inner==outer==N): composition with degree reduction via trust region

    Args:
        data_shape: Batch dimensions (e.g., (), (1024,), (32, 32)).
        jnp_dtype: JAX data type (storage dtype: jnp.float32 or jnp.float64).
        dim: Dimension of the polynomial input space.
        inner_degree: Degree of the inner polynomial (1, 2, or 3).
        outer_degree: Degree of the outer enclosure (1, 2, or 3).
        function_index: If provided, builds a fused kernel that computes the
            elementwise enclosure internally. If None, builds a standalone
            compose kernel that takes pre-computed outer coefficients.
        return_jax_ffi_flag: If True, returns JAX FFI wrapper.
        compute_dtype: in-register / arithmetic dtype. Defaults to
            ``jnp_dtype`` (no-op refactor). Set to ``jnp.float64`` while
            ``jnp_dtype == jnp.float32`` to enable mixed precision: storage
            stays fp32, all per-thread arithmetic happens in fp64.
        composition_algorithm: None for standard composition; "softplus_cheap"
            for the opt-in Softplus path. Its buffers are (coefficients,
            prod(data_shape)), including per-query region buffers. The standalone
            signature is (region_lo, region_hi, bias, outer_r, outer_lo, outer_hi,
            inner_r, inner_lo, inner_hi); fused omits the outer buffers.
            Degree 1 has one fixed coefficient and dim interval slopes;
            degree 3 has three fixed coefficients and one cubic interval (1D).
        **kwargs: Passed to the standard kernel factory (debug flags, etc.).

    Returns:
        Kernel or JAX FFI wrapper.
    """
    if composition_algorithm is not None:
        from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
        from jnp_bounds.warp_kernels.compose_polynomials.softplus import build_softplus_kernel

        if composition_algorithm != "softplus_cheap":
            raise ValueError(f"Unknown Warp composition algorithm {composition_algorithm!r}")
        if inner_degree != outer_degree or inner_degree not in (1, 2, 3):
            raise ValueError("Warp softplus_cheap builder requires equal degrees in 1, 2, 3")
        if function_index not in (None, FUNCTION_NAME_MAP["softplus"]):
            raise ValueError("softplus_cheap is specific to Softplus")
        return build_softplus_kernel(
            data_shape,
            jnp_dtype,
            dim,
            mode="compose" if function_index is None else "fused",
            return_jax_ffi_flag=return_jax_ffi_flag,
            compute_dtype=compute_dtype,
            degree=outer_degree,
            **kwargs,
        )

    fused = function_index is not None
    if fused:
        from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP

        if function_index == FUNCTION_NAME_MAP["softplus"]:
            from jnp_bounds.warp_kernels.enclosures.softplus import softplus_enclosure_factory

            kwargs.setdefault("enclosure_factory", softplus_enclosure_factory)

    # Group A: inner=1, outer>1
    if inner_degree == 1 and outer_degree > 1:
        if fused:
            from jnp_bounds.warp_kernels.compose_polynomials.fused_compose_inner_deg1 import (
                kernel_fused_elementwise_compose_inner_deg1,
            )

            return kernel_fused_elementwise_compose_inner_deg1(
                data_shape,
                jnp_dtype,
                dim,
                outer_degree=outer_degree,
                function_index=function_index,
                compute_dtype=compute_dtype,
                return_jax_ffi_flag=return_jax_ffi_flag,
                **kwargs,
            )
        else:
            from jnp_bounds.warp_kernels.compose_polynomials.compose_inner_deg1 import (
                kernel_compose_inner_deg1_polynomials,
            )

            return kernel_compose_inner_deg1_polynomials(
                data_shape,
                jnp_dtype,
                dim,
                outer_degree=outer_degree,
                compute_dtype=compute_dtype,
                return_jax_ffi_flag=return_jax_ffi_flag,
                **kwargs,
            )

    # Group B: inner==outer
    if inner_degree != outer_degree:
        raise ValueError(
            f"Unsupported (inner_degree={inner_degree}, outer_degree={outer_degree}). "
            f"Only inner=1 with outer>1 (Group A) or inner==outer (Group B) are supported."
        )

    N = inner_degree

    if N == 1:
        if fused:
            from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree1 import (
                kernel_fused_elementwise_compose_degree1,
            )

            return kernel_fused_elementwise_compose_degree1(
                data_shape,
                jnp_dtype,
                dim,
                function_index=function_index,
                compute_dtype=compute_dtype,
                return_jax_ffi_flag=return_jax_ffi_flag,
                **kwargs,
            )
        else:
            from jnp_bounds.warp_kernels.compose_polynomials.degree1 import (
                kernel_compose_degree1_polynomials,
            )

            return kernel_compose_degree1_polynomials(
                data_shape,
                jnp_dtype,
                dim,
                compute_dtype=compute_dtype,
                return_jax_ffi_flag=return_jax_ffi_flag,
                **kwargs,
            )

    elif N == 2:
        if fused:
            from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import (
                kernel_fused_elementwise_compose_degree2,
            )

            return kernel_fused_elementwise_compose_degree2(
                data_shape,
                jnp_dtype,
                dim,
                function_index=function_index,
                compute_dtype=compute_dtype,
                return_jax_ffi_flag=return_jax_ffi_flag,
                **kwargs,
            )
        else:
            from jnp_bounds.warp_kernels.compose_polynomials.degree2 import (
                kernel_compose_degree2_polynomials,
            )

            return kernel_compose_degree2_polynomials(
                data_shape,
                jnp_dtype,
                dim,
                compute_dtype=compute_dtype,
                return_jax_ffi_flag=return_jax_ffi_flag,
                **kwargs,
            )

    elif N == 3:
        if fused:
            from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree3 import (
                kernel_fused_elementwise_compose_degree3,
            )

            return kernel_fused_elementwise_compose_degree3(
                data_shape,
                jnp_dtype,
                dim,
                function_index=function_index,
                compute_dtype=compute_dtype,
                return_jax_ffi_flag=return_jax_ffi_flag,
                **kwargs,
            )
        else:
            from jnp_bounds.warp_kernels.compose_polynomials.degree3 import (
                kernel_compose_degree3_polynomials,
            )

            return kernel_compose_degree3_polynomials(
                data_shape,
                jnp_dtype,
                dim,
                compute_dtype=compute_dtype,
                return_jax_ffi_flag=return_jax_ffi_flag,
                **kwargs,
            )

    else:
        raise ValueError(f"Unsupported degree N={N}. Only N=1, 2, 3 are implemented.")
