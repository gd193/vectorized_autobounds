import warp as wp


def get_stride(data_shape: tuple[int, ...]) -> int:
    stride = 1
    for dim in data_shape:
        stride *= dim
    return stride


def wrap_ffi(
    kernel,
    data_shape: tuple[int, ...],
    output_argnames: list[str],
    return_jax_ffi_flag: bool,
    *,
    output_only_shapes: dict[str, tuple[int, ...]] | None = None,
):
    """Wrap a Warp kernel as a JAX FFI callable if requested.

    All compose/fused kernels use the same jax_kernel() call pattern; this
    function captures that boilerplate. Output-only buffers declare their
    shapes here; they are allocated by FFI, not initialized as dummy inputs.
    Remaining outputs alias their corresponding input buffers.
    """
    if return_jax_ffi_flag:
        from warp.jax_experimental.ffi import jax_kernel

        return jax_kernel(
            kernel,
            launch_dims=data_shape,
            vmap_method="broadcast_all",
            num_outputs=len(output_argnames),
            in_out_argnames=[
                name for name in output_argnames if name not in (output_only_shapes or {})
            ],
            output_dims=output_only_shapes,
        )
    return kernel


def ndim_array_from_shape_dtype(ndim: int, dtype: wp_dtype) -> wp.array:
    """Returns the Warp ndarray type for the given shape and dtype."""
    if ndim == 1:
        return wp.array1d(dtype=dtype)
    elif ndim == 2:
        return wp.array2d(dtype=dtype)
    elif ndim == 3:
        return wp.array3d(dtype=dtype)
    elif ndim == 4:
        return wp.array4d(dtype=dtype)
    else:
        raise ValueError(
            f"Unsupported number of dimensions: {ndim}. Supported dimensions are 1 to 4."
        )
