from typing import Tuple
import warp as wp

def get_stride(data_shape: Tuple[int, ...]) -> int:
    stride = 1
    for dim in data_shape:
        stride *= dim
    return stride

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
        raise ValueError(f"Unsupported number of dimensions: {ndim}. Supported dimensions are 1 to 4.")
