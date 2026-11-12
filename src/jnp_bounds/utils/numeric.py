import numpy as np
from numpy.typing import NDArray as np_NDArray


def get_indices_void_view(
    rows: np_NDArray[np.integer], targets: np_NDArray[np.integer]
) -> np_NDArray[np.intp]:
    """Map known integer target rows into rows with the same dtype and width."""
    # Byte views require contiguous rows; exponent metadata can contain slices.
    rows, targets = np.ascontiguousarray(rows), np.ascontiguousarray(targets)
    dtype_row = np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))
    row_keys, target_keys = rows.view(dtype_row).ravel(), targets.view(dtype_row).ravel()
    order = np.argsort(row_keys)
    return order[np.searchsorted(row_keys, target_keys, sorter=order)]
