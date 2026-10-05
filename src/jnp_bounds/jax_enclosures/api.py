"""Resolve a JAX scalar enclosure before entering traced array computation."""

import numpy as np

from jnp_bounds.jax_enclosures.protocols import ScalarEnclosure
from jnp_bounds.jax_enclosures.registry import resolve


def get_enclosure(
    primitive: str, degree: int, *, dtype: np.dtype, provider: str | None = None
) -> ScalarEnclosure:
    """Return the selected scalar enclosure; unsupported requests fail explicitly."""
    spec = resolve(primitive, degree, dtype, provider)
    selected_dtype = np.dtype(dtype)

    def enclosure(center, region):
        if np.dtype(center.dtype) != selected_dtype:
            raise TypeError(f"Selected JAX provider expects {selected_dtype}, got {center.dtype}")
        return spec.enclosure(center, region)

    return enclosure
