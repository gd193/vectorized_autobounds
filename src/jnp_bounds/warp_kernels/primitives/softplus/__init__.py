"""Softplus Warp implementation: scalar enclosures, the cheap transfer and generic composition."""

from .enclosures import SOFTPLUS


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from .candidates import path_hooks, softplus_convex, softplus_scalar

    return SOFTPLUS.implementation(
        path=lambda dtype, dim: path_hooks(dtype),
        candidates=(
            ("softplus_scalar", softplus_scalar),
            ("softplus_convex", softplus_convex),
        ),
    )
