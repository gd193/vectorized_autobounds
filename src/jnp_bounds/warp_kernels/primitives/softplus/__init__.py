"""Softplus Warp enclosures and composition hooks."""

from .enclosures import SOFTPLUS, value_range


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from .candidates import path_hooks, softplus_convex
    from .stationary import stationary

    return SOFTPLUS.implementation(
        path=lambda dtype, dim: path_hooks(dtype),
        stationary=stationary,
        candidates=(("softplus_convex", softplus_convex),),
        value_range=value_range,
    )
