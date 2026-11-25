"""Softplus Warp implementation: scalar enclosures, the cheap transfer and generic composition."""

from .enclosures import SOFTPLUS


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...protocols import Candidate
    from .candidates import path_hooks, softplus_convex, softplus_scalar

    return SOFTPLUS.implementation(
        path=lambda dtype, dim, unchecked: path_hooks(dtype, unchecked=unchecked),
        candidates=(
            Candidate("softplus_scalar", softplus_scalar, "centered"),
            Candidate("softplus_convex", softplus_convex, coefficientwise=True, unchecked_safe=True),
        ),
    )
