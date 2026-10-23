"""Exact-GELU Warp implementation: scalar enclosures with common generic composition."""

from .enclosures import GELU

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    return GELU.implementation()
