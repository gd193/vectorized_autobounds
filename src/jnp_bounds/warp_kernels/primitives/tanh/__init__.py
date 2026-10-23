"""Tanh Warp implementation: scalar enclosures with common generic composition."""

from .enclosures import TANH

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    return TANH.implementation()
