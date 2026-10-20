"""Cos Warp implementation: cos = sin', on the periodic core in ``primitives.sin``."""

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ..sin import sincos_implementation

    return sincos_implementation(1)
