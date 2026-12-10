"""Cos Warp implementation: cos = sin', on the periodic core in ``primitives.sin``."""

__all__ = ["implementation", "sharp_implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ..sin import sincos_implementation

    return sincos_implementation(1)


def sharp_implementation():
    """Bind the scalar FP32 quadratic composition for cos."""
    from ..sin.stationary import sharp_periodic

    return sharp_periodic(implementation(), 1)
