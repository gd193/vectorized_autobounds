"""Cos Warp provider: cos = sin', on the periodic core in ``primitives.sin``."""

from ..sin.enclosures import cos_linear_ratio_function, cos_quadratic_ratio_function

__all__ = ["cos_linear_ratio_function", "cos_quadratic_ratio_function", "provider"]


def provider():
    """Describe this primitive without importing launch orchestration."""
    from ..sin import sincos_provider

    return sincos_provider(1, "cos")
