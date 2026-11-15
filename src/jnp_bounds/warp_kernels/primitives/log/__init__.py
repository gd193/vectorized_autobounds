"""Log Warp implementation: scalar enclosures, generic composition and quadratic secant transfer."""

from .enclosures import LOG, value_range

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...common.composition import monotone_quadratic_algorithms

    return LOG.implementation(
        compositions=monotone_quadratic_algorithms(
            LOG,
            positive_domain=True,
        ),
        value_range=value_range,
    )
