"""Log Warp implementation: scalar enclosures, generic composition and quadratic secant transfer."""

from .enclosures import LOG, value_range

__all__ = ["implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...composition.hooks import monotone_path
    from ...protocols import Candidate
    from .hooks import centered_candidate, positive_domain

    return LOG.implementation(
        path=lambda dtype, dim, unchecked: monotone_path(
            dtype,
            dim,
            LOG.ratio(dtype, 1),
            LOG.functions(dtype, 1)["top"],
            positive_domain(dtype),
            increasing=False,
        ),
        candidates=(Candidate("centered", centered_candidate, "centered", ranges=("offset", "U")),),
        value_range=value_range,
    )
