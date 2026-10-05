"""Stable mathematical identities used by graph bindings and backend providers.

This registry describes functions, not backend capabilities. Static parameters
belong to the mathematical primitive; a provider is an implementation reference.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PrimitiveBinding:
    identity: str
    static_params: tuple[tuple[str, Any], ...] = ()
    provider: Callable | None = None
    jax_provider: str | None = None
    warp_provider: str | None = None

    def __post_init__(self):
        if not self.identity:
            raise ValueError("primitive identity must be nonempty")
        if len({name for name, _ in self.static_params}) != len(self.static_params):
            raise ValueError("duplicate primitive static parameter")


def bind_provider(
    provider: Callable,
    identity: str,
    *,
    jax_provider: str | None = None,
    warp_provider: str | None = None,
    **static_params,
) -> Callable:
    """Attach explicit mathematical identity to an enclosure provider."""
    provider.primitive_binding = PrimitiveBinding(  # type: ignore[attr-defined]
        identity=identity,
        static_params=tuple(sorted(static_params.items())),
        provider=provider,
        jax_provider=jax_provider,
        warp_provider=warp_provider,
    )
    return provider


def binding_for_provider(provider: Callable | None) -> PrimitiveBinding | None:
    """Return declared identity, without guessing from callable identity or name."""
    return getattr(provider, "primitive_binding", None)
