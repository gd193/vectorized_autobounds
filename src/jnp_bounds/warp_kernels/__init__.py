"""Warp enclosure construction API and static extension contracts."""

from .api import (
    build_enclosure_kernel,
    build_kernel,
    compose_enclosure,
    get_composition_functions,
    get_enclosure,
    supported_composition_layouts,
)
from .common.composition import generic_composition_algorithm
from .common.degree_reduction import degree_reduction_function, polynomial_range_function
from .protocols import (
    CompositionAlgorithm,
    CompositionCapability,
    CompositionFactory,
    CompositionFunctions,
    EnclosureFactory,
    EnclosureProvider,
    EnclosureSpec,
    TransferStages,
)
from .registry import get_provider, register_provider

__all__ = [
    "CompositionAlgorithm",
    "CompositionCapability",
    "CompositionFactory",
    "CompositionFunctions",
    "EnclosureFactory",
    "EnclosureProvider",
    "EnclosureSpec",
    "TransferStages",
    "build_enclosure_kernel",
    "build_kernel",
    "compose_enclosure",
    "degree_reduction_function",
    "generic_composition_algorithm",
    "get_composition_functions",
    "get_enclosure",
    "get_provider",
    "polynomial_range_function",
    "register_provider",
    "supported_composition_layouts",
]
