"""Warp enclosure construction API and static extension contracts."""

from .api import (
    build_enclosure_kernel,
    build_kernel,
    build_stage_kernel,
    compose_enclosure,
    get_composition_functions,
    get_enclosure,
    multiply_enclosures,
    polynomial_range,
    supported_composition_layouts,
    supported_product,
    supported_range,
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
    RegisterStage,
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
    "RegisterStage",
    "TransferStages",
    "build_enclosure_kernel",
    "build_kernel",
    "build_stage_kernel",
    "compose_enclosure",
    "degree_reduction_function",
    "generic_composition_algorithm",
    "get_composition_functions",
    "get_enclosure",
    "get_provider",
    "multiply_enclosures",
    "polynomial_range",
    "polynomial_range_function",
    "register_provider",
    "supported_composition_layouts",
    "supported_product",
    "supported_range",
]
