"""Warp mathematics, array launchers and static extension contracts."""

from .api import (
    build_cubic_bound_kernel,
    build_enclosure_kernel,
    build_kernel,
    build_quadratic_distance_kernel,
    build_ray_roots_kernel,
    build_stage_kernel,
    compose_enclosure,
    get_composition_functions,
    get_enclosure,
    multiply_enclosures,
    polynomial_range,
    supported_product,
    supported_range,
)
from .common.composition import generic_composition_algorithm
from .common.degree_reduction import degree_reduction_function, polynomial_range_function
from .common.polynomial_roots import (
    cubic_bound_function,
    quadratic_distance_function,
    real_root_function,
    restriction_function,
)
from .protocols import (
    CompositionAlgorithm,
    CompositionCapability,
    CompositionFactory,
    CompositionFunctions,
    EnclosureFactory,
    RegisterStage,
    TransferStages,
    WarpEnclosureSpec,
    WarpImplementation,
)

__all__ = [
    "CompositionAlgorithm",
    "CompositionCapability",
    "CompositionFactory",
    "CompositionFunctions",
    "EnclosureFactory",
    "RegisterStage",
    "TransferStages",
    "WarpEnclosureSpec",
    "WarpImplementation",
    "build_cubic_bound_kernel",
    "build_enclosure_kernel",
    "build_kernel",
    "build_quadratic_distance_kernel",
    "build_ray_roots_kernel",
    "build_stage_kernel",
    "compose_enclosure",
    "cubic_bound_function",
    "degree_reduction_function",
    "generic_composition_algorithm",
    "get_composition_functions",
    "get_enclosure",
    "multiply_enclosures",
    "polynomial_range",
    "polynomial_range_function",
    "quadratic_distance_function",
    "real_root_function",
    "restriction_function",
    "supported_product",
    "supported_range",
]
