"""Expand configured scalar profiles into named pytest parameters."""

from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 only.
    import tomli as tomllib


@cache
def settings() -> dict:
    with (Path(__file__).parent / "data" / "primitive_cases.toml").open("rb") as stream:
        return tomllib.load(stream)


@dataclass(frozen=True)
class ScalarCase:
    primitive: str
    dtype: str
    degree: int
    midpoint: float
    width: float
    center_fraction: float

    def inputs(self) -> tuple[np.floating, np.floating, np.floating]:
        """Round midpoint to dtype, then endpoints and expansion center."""
        dtype = np.dtype(self.dtype).type
        if self.width < 0 or not 0 <= self.center_fraction <= 1:
            raise ValueError("Need nonnegative width and center_fraction in [0,1]")
        midpoint = float(dtype(self.midpoint))
        lower, upper = dtype(midpoint - self.width / 2), dtype(midpoint + self.width / 2)
        if not np.all(np.isfinite([lower, upper])):
            raise ValueError("Scalar input endpoints must be finite")
        if self.width > 0 and lower == upper:
            raise ValueError(
                "Nonzero width collapsed in the selected dtype; use width=0 for a point"
            )
        center = dtype(float(lower) + self.center_fraction * (float(upper) - float(lower)))
        return center, lower, upper


def scalar_cases() -> list:
    config = settings()
    fractions = config["sampling"]["fractions"]
    if not {0, 1}.issubset(fractions) or any(not 0 <= f <= 1 for f in fractions):
        raise ValueError("Sampling fractions must lie in [0,1] and include both endpoints")
    parameters, names = [], set()
    required = {
        "name",
        "primitive",
        "dtypes",
        "degrees",
        "backends",
        "midpoints",
        "widths",
        "center_fractions",
    }
    for profile in config["scalar"]:
        if set(profile) != required or profile["name"] in names:
            raise ValueError(f"Invalid or duplicate scalar profile: {profile}")
        names.add(profile["name"])
        axes = [
            profile[key]
            for key in ("dtypes", "degrees", "midpoints", "widths", "center_fractions", "backends")
        ]
        if any(not isinstance(axis, list) or not axis for axis in axes):
            raise ValueError("Every scalar axis must be an explicit nonempty list")
        for dtype, degree, midpoint, width, fraction, backend in product(*axes):
            if dtype not in ("float32", "float64") or type(degree) is not int or degree < 1:
                raise ValueError("Need float32/float64 and positive integer degrees")
            case = ScalarCase(profile["primitive"], dtype, degree, midpoint, width, fraction)
            case.inputs()  # Reject malformed geometry before any backend executes.
            representations = config["executions"][backend]
            if not representations:
                raise ValueError("Each backend needs at least one interval representation")
            for representation in representations:
                if backend not in ("jax", "jax_jit", "warp") or representation not in (
                    "endpoints",
                    "midpoint_radius",
                ):
                    raise ValueError("Unknown backend or interval representation")
                if backend == "warp" and representation != "endpoints":
                    raise ValueError("Standalone Warp enclosures expose endpoint storage")
                parameters.append(
                    pytest.param(
                        (case, backend, representation),
                        id=f"{profile['name']}-{dtype}-d{degree}-m{midpoint}-w{width}-c{fraction}-{backend}-{representation}",
                        marks=[pytest.mark.warp] if backend == "warp" else [],
                    )
                )
    return parameters
