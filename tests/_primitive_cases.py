"""Expand configured scalar profiles into batched groups of named cases."""

import tomllib
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from jnp_bounds.primitives import catalog
from tests._primitive_references import PRIMITIVES


@cache
def settings() -> dict:
    with (Path(__file__).parent / "data" / "primitive_cases.toml").open("rb") as stream:
        return tomllib.load(stream)


@dataclass(frozen=True)
class ScalarCase:
    dtype: str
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


@dataclass(frozen=True)
class ScalarGroup:
    """All cases of one profile sharing primitive, dtype, degree and execution.

    Groups with the same execution share one evaluation. Each case retains
    its profile name and geometry in numerical failure reports.
    """

    profile: str
    primitive: str
    dtype: str
    degree: int
    backend: str
    representation: str
    cases: tuple[ScalarCase, ...]

    @property
    def id(self) -> str:
        return f"{self.profile}-{self.dtype}-d{self.degree}-{self.backend}-{self.representation}"

    def inputs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Center, lower and upper arrays in the group dtype."""
        columns = zip(*(case.inputs() for case in self.cases), strict=True)
        return tuple(np.asarray(column, dtype=self.dtype) for column in columns)

    def labels(self) -> list[str]:
        return [f"m={c.midpoint} w={c.width} c={c.center_fraction}" for c in self.cases]


@cache
def scalar_groups() -> list[ScalarGroup]:
    """Validated groups for every profile, backend and representation."""
    config = settings()
    fractions = config["sampling"]["fractions"]
    if not {0, 1}.issubset(fractions) or any(not 0 <= f <= 1 for f in fractions):
        raise ValueError("Sampling fractions must lie in [0,1] and include both endpoints")
    axes_keys = {"dtypes", "degrees", "backends", "midpoints", "widths", "center_fractions"}
    groups, names = [], set()
    for profile in config["scalar"]:
        entry = config["scalar_defaults"] | profile
        # One primitive, or the same geometry for several: "name[primitive]" each.
        keys = set(entry) - axes_keys
        if keys not in ({"name", "primitive"}, {"name", "primitives"}) or (
            set(entry) - keys != axes_keys
        ):
            raise ValueError(f"Invalid scalar profile: {entry}")
        if "primitive" in entry:
            profiles = [entry]
        else:
            if not isinstance(entry["primitives"], list) or not entry["primitives"]:
                raise ValueError(f"Invalid scalar profile primitives: {entry}")
            profiles = [
                {**entry, "name": f"{entry['name']}[{primitive}]", "primitive": primitive}
                for primitive in entry["primitives"]
            ]
        for profile in profiles:
            if profile["name"] in names:
                raise ValueError(f"Duplicate scalar profile: {profile['name']}")
            names.add(profile["name"])
            groups += _profile_groups(config, profile)
    named = {g.primitive for g in groups}
    if named != PRIMITIVES.keys():
        raise ValueError(f"Scalar profiles and references differ: {named ^ PRIMITIVES.keys()}")
    referenced = {ref.primitive for ref in PRIMITIVES.values()}
    if referenced != catalog.primitives():
        raise ValueError(f"Missing catalog coverage: {referenced ^ catalog.primitives()}")
    for name, ref in PRIMITIVES.items():
        provider = catalog.get(ref.primitive)
        requested = {
            ("jax" if g.backend == "jax_jit" else g.backend) for g in groups if g.primitive == name
        }
        if requested != provider.backends:
            raise ValueError(
                f"{name}: profiles request {requested}, provider has {provider.backends}"
            )
        if provider.jax is not None:
            check_scalar_degrees(groups, name, "jax", provider.jax.enclosures)
    return groups


def check_scalar_degrees(groups, name, backend, enclosures):
    expected = {row.degree for row in enclosures if row.degree > 0}
    covered = {g.degree for g in groups if g.primitive == name and g.backend.startswith(backend)}
    if covered != expected:
        raise ValueError(f"{name}: {backend} profiles cover {covered}, expected {expected}")


def _profile_groups(config: dict, profile: dict) -> list[ScalarGroup]:
    groups = []
    axes = [
        profile[key]
        for key in ("dtypes", "degrees", "midpoints", "widths", "center_fractions", "backends")
    ]
    if any(not isinstance(axis, list) or not axis for axis in axes):
        raise ValueError("Every scalar axis must be an explicit nonempty list")
    if any(type(d) is not int or d < 1 for d in profile["degrees"]):
        raise ValueError("Need positive integer degrees")
    for dtype in profile["dtypes"]:
        if dtype not in ("float32", "float64"):
            raise ValueError("Need float32/float64 inputs")
        cases = tuple(
            ScalarCase(dtype, midpoint, width, fraction)
            for midpoint, width, fraction in product(
                profile["midpoints"], profile["widths"], profile["center_fractions"]
            )
        )
        for case in cases:
            case.inputs()  # Reject malformed geometry before any backend executes.
        for degree, backend in product(profile["degrees"], profile["backends"]):
            representations = config["executions"].get(backend)
            if backend not in ("jax", "jax_jit", "warp") or not representations:
                raise ValueError(f"Unknown backend or no representation: {backend}")
            for representation in representations:
                if representation not in ("endpoints", "midpoint_radius"):
                    raise ValueError(f"Unknown interval representation {representation}")
                if backend == "warp" and representation != "endpoints":
                    raise ValueError("Standalone Warp enclosures expose endpoint storage")
                groups.append(
                    ScalarGroup(
                        profile["name"],
                        profile["primitive"],
                        dtype,
                        degree,
                        backend,
                        representation,
                        cases,
                    )
                )
    return groups
