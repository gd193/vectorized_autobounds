"""Permanent provider registrations and bind-time rules for native composition."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import DTypeLike

from jnp_bounds.primitive_constants.pow import inverse_parameters
from jnp_bounds.primitives import power
from jnp_bounds.primitives.composition import Params

Providers = tuple[tuple[str, str], ...]
Algorithm = Literal["generic", "specialized"]
ALGORITHMS = ("generic", "specialized")


@dataclass(frozen=True)
class NativeTarget:
    primitive: str
    provider_id: str
    algorithm_name: str
    algo_header: str
    algo_cpp: str
    prim_header: str
    prim_cpp: str
    extra_cpp: str = ""
    params: Params = ()
    heavy_registers: bool = False
    allows_cluster: bool = True


@dataclass(frozen=True)
class RuleSpec:
    degree: int
    algorithm_name: str
    algo_header: str
    algo_cpp: str
    dimensions: tuple[int, ...] = ()
    when: Callable[[np.dtype, Params], bool] | None = None
    use_sharp_prim: bool = False
    heavy_registers: bool = False


@dataclass(frozen=True)
class ProviderSpec:
    primitive: str
    id: str
    prim_header: str
    prim_cpp: str
    sharp_prim_cpp: str | None = None
    param_names: tuple[str, ...] = ()
    rules: tuple[RuleSpec, ...] = ()
    specialize: Callable[[np.dtype, int, Params], tuple[Params, str]] | None = None


_providers: dict[tuple[str, str], ProviderSpec] = {}
_defaults: dict[str, str] = {}


def register(spec: ProviderSpec, *, default: bool = False) -> None:
    """Register a provider without replacing an existing provider or default."""
    key = spec.primitive, spec.id
    if not spec.primitive or not spec.id:
        raise ValueError("Providers need a primitive and an id")
    if key in _providers:
        raise ValueError(f"Native provider already registered: {key}")
    if default and spec.primitive in _defaults:
        raise ValueError(f"Default native provider already registered for {spec.primitive!r}")
    _providers[key] = spec
    if default:
        _defaults[spec.primitive] = spec.id


def primitives() -> frozenset[str]:
    return frozenset(primitive for primitive, _ in _providers)


def providers(selection: Mapping[str, str] | Providers | None = None) -> Providers:
    """Canonicalize explicit provider choices. Omitted primitives use defaults."""
    pairs = dict(selection or ())
    for primitive, provider in pairs.items():
        if (primitive, provider) not in _providers:
            raise ValueError(f"Unknown native provider {provider!r} for primitive {primitive!r}")
    return tuple(sorted(pairs.items()))


def get(primitive: str, provider: str | None = None) -> ProviderSpec:
    selected = _defaults.get(primitive) if provider is None else provider
    if selected is not None and (spec := _providers.get((primitive, selected))) is not None:
        return spec
    raise NotImplementedError(f"No native provider {selected!r} for primitive {primitive!r}")


def select(primitive: str, selection: Providers) -> ProviderSpec:
    return get(primitive, dict(selection).get(primitive))


def validate_degree(degree: int) -> None:
    if degree > 3:
        raise NotImplementedError(f"Degrees above 3 are not supported (got degree={degree})")
    if degree not in (1, 2, 3):
        raise ValueError(
            f"Native composition requires degrees one through three (got degree={degree})"
        )


def validate_algorithm(algorithm: Algorithm) -> None:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown composition algorithm {algorithm!r}")


def validate_signature(dim: int, degree: int, dtype: np.dtype) -> None:
    """Check the register types available to composition and arithmetic clusters."""
    if dim not in (1, 2, 3):
        raise ValueError(
            f"Native composition requires dimensions one through three (got dim={dim})"
        )
    validate_degree(degree)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"Native composition requires float32 or float64 coefficients, got {dtype}")


def select_target(
    primitive: str,
    algorithm: Algorithm,
    params: Params,
    *,
    dim: int,
    degree: int,
    dtype: DTypeLike,
    provider: str | None = None,
) -> NativeTarget:
    """Resolve the native primitive and the first applicable specialized rule."""
    dtype = np.dtype(dtype)
    validate_signature(dim, degree, dtype)
    dim, degree = int(dim), int(degree)
    validate_algorithm(algorithm)
    spec = get(primitive, provider)
    names = frozenset(name for name, _ in params)
    if names != frozenset(spec.param_names):
        raise NotImplementedError(
            f"{spec.id!r} requires parameters {sorted(spec.param_names)}, got {sorted(names)}"
        )
    if len(names) != len(params):
        raise ValueError("Native composition parameters must have unique names")
    params = tuple(sorted(params))
    extra_cpp = ""
    if spec.specialize is not None:
        params, extra_cpp = spec.specialize(dtype, degree, params)

    algorithm_name, algo_header, algo_cpp = "Generic", "generic.hpp", "jnp::algo::Generic"
    prim_cpp = spec.prim_cpp
    allows_cluster = (dim, degree) != (3, 3)  # Generic cubic in 3D uses a large register file.
    heavy_registers = False
    if algorithm == "specialized":
        for rule in spec.rules:
            if (
                degree == rule.degree
                and (not rule.dimensions or dim in rule.dimensions)
                and (rule.when is None or rule.when(dtype, params))
            ):
                algorithm_name, algo_header, algo_cpp = (
                    rule.algorithm_name,
                    rule.algo_header,
                    rule.algo_cpp,
                )
                allows_cluster = True
                heavy_registers = rule.heavy_registers
                if rule.use_sharp_prim and spec.sharp_prim_cpp is not None:
                    prim_cpp = spec.sharp_prim_cpp
                break

    return NativeTarget(
        primitive,
        spec.id,
        algorithm_name,
        algo_header,
        algo_cpp,
        spec.prim_header,
        prim_cpp,
        extra_cpp=extra_cpp,
        params=params,
        allows_cluster=allows_cluster,
        heavy_registers=heavy_registers,
    )


def _rule(
    degree: int,
    name: str,
    header: str,
    dimensions: tuple[int, ...] = (),
    *,
    when: Callable[[np.dtype, Params], bool] | None = None,
    use_sharp_prim: bool = False,
    heavy_registers: bool = False,
) -> RuleSpec:
    return RuleSpec(
        degree,
        name,
        header,
        f"jnp::algo::{name}",
        dimensions,
        when,
        use_sharp_prim,
        heavy_registers,
    )


def _reciprocal(_: np.dtype, params: Params) -> bool:
    return dict(params)["exponent"] == -1


def _positive_noninteger(dtype: np.dtype, params: Params) -> bool:
    values = dict(params)
    exponent = cast("float | int", values["exponent"])
    native = cast("str", values["native"])
    return (
        exponent > 0
        and not exponent.is_integer()
        and inverse_parameters(exponent, native, dtype) is not None
    )


_SHARP_SCALAR = _rule(2, "SharpScalar", "sharp.hpp", (1,))
_FP32_SHARP_SCALAR = _rule(
    2,
    "SharpScalar",
    "sharp.hpp",
    (1,),
    when=lambda dtype, _: dtype == np.dtype(np.float32),
    use_sharp_prim=True,
    heavy_registers=True,
)
_PATH = _rule(2, "Path", "path.hpp")
_RECIPROCAL = _rule(2, "Reciprocal", "centered.hpp", when=_reciprocal)
_CENTERED = _rule(2, "Centered", "centered.hpp")
_POSITIVE_POWER = _rule(2, "PositivePower", "centered.hpp", when=_positive_noninteger)

register(
    ProviderSpec(
        "exp",
        "exp",
        "exp.hpp",
        "jnp::prim::Exp<T>",
        rules=(_SHARP_SCALAR, _rule(2, "MonotonePath", "path.hpp")),
    ),
    default=True,
)
register(
    ProviderSpec(
        "softplus",
        "softplus",
        "softplus.hpp",
        "jnp::prim::Softplus<T>",
        rules=(
            _SHARP_SCALAR,
            _rule(2, "SharedPath", "shared_path.hpp", (2,)),
            _rule(2, "PathConvex", "path.hpp", (3,)),
            _rule(3, "Cubic", "path.hpp", (1,)),
        ),
    ),
    default=True,
)
for _name, _cpp in (("tanh", "Tanh"), ("sigmoid", "Sigmoid")):
    register(
        ProviderSpec(
            _name, _name, f"{_name}.hpp", f"jnp::prim::{_cpp}<T>", rules=(_SHARP_SCALAR, _PATH)
        ),
        default=True,
    )
for _name, _header, _cpp in (
    ("sin", "sin_cos.hpp", "Sin"),
    ("cos", "sin_cos.hpp", "Cos"),
    ("swish", "swish.hpp", "Swish"),
    ("gelu", "gelu.hpp", "Gelu"),
):
    register(
        ProviderSpec(_name, _name, _header, f"jnp::prim::{_cpp}<T>", rules=(_PATH,)),
        default=True,
    )
    register(
        ProviderSpec(
            _name,
            f"{_name}/sharp",
            _header,
            f"jnp::prim::{_cpp}<T>",
            sharp_prim_cpp=f"jnp::prim::{_cpp}Sharp",
            rules=(_FP32_SHARP_SCALAR, _PATH),
        )
    )
register(
    ProviderSpec(
        "log",
        "log",
        "log.hpp",
        "jnp::prim::Log<T>",
        rules=(_SHARP_SCALAR, _rule(2, "LogPath", "centered.hpp")),
    ),
    default=True,
)
register(
    ProviderSpec(
        "pow",
        "pow",
        "pow.hpp",
        "jnp::prim::Pow<T, PowCfg>",
        param_names=("exponent", "native"),
        rules=(_SHARP_SCALAR, _RECIPROCAL, _POSITIVE_POWER, _CENTERED),
        specialize=power.specialize,
    ),
    default=True,
)
register(
    ProviderSpec(
        "ipow",
        "ipow",
        "pow.hpp",
        "jnp::prim::Pow<T, PowCfg>",
        param_names=("exponent",),
        rules=(_SHARP_SCALAR, _RECIPROCAL, _CENTERED),
        specialize=power.specialize,
    ),
    default=True,
)
