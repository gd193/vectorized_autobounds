"""Per-primitive Warp device code, written once for every dtype and degree.

A primitive module writes plain device functions annotated with ``Real`` (its
working float) and ``Interval`` (a ``[lower, upper]`` pair) and registers them
with ``WarpPrimitive``. Each (dtype, degree) gets its own compiled copy, with
``Real`` and ``Interval`` bound to the concrete Warp types and these names
bound at compile time:

    D      enclosure degree
    EPS    machine epsilon of the dtype
    TINY   smallest normal value
    GUARD  8*TINY, the absolute guard against flushed subnormals
    MAX    largest finite value

plus whatever the primitive's ``setup(dtype, degree)`` returns (dtype-rounded
tables, helper device functions) and ``rules(dtype, degree, functions)``
returns (device functions built from this specialization's own functions,
e.g. a shared turning-point rule around ``ratio``). Declare such module names
with ``bound_in_setup``. Write ``Real(x)`` for a constant of the working dtype
and branch or unroll on ``wp.static(...)`` of bound names. Functions
registered together see each other's specializations, so ``top`` calls the
``ratio`` of its own dtype and degree.

Warp evaluates ``wp.static`` when a function is declared, so constants are
bound before the copies are made; names only called (not in ``wp.static``)
resolve when a kernel compiles, which lets ``rules`` use the copies. Building
fails if a declared name stays unbound or a bound name shadows a Warp operator.

This is the closure-factory pattern done once: each copy is the function with
rebound globals, compiled like a hand-written per-dtype factory, and Warp's
module hash covers every bound value.
"""

import hashlib
import types
from collections.abc import Callable
from typing import Any

import numpy as np
import warp as wp

from jnp_bounds.warp_kernels.common.scalar_enclosures import (
    enclosure_from,
    fixed_coefficients_function,
    numpy_dtype,
)
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, enclosure_type


class _Placeholder:
    """A type name bound per specialization; never compiled itself."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return self.name


Real = _Placeholder("Real")
Interval = _Placeholder("Interval")
D = _Placeholder("D")
EPS = _Placeholder("EPS")
TINY = _Placeholder("TINY")
GUARD = _Placeholder("GUARD")
MAX = _Placeholder("MAX")


def bound_in_setup(name: str) -> _Placeholder:
    """Declare a module name that ``setup`` binds per dtype and degree."""
    return _Placeholder(name)


@wp.func
def lower(bounds: Any):
    return bounds[0]


@wp.func
def upper(bounds: Any):
    return bounds[1]


_OPERATOR_BUILTINS = frozenset(
    {
        "add",
        "sub",
        "mul",
        "div",
        "floordiv",
        "pow",
        "mod",
        "pos",
        "neg",
        "unot",
        "bit_and",
        "bit_or",
        "bit_xor",
        "invert",
        "lshift",
        "rshift",
    }
)


def _specialize(function: Callable, namespace: dict, suffix: str) -> wp.Function:
    bound = {Real: namespace["Real"], Interval: namespace["Interval"]}
    copy = types.FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    copy.__qualname__ = f"{function.__qualname__}__{suffix}"
    copy.__module__ = function.__module__
    copy.__annotations__ = {
        name: bound.get(annotation, annotation)
        for name, annotation in function.__annotations__.items()
    }
    return wp.func(copy)


class WarpPrimitive:
    """Scalar enclosure device functions of one primitive, per dtype and degree.

    ratio(c, x) -> Interval   outward bound on the degree-D remainder ratio
    native(c) -> (p0, p1, p2) native JAX value and JVP chain at c
    top(c, lo, hi) -> Interval  top coefficient on [lo, hi], c inside
    domain(c, lo, hi) -> Real   optional: c, or NaN off the domain, which
                                makes every enclosure output NaN
    helpers                     further device functions these call

    With ``top_takes_native``, top is top(c, lo, hi, p0, p1, p2) and receives
    native's values, so work shared at the center is done once (sin, cos).
    ``params`` names static parameters (e.g. pow's exponent); each value set
    is its own specialization and reaches ``setup`` and ``rules`` as keywords.
    """

    def __init__(
        self,
        name: str,
        degrees: tuple[int, ...],
        *,
        ratio: Callable,
        native: Callable,
        top: Callable,
        domain: Callable | None = None,
        top_takes_native: bool = False,
        helpers: tuple[Callable, ...] = (),
        params: tuple[str, ...] = (),
        setup: Callable[..., dict] | None = None,
        rules: Callable[..., dict] | None = None,
    ):
        self.name = name
        self.degrees = degrees
        self.params = params
        self._functions = (ratio, native, top, *((domain,) if domain else ()), *helpers)
        self._domain = domain
        self._top_takes_native = top_takes_native
        self._setup = setup
        self._rules = rules
        self._specialized: dict[tuple, dict[str, wp.Function]] = {}
        self._enclosures: dict[tuple, wp.Function] = {}

    def _key(self, dtype: type, degree: int, params: dict) -> tuple:
        if set(params) != set(self.params):
            raise ValueError(f"Warp {self.name} takes params {self.params}, got {tuple(params)}")
        return (dtype, degree, *((name, params[name]) for name in self.params))

    def functions(self, dtype: type, degree: int, **params) -> dict[str, wp.Function]:
        """The specialized device functions by name, built once per specialization."""
        key = self._key(dtype, degree, params)
        if key not in self._specialized:
            self._specialized[key] = self._build(dtype, degree, params)
        return self._specialized[key]

    def _build(self, dtype: type, degree: int, params: dict) -> dict[str, wp.Function]:
        if dtype not in (wp.float32, wp.float64):
            raise ValueError(f"Warp {self.name} supports float32 and float64")
        if degree not in self.degrees:
            raise ValueError(f"Warp {self.name} supports degrees {self.degrees}")
        info = np.finfo(numpy_dtype(dtype))
        namespace = dict(self._functions[0].__globals__)
        namespace.update(
            Real=dtype,
            Interval=dtype_to_vec2_map[dtype],
            D=degree,
            EPS=float(info.eps),
            TINY=float(info.tiny),
            GUARD=float(8 * info.tiny),
            MAX=float(info.max),
        )
        # wp.static() is evaluated at declaration: bind constants first.
        if self._setup is not None:
            namespace.update(self._setup(dtype, degree, **params))
        # Primitives sharing functions (sin, cos) need distinct Warp function keys.
        suffix = f"{self.name}_{dtype.__name__}_d{degree}"
        if params:
            digest = hashlib.sha256(repr(sorted(params.items())).encode()).hexdigest()[:12]
            suffix = f"{suffix}_{digest}"
        specialized = {f.__name__: _specialize(f, namespace, suffix) for f in self._functions}
        # Called names resolve when a kernel compiles, so rules may use the copies.
        namespace.update(specialized)
        if self._rules is not None:
            namespace.update(self._rules(dtype, degree, specialized, **params))
        if unbound := sorted(k for k, v in namespace.items() if isinstance(v, _Placeholder)):
            raise ValueError(f"{self.name} leaves {unbound} unbound for {suffix}")
        # Warp lowers `a + b` to a call named "add", looked up in these globals
        # first: a bound `add` would silently replace every `+`.
        if shadowed := _OPERATOR_BUILTINS & namespace.keys():
            raise ValueError(f"{self.name} binds Warp operator names {sorted(shadowed)}")
        return specialized

    def ratio(self, dtype: type, degree: int, **params) -> wp.Function:
        return self.functions(dtype, degree, **params)[self._functions[0].__name__]

    def enclosure(self, dtype: type, degree: int, **params) -> wp.Function:
        """enclose(c, lo, hi) -> ``enclosure_type(dtype, degree)``."""
        key = self._key(dtype, degree, params)
        if key not in self._enclosures:
            functions = self.functions(dtype, degree, **params)
            native, top = (functions[f.__name__] for f in self._functions[1:3])
            assemble = _enclosure_passing_native if self._top_takes_native else enclosure_from
            enclose = assemble(dtype, degree, native, top)
            if self._domain is not None:
                enclose = _with_domain(dtype, degree, functions[self._domain.__name__], enclose)
            self._enclosures[key] = enclose
        return self._enclosures[key]

    def implementation(
        self,
        *,
        path=None,
        centered=None,
        reciprocal_valid=None,
        candidates=(),
        stationary=None,
        native_headers=None,
        value_range=None,
    ):
        """Expose scalar factories and register-local hooks for the shared plan."""
        from jnp_bounds.warp_kernels.protocols import (
            CompositionHooks,
            WarpEnclosureSpec,
            WarpImplementation,
        )

        return WarpImplementation(
            native_headers=native_headers,
            enclosures=tuple(
                WarpEnclosureSpec(
                    degree,
                    lambda dtype, degree=degree, **params: self.enclosure(dtype, degree, **params),
                    params=self.params,
                    ratio=lambda dtype, degree=degree, **params: self.ratio(
                        dtype, degree, **params
                    ),
                )
                for degree in self.degrees
            ),
            value_range=value_range,
            hooks=CompositionHooks(
                lambda dtype, degree, **params: self.functions(dtype, degree, **params)["native"],
                path=path,
                centered=centered,
                reciprocal_valid=reciprocal_valid,
                candidates=candidates,
                stationary=stationary,
            ),
        )


def _enclosure_passing_native(dtype: type, degree: int, native: wp.Function, top: wp.Function):
    enclosure = enclosure_type(dtype, degree)
    fixed_from = fixed_coefficients_function(dtype, degree)

    @wp.func
    def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
        p0, p1, p2 = native(c)
        return enclosure(fixed_from(p0, p1, p2), top(c, lo, hi, p0, p1, p2))

    return enclose


def _with_domain(dtype: type, degree: int, domain: wp.Function, enclose: wp.Function):
    enclosure = enclosure_type(dtype, degree)

    @wp.func
    def checked(c: dtype, lo: dtype, hi: dtype) -> enclosure:
        return enclose(domain(c, lo, hi), lo, hi)

    return checked
