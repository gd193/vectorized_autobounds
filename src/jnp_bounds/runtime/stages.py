"""Native enclosure products and box ranges over stored coefficient buffers."""

from functools import cache
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.primitives.composition import (
    supports_coefficient_layout,
    working_coefficient_layout,
)
from jnp_bounds.types import Interval, IntervalRep, MidpointRadius, MixedIntervalPolynomial

from .compose import (
    _CODECS,
    Representation,
    _components,
    _cpp_type,
    _region_storage,
    _representation,
    _traced_platform,
)
from .ffi import KernelSpec, invoke_kernel

_FLOAT_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))


def _stored_layout(poly: MixedIntervalPolynomial) -> tuple[int, int]:
    return poly.num_real_coeffs, poly.num_interval_coeffs


def _canonical_layout(stored: tuple[int, int]) -> tuple[int, int]:
    fixed, top = stored
    return int(fixed), int(top)


def _readable(poly: MixedIntervalPolynomial, degree: int) -> bool:
    return (
        poly.basis == "monomial"
        and poly.dtype in _FLOAT_DTYPES
        and type(poly.interval_coeffs) in (Interval, MidpointRadius)
        and supports_coefficient_layout(
            _stored_layout(poly), working_coefficient_layout(poly.dim, degree)
        )
    )


def supported_product(a: MixedIntervalPolynomial, b: MixedIntervalPolynomial, degree: int) -> bool:
    """Whether two stored operands can be read in the requested product layout."""
    return (
        1 <= degree <= 3
        and 1 <= a.dim <= 3
        and a.dim == b.dim
        and a.dtype == b.dtype
        and type(a.interval_coeffs) is type(b.interval_coeffs)
        and a.data_shape == b.data_shape
        and _readable(a, degree)
        and _readable(b, degree)
    )


def supported_range(poly: MixedIntervalPolynomial) -> bool:
    """Whether the stored polynomial can be read at its own degree."""
    try:
        degree = poly.degree
    except (KeyError, ValueError):
        return False
    return 1 <= poly.dim <= 3 and 1 <= degree <= 3 and _readable(poly, degree)


def _input(slot: int, scalar: str = "T", *, lane: str = "lane") -> str:
    return f"args.input_ptr<{scalar}>({slot}, args.input_vmap_offset({slot}, {lane}))"


def _output(slot: int, scalar: str = "T", *, lane: str = "out_lane") -> str:
    return f"args.output_ptr<{scalar}>({slot}, args.output_vmap_offset({slot}, {lane}))"


def _kernel(
    name: str, dtype: np.dtype, header: str, body: str, representation: Representation | None = None
) -> KernelSpec:
    includes = '#include "jnp/core/launch.hpp"\n'
    if representation is not None:
        filename, codec = _CODECS[representation]
        includes += f'#include "jnp/core/views.hpp"\n#include "jnp/codecs/{filename}.hpp"\n'
        codec_alias = f"using Codec = jnp::codecs::{codec};\nusing namespace jnp::views;\n"
    else:
        codec_alias = ""
    source = f"""{includes}#include "{header}"

using T = {_cpp_type(dtype)};
using namespace jnp;
{codec_alias}
JNP_HD JNP_FORCEINLINE void body(const LaunchArgs& args, i64 index) {{
    const auto lane = args.decode_lane(index);
    const i64 tid = lane.tid;
{body}
}}
JNP_DEFINE_KERNEL(body)
"""
    return KernelSpec(name, source)


def _coefficient_reader(
    name: str, dim: int, degree: int, stored: tuple[int, int], slot: int, stride: str = "args.batch"
) -> str:
    fixed, top = stored
    lower, upper = (_input(slot + 1), _input(slot + 2)) if top else ("nullptr", "nullptr")
    return (
        f"    const CoeffReader<T, {dim}, {degree}, {fixed}, {top}, Codec> {name}"
        f"{{{_input(slot)}, {lower}, {upper}, {stride}}};"
    )


def _region_reader(dim: int, *, columns: str = "args.batch / features") -> str:
    return f"""    const i64 features = args.scalars[0];
    const RegionReader<T, {dim}, Codec> region{{{_input(0)}, {_input(1)}, {columns}}};
    const i64 query = shared_col(tid, features);
    const auto X = region.load(query);"""


def emit_product_kernel(
    *,
    dtype: np.dtype,
    dim: int,
    degree: int,
    stored_a: tuple[int, int],
    stored_b: tuple[int, int],
    representation: Representation,
) -> KernelSpec:
    return _emit_product_kernel(
        np.dtype(dtype),
        int(dim),
        int(degree),
        _canonical_layout(stored_a),
        _canonical_layout(stored_b),
        representation,
    )


@cache
def _emit_product_kernel(
    dtype: np.dtype,
    dim: int,
    degree: int,
    stored_a: tuple[int, int],
    stored_b: tuple[int, int],
    representation: Representation,
) -> KernelSpec:
    a = _coefficient_reader("a", dim, degree, stored_a, 2)
    b = _coefficient_reader("b", dim, degree, stored_b, 5 if stored_a[1] else 3)
    body = f"""{_region_reader(dim)}
{a}
{b}
    const auto pa = a.load(tid);
    const auto pb = b.load(tid);
    const auto product = jnp::algebra::reduced_product(pa, pb, X);
    const auto out_lane = args.decode_lane(index);
    const CoeffWriter<T, {dim}, {degree}, Codec> output{{
        {_output(0)}, {_output(1)}, {_output(2)}, args.batch}};
    output.store(out_lane.tid, product);"""
    return _kernel("multiply_enclosures", dtype, "jnp/algebra/arithmetic.hpp", body, representation)


def emit_range_kernel(
    *,
    dtype: np.dtype,
    dim: int,
    degree: int,
    stored: tuple[int, int],
    representation: Representation,
) -> KernelSpec:
    return _emit_range_kernel(
        np.dtype(dtype), int(dim), int(degree), _canonical_layout(stored), representation
    )


@cache
def _emit_range_kernel(
    dtype: np.dtype, dim: int, degree: int, stored: tuple[int, int], representation: Representation
) -> KernelSpec:
    coefficients = _coefficient_reader("coefficients", dim, degree, stored, 2, stride="columns")
    body = f"""{_region_reader(dim)}
    const i64 columns = args.scalars[1];
{coefficients}
    const i64 poly_tid = columns == args.batch
                             ? tid
                             : ((tid | columns) <= 0x7fffffffLL ? i64(u32(tid) % u32(columns))
                                                                : tid % columns);
    const auto p = coefficients.load(poly_tid);
    const auto range = jnp::comp::enclosure_range(p, X);
    const auto out_lane = args.decode_lane(index);
    const IntervalWriter<T, Codec> output{{{_output(0)}, {_output(1)}, args.batch}};
    output.store(out_lane.tid, range);"""
    return _kernel("polynomial_range", dtype, "jnp/composition/ranges.hpp", body, representation)


def _operand(
    poly: MixedIntervalPolynomial, representation: Representation, batch: int
) -> tuple[jax.Array, ...]:
    fixed, top = _stored_layout(poly)
    real = poly.real_coeffs.reshape(fixed, batch)
    if not top:
        return (real,)
    components = _components(poly.interval_coeffs, representation)
    if poly.interval_coeffs.dtype != poly.dtype:
        raise TypeError("Fixed and interval coefficients must share a dtype")
    return (real, *(component.reshape(top, batch) for component in components))


def _box_storage(
    region: IntervalRep,
    representation: Representation,
    shape: tuple[int, ...],
    dim: int,
    *,
    batched: bool = False,
) -> tuple[int, tuple[jax.Array, jax.Array]]:
    if type(region) is not representation:
        raise TypeError("Region must use the coefficient interval representation")
    return _region_storage(_components(region, representation), shape, dim, batched=batched)


def multiply_enclosures(
    a: MixedIntervalPolynomial, b: MixedIntervalPolynomial, region: IntervalRep, *, degree: int
) -> MixedIntervalPolynomial:
    """Multiply two enclosures over the offset region in one native kernel."""
    dim = a.dim
    if b.dim != dim or region.ndim < 1 or region.shape[0] != dim:
        raise ValueError("Polynomial and region dimensions must match")
    if not supported_product(a, b, degree):
        raise ValueError("Unsupported native product operands; check supported_product first")
    ia.validate(region)
    dtype = np.dtype(a.dtype)
    if region.dtype != dtype:
        raise TypeError("Coefficients and region must share a dtype")

    shape = a.data_shape
    batch = prod(shape)
    representation = _representation(a.interval_coeffs)
    features, box = _box_storage(region, representation, shape, dim)
    fixed, top = working_coefficient_layout(dim, degree)
    if not batch:
        real = jnp.empty((fixed, *shape), dtype)
        empty = jnp.empty((top, *shape), dtype)
        return MixedIntervalPolynomial(real, representation(empty, empty), dim=dim)

    inputs = [*box, *_operand(a, representation, batch), *_operand(b, representation, batch)]
    spec = emit_product_kernel(
        dtype=dtype,
        dim=dim,
        degree=degree,
        stored_a=_stored_layout(a),
        stored_b=_stored_layout(b),
        representation=representation,
    )
    real, lower, upper = invoke_kernel(
        spec,
        inputs,
        [jax.ShapeDtypeStruct((count, batch), dtype) for count in (fixed, top, top)],
        batch=batch,
        in_ranks=(2,) * len(inputs),
        out_ranks=(2, 2, 2),
        scalars=(features,),
        platform=_traced_platform(inputs),
    )
    intervals = representation(lower.reshape(top, *shape), upper.reshape(top, *shape))
    return MixedIntervalPolynomial(real.reshape(fixed, *shape), intervals, dim=dim)


def polynomial_range(
    poly: MixedIntervalPolynomial, region: IntervalRep, *, batched: bool = False
) -> IntervalRep:
    """Bound each coefficient column over its offset box."""
    ia.validate(region)
    if region.ndim < 1 or (batched and region.ndim != 2):
        raise ValueError("Boxes must be [B, D] when batched, or [D, ...] otherwise")
    dim = poly.dim
    if (region.shape[-1] if batched else region.shape[0]) != dim:
        raise ValueError("Polynomial and box dimensions must match")
    if not supported_range(poly):
        raise ValueError("Unsupported native range polynomial; check supported_range first")
    dtype = np.dtype(poly.dtype)
    if region.dtype != dtype:
        raise TypeError("Coefficients and box must share a dtype")

    shape = poly.data_shape
    columns = prod(shape)
    out_shape = (region.shape[0], *shape) if batched else shape
    batch = prod(out_shape)
    representation = _representation(poly.interval_coeffs)
    features, box = _box_storage(region, representation, out_shape, dim, batched=batched)
    if not batch:
        empty = jnp.empty(out_shape, dtype)
        return representation(empty, empty)

    inputs = [*box, *_operand(poly, representation, columns)]
    spec = emit_range_kernel(
        dtype=dtype,
        dim=dim,
        degree=poly.degree,
        stored=_stored_layout(poly),
        representation=representation,
    )
    lower, upper = invoke_kernel(
        spec,
        inputs,
        [jax.ShapeDtypeStruct((batch,), dtype)] * 2,
        batch=batch,
        in_ranks=(2,) * len(inputs),
        out_ranks=(1, 1),
        scalars=(features, columns),
        platform=_traced_platform(inputs),
    )
    return representation(lower.reshape(out_shape), upper.reshape(out_shape))
