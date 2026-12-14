"""Native enclosure products over stored coefficient buffers."""

from functools import cache
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.compiler.dot_boundary import get_dot_boundary
from jnp_bounds.primitives.composition import (
    supports_coefficient_layout,
    working_coefficient_layout,
)
from jnp_bounds.types import Interval, IntervalRep, MidpointRadius, MixedIntervalPolynomial

from .compose import (
    Representation,
    cpp_type,
    interval_components,
    region_storage,
    storage_representation,
    traced_platform,
)
from .ffi import KernelSpec, invoke_kernel

FLOAT_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))


def _stored_layout(poly: MixedIntervalPolynomial) -> tuple[int, int]:
    return poly.num_real_coeffs, poly.num_interval_coeffs


def _canonical_layout(stored: tuple[int, int]) -> tuple[int, int]:
    fixed, top = stored
    return int(fixed), int(top)


def _readable(poly: MixedIntervalPolynomial, degree: int) -> bool:
    return (
        poly.basis == "monomial"
        and poly.dtype in FLOAT_DTYPES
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


def input_ptr(slot: int, scalar: str = "T", *, lane: str = "lane") -> str:
    return f"args.input_ptr<{scalar}>({slot}, args.input_vmap_offset({slot}, {lane}))"


def output_ptr(slot: int, *, lane: str = "out_lane") -> str:
    return f"args.output_ptr<T>({slot}, args.output_vmap_offset({slot}, {lane}))"


def stage_kernel(
    name: str, dtype: np.dtype, header: str, body: str, representation: Representation | None = None
) -> KernelSpec:
    includes = '#include "jnp/core/launch.hpp"\n'
    if representation is not None:
        boundary = get_dot_boundary(representation)
        includes += f'#include "jnp/core/views.hpp"\n#include "{boundary.header}"\n'
        codec_alias = f"using Codec = {boundary.cpp_codec};\nusing namespace jnp::views;\n"
    else:
        codec_alias = ""
    source = f"""{includes}#include "{header}"

using T = {cpp_type(dtype)};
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


def coefficient_reader(name: str, dim: int, degree: int, stored: tuple[int, int], slot: int) -> str:
    fixed, top = stored
    lower, upper = (input_ptr(slot + 1), input_ptr(slot + 2)) if top else ("nullptr", "nullptr")
    return (
        f"    const CoeffReader<T, {dim}, {degree}, {fixed}, {top}, Codec> {name}"
        f"{{{input_ptr(slot)}, {lower}, {upper}, args.batch}};"
    )


def region_reader(dim: int, *, columns: str = "args.batch / features") -> str:
    return f"""    const i64 features = args.scalars[0];
    const RegionReader<T, {dim}, Codec> region{{{input_ptr(0)}, {input_ptr(1)}, {columns}}};
    const i64 query = shared_col(tid, features);"""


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
    a = coefficient_reader("a", dim, degree, stored_a, 2)
    b = coefficient_reader("b", dim, degree, stored_b, 5 if stored_a[1] else 3)
    body = f"""{region_reader(dim)}
    const auto X = region.load(query);
{a}
{b}
    const auto pa = a.load(tid);
    const auto pb = b.load(tid);
    const auto product = jnp::algebra::reduced_product(pa, pb, X);
    const auto out_lane = args.decode_lane(index);
    const CoeffWriter<T, {dim}, {degree}, Codec> output{{
        {output_ptr(0)}, {output_ptr(1)}, {output_ptr(2)}, args.batch}};
    output.store(out_lane.tid, product);"""
    return stage_kernel(
        "multiply_enclosures", dtype, "jnp/algebra/arithmetic.hpp", body, representation
    )


def coefficient_buffers(
    poly: MixedIntervalPolynomial, representation: Representation, batch: int
) -> tuple[jax.Array, ...]:
    fixed, top = _stored_layout(poly)
    real = poly.real_coeffs.reshape(fixed, batch)
    if not top:
        return (real,)
    components = interval_components(poly.interval_coeffs, representation)
    if poly.interval_coeffs.dtype != poly.dtype:
        raise TypeError("Fixed and interval coefficients must share a dtype")
    return (real, *(component.reshape(top, batch) for component in components))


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
    representation = storage_representation(a.interval_coeffs)
    features, box = region_storage(
        interval_components(region, representation), shape, dim, batched=False
    )
    fixed, top = working_coefficient_layout(dim, degree)
    if not batch:
        real = jnp.empty((fixed, *shape), dtype)
        empty = jnp.empty((top, *shape), dtype)
        return MixedIntervalPolynomial(real, representation(empty, empty), dim=dim)

    inputs = [
        *box,
        *coefficient_buffers(a, representation, batch),
        *coefficient_buffers(b, representation, batch),
    ]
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
        platform=traced_platform(inputs),
    )
    intervals = representation(lower.reshape(top, *shape), upper.reshape(top, *shape))
    return MixedIntervalPolynomial(real.reshape(fixed, *shape), intervals, dim=dim)
