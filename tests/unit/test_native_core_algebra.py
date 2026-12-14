"""Native register algebra through JAX FFI, with Python layout and arithmetic references."""

from fractions import Fraction
from itertools import product
from math import prod
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.runtime import (
    KernelSpec,
    assert_fp32_clean,
    audit_ptx,
    compile_cuda_ptx,
    invoke_kernel,
)
from jnp_bounds.runtime.constants import constexpr_array, hexfloat, stored_neighbors_hex
from jnp_bounds.types import Interval
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache

Backend = Literal["cpu", "cuda"]
FloatType = type[np.float32] | type[np.float64]
_BACKENDS = ("cpu", pytest.param("cuda", marks=pytest.mark.cuda))


def _device(backend: Backend) -> jax.Device:
    try:
        devices = jax.local_devices(backend=backend)
    except (RuntimeError, ValueError):
        if backend == "cpu":
            raise
        pytest.skip("CUDA device required")
    if not devices:
        pytest.skip(f"{backend} device required")
    return devices[0]


def _dump_cpu(name: str, helpers: str, body: str, size: int) -> NDArray[np.int32]:
    source = f"""
#include "jnp/core/launch.hpp"
{helpers}
JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64) {{
    auto* out = args.output_ptr<jnp::i32>(0);
    {body}
}}
JNP_DEFINE_KERNEL(body)
"""
    with jax.default_device(_device("cpu")):
        (result,) = invoke_kernel(
            KernelSpec(name, source),
            (),
            (jax.ShapeDtypeStruct((size,), np.int32),),
            batch=1,
            in_ranks=(),
            out_ranks=(1,),
            platform="cpu",
        )
    return np.asarray(result)


def test_consteval_monomial_basis_matches_python() -> None:
    helpers = """
#include "jnp/core/monomial.hpp"

template <int Dim, int Deg, int Count>
JNP_HD void dump_basis(jnp::i32* out) {
    using Basis = jnp::MonomialBasis<Dim, Deg>;
    static_assert(Basis::n_total == Count);
    constexpr auto table = Basis::exponents;
    for (int k = 0; k < Count; ++k) {
        for (int d = 0; d < Dim; ++d) {
            out[k * Dim + d] = table.e[k][d];
        }
    }
}

template <int Dim, int Count>
JNP_HD void dump_quadratic(jnp::i32* out) {
    static_assert(jnp::MonomialBasis<Dim, 2>::n_top == Count);
    constexpr jnp::QuadraticLayout<Dim> layout{};
    for (int d = 0; d < Dim; ++d) {
        out[d] = layout.linear_axis[d];
    }
    for (int k = 0; k < Count; ++k) {
        out[Dim + 2 * k] = layout.pair_a[k];
        out[Dim + 2 * k + 1] = layout.pair_b[k];
    }
}
"""
    expected: list[int] = []
    calls: list[str] = []
    for dim, degree in product((1, 2, 3), repeat=2):
        (exponents,) = dim_degree_to_exponents_cache.static[dim, degree]
        calls.append(f"dump_basis<{dim}, {degree}, {len(exponents)}>(out + {len(expected)});")
        expected.extend(p for row in exponents for p in row)
    for dim in (1, 2, 3):
        axes, pairs = quadratic_layout(dim)
        calls.append(f"dump_quadratic<{dim}, {len(pairs)}>(out + {len(expected)});")
        expected.extend(axes)
        expected.extend(axis for pair in pairs for axis in pair)

    actual = _dump_cpu("monomial_layouts", helpers, "\n    ".join(calls), len(expected))
    np.testing.assert_array_equal(actual, expected)


def test_consteval_reduction_plan_matches_python() -> None:
    from jnp_bounds.primitives.composition import working_coefficient_layout
    from jnp_bounds.utils.degree_reduction import degree_reduction_cache

    helpers = """
#include "jnp/core/monomial.hpp"

template <int Dim, int Src, int Dst, int Count>
JNP_HD void dump_reduction(jnp::i32* out) {
    using Plan = jnp::ReductionPlan<Dim, Src, Dst>;
    static_assert(Plan::n_rows == Count);
    constexpr auto table = Plan::plan;
    for (int k = 0; k < Count; ++k) {
        const auto& row = table.rows[k];
        auto* dst = out + k * (Dim + 2);
        dst[0] = row.target_top;
        dst[1] = row.source_idx;
        for (int d = 0; d < Dim; ++d) {
            dst[d + 2] = row.residual[d];
        }
    }
}
"""
    expected: list[int] = []
    calls: list[str] = []
    for dim, dst, source_multiplier in product((1, 2, 3), (1, 2, 3), (1, 2)):
        src = source_multiplier * dst
        fixed, _ = working_coefficient_layout(dim, dst)
        _, groups = degree_reduction_cache.static[dim, src, dst]
        rows = [
            (int(target) - fixed, int(source), residual)
            for target, indices, residuals in groups
            for source, residual in zip(indices, residuals, strict=True)
        ]
        calls.append(f"dump_reduction<{dim}, {src}, {dst}, {len(rows)}>(out + {len(expected)});")
        for target, source, residual in rows:
            expected.extend((target, source, *residual))

    actual = _dump_cpu("reduction_layouts", helpers, "\n    ".join(calls), len(expected))
    np.testing.assert_array_equal(actual, expected)


def test_fast_div32_exact_boundaries() -> None:
    source = """
#include "jnp/core/launch.hpp"

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 tid) {
    const auto n = args.input_ptr<jnp::u32>(0)[tid];
    const auto d = args.input_ptr<jnp::u32>(1)[tid];
    const auto divisor = jnp::FastDiv32::make(d);
    const auto q = divisor.div(n);
    auto* out = args.output_ptr<jnp::u32>(0);
    out[tid] = q;
    out[args.batch + tid] = divisor.mod(n, q);
}
JNP_DEFINE_KERNEL(body)
"""
    divisors = sorted(
        {*(1 << k for k in range(32)), 3, 5, 7, 31, 257, 65521, 0x7FFFFFFF, 0xFFFFFFFB, 0xFFFFFFFF}
    )
    numerators, denominators = np.asarray(
        [
            (n, d)
            for d in divisors
            for n in sorted({0, 1, d - 1, d, min(d + 1, 0xFFFFFFFF), 0x7FFFFFFF, 0xFFFFFFFF})
        ],
        dtype=np.uint32,
    ).T
    device = _device("cpu")
    batch = numerators.size
    (result,) = invoke_kernel(
        KernelSpec("fast_div32", source),
        (jax.device_put(numerators, device), jax.device_put(denominators, device)),
        (jax.ShapeDtypeStruct((2, batch), np.uint32),),
        batch=batch,
        in_ranks=(1, 1),
        out_ranks=(2,),
        platform="cpu",
    )
    quotient, remainder = np.divmod(numerators, denominators)
    np.testing.assert_array_equal(result, np.stack((quotient, remainder)))


_INTERVAL_KERNEL = """
#include "jnp/codecs/midpoint_radius.hpp"
#include "jnp/core/launch.hpp"

using T = @TYPE@;
using jnp::Interval;
using namespace jnp::interval;

JNP_HD void store_result(T* out, jnp::i64 batch, int row, Interval<T> value) {
    out[2 * row * batch] = value.lo;
    out[(2 * row + 1) * batch] = value.hi;
}

template <int N>
JNP_HD void store_power(T* out, jnp::i64 batch, Interval<T> value) {
    store_result(out, batch, 5 + N, int_pow<N>(value));
}

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 tid) {
    const auto* input = args.input_ptr<T>(0) + tid;
    const auto batch = args.batch;
    const Interval<T> a{input[0], input[batch]};
    const Interval<T> b{input[2 * batch], input[3 * batch]};
    auto* out = args.output_ptr<T>(0) + tid;
    store_result(out, batch, 0, add(a, b));
    store_result(out, batch, 1, sub(a, b));
    store_result(out, batch, 2, mul(a, b));
    store_result(out, batch, 3, square(a));
    store_result(out, batch, 4, cube(a));
    store_power<0>(out, batch, a);
    store_power<1>(out, batch, a);
    store_power<2>(out, batch, a);
    store_power<3>(out, batch, a);
    store_power<4>(out, batch, a);
    store_power<5>(out, batch, a);
    store_power<6>(out, batch, a);
    store_result(out, batch, 12, reciprocal(b));
    using Codec = jnp::codecs::MidpointRadius;
    const auto packed = Codec::pack(a);
    store_result(out, batch, 13, Codec::unpack(packed[0], packed[1]));
}
JNP_DEFINE_KERNEL(body)
"""


def _exact_interval_results(
    a: Fraction, b: Fraction, c: Fraction, d: Fraction
) -> list[tuple[Fraction, Fraction]]:
    def power(k: int) -> tuple[Fraction, Fraction]:
        samples = [a**k, b**k]
        if k > 0 and a < 0 < b:
            samples.append(Fraction(0))
        return min(samples), max(samples)

    corners = [x * y for x, y in product((a, b), (c, d))]
    return [
        (a + c, b + d),
        (a - d, b - c),
        (min(corners), max(corners)),
        power(2),
        power(3),
        *(power(k) for k in range(7)),
        (1 / d, 1 / c),
        (a, b),
    ]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_interval_arithmetic_outward_and_midrad_roundtrip(
    backend: Backend, dtype: FloatType
) -> None:
    device = _device(backend)
    finite = [
        (-1.75, 2.25, 1.1, 2.2),
        (-1.9, -1.1, -3.2, -0.4),
        (0.1, 0.9, -4.1, -0.3),
        (1 / 3, 1 / 3, 0.7, 0.7),
        (0.0, 0.0, 3.7, 3.7),
    ]
    edges = [(0.0, 0.0, -np.inf, np.inf), (np.nan, np.nan, 1.0, 2.0)]
    samples = np.asarray(finite + edges, dtype=dtype).T.copy()
    batch = samples.shape[1]
    source = _INTERVAL_KERNEL.replace("@TYPE@", "float" if dtype is np.float32 else "double")
    with jax.enable_x64(True):
        (result,) = invoke_kernel(
            KernelSpec("interval_algebra", source),
            (jax.device_put(samples, device),),
            (jax.ShapeDtypeStruct((14, 2, batch), dtype),),
            batch=batch,
            in_ranks=(2,),
            out_ranks=(3,),
            platform=backend,
        )
        actual = np.asarray(result)
    for i, sample in enumerate(samples[:, : len(finite)].T):
        a, b, c, d = (Fraction(float(x)) for x in sample)
        for row, (lower, upper) in enumerate(_exact_interval_results(a, b, c, d)):
            lo, hi = actual[row, :, i]
            assert Fraction(float(lo)) <= lower and upper <= Fraction(float(hi)), (i, row)
    np.testing.assert_array_equal(actual[2, :, -2], [0, 0])
    np.testing.assert_array_equal(actual[12, :, -2], [-np.inf, np.inf])
    assert np.isnan(actual[:3, :, -1]).all()
    assert np.isnan(actual[3, 1, -1])
    assert np.isnan(actual[4, :, -1]).all()
    assert np.isnan(actual[-1, :, -1]).all()


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_fast_reciprocal_normal_range(backend: Backend, dtype: FloatType) -> None:
    device = _device(backend)
    cpp_type = "float" if dtype is np.float32 else "double"
    source = f"""
#include "jnp/core/launch.hpp"
#include "jnp/math/scalar.hpp"
using T = {cpp_type};
JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 tid) {{
    const T x = args.input_ptr<T>(0)[tid];
    args.output_ptr<T>(0)[tid] = jnp::math::fast_reciprocal(x);
}}
JNP_DEFINE_KERNEL(body)
"""
    # Keep both the argument and reciprocal normal, including near powers of two.
    exponent = np.finfo(dtype).maxexp - 3
    mantissas = np.linspace(1, 2, 4097, dtype=dtype)
    positive = np.ldexp(mantissas, np.array([-exponent, 0, exponent])[:, None]).ravel()
    values = np.concatenate((positive, -positive))
    with jax.enable_x64(True):
        (actual,) = invoke_kernel(
            KernelSpec("fast_reciprocal", source),
            (jax.device_put(values, device),),
            (jax.ShapeDtypeStruct(values.shape, dtype),),
            batch=values.size,
            in_ranks=(1,),
            out_ranks=(1,),
            platform=backend,
        )
    np.testing.assert_array_max_ulp(np.asarray(actual), np.reciprocal(values), maxulp=1)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_native_jax_matches_xla_gpu(dtype: FloatType) -> None:
    device = _device("cuda")
    cpp_type = "float" if dtype is np.float32 else "double"
    source = f"""
#include "jnp/core/launch.hpp"
#include "jnp/math/native_jax.hpp"

using T = {cpp_type};
using Native = jnp::math::NativeJax<T>;

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 tid) {{
    const auto batch = args.batch;
    const auto x = args.input_ptr<T>(0)[tid];
    const auto y = args.input_ptr<T>(1)[tid];
    auto* out = args.output_ptr<T>(0) + tid;
    out[0] = Native::mul(x, y);
    out[batch] = Native::add(x, y);
    out[2 * batch] = Native::div(x, y);
    out[3 * batch] = Native::tanh(x);
    out[4 * batch] = Native::sqrt(y);
    out[5 * batch] = Native::rsqrt(y);
    out[6 * batch] = Native::cbrt(x);
    out[7 * batch] = Native::pow(y, x);
}}
JNP_DEFINE_KERNEL(body)
"""

    @jax.jit
    def reference(x: jax.Array, y: jax.Array) -> tuple[jax.Array, ...]:
        return (
            jax.lax.mul(x, y),
            jax.lax.add(x, y),
            jax.lax.div(x, y),
            jax.lax.tanh(x),
            jax.lax.sqrt(y),
            jax.lax.rsqrt(y),
            jax.lax.cbrt(x),
            jax.lax.pow(y, x),
        )

    x_host = np.concatenate(
        (np.linspace(-12, 12, 4096, dtype=dtype), np.linspace(-0.001, 0.001, 2048, dtype=dtype))
    )
    y_host = np.linspace(0.125, 3.25, x_host.size, dtype=dtype)
    with jax.enable_x64(True):
        x, y = jax.device_put(x_host, device), jax.device_put(y_host, device)
        (result,) = invoke_kernel(
            KernelSpec("native_jax_math", source),
            (x, y),
            (jax.ShapeDtypeStruct((8, x.size), dtype),),
            batch=x.size,
            in_ranks=(1, 1),
            out_ranks=(2,),
            platform="cuda",
        )
        expected = reference(x, y)
        actual = np.asarray(result)
    bits = np.uint32 if dtype is np.float32 else np.uint64
    names = ("mul", "add", "div", "tanh", "sqrt", "rsqrt", "cbrt", "pow")
    for name, row, ref in zip(names, actual, expected, strict=True):
        np.testing.assert_array_equal(row.view(bits), np.asarray(ref).view(bits), err_msg=name)


_VIEWS_KERNEL = """
#include "jnp/core/views.hpp"

using jnp::i64;
using jnp::codecs::Endpoint;
using namespace jnp::views;

JNP_HD void body(const jnp::LaunchArgs& args, i64 tid) {
    const auto batch = args.batch;
    const auto* real = args.input_ptr<float>(0);
    const auto* a = args.input_ptr<float>(1);
    const auto* b = args.input_ptr<float>(2);
    const CoeffReader<float, 2, 2, 1, 0, Endpoint> prefix{real, nullptr, nullptr, batch};
    const CoeffReader<float, 2, 2, 5, 0, Endpoint> promoted{real, nullptr, nullptr, batch};
    const RangeReader<float, Endpoint, 2> range{a, b, @RANGE_STRIDES@, @RANGE_SIZES@};
    const RangeReader<float, Endpoint, 0> scalar{a, b, {}, {}};
    const DirectRangeReader<float, Endpoint> direct{real + batch, real + 2 * batch};
    const BiasReader<float> bias{a, args.scalars[1]};
    const RegionReader<float, 2, Endpoint> region{a, b, args.scalars[1] / 2};
    const auto features = batch / region.columns;
    const auto query = shared_col(tid, features);
    const auto box = region.load(query);
    const BiasReader<float> feature_bias{a, features};

    auto enc = promoted.load(tid);
    const auto supplied = load_range<float>(range, tid);
    enc.top[2] = supplied;
    PackedEndpointWriter<float, 2, 2, @AXES@> writer{
        args.output_ptr<float>(0), args.output_ptr<float>(1), batch, args.scalars[0],
        @PADDING@, @PERM_STRIDES@, @PERM_SIZES@,
    };
    writer.store(tid, enc);
    CoeffWriter<float, 2, 2, Endpoint> zeros{
        args.output_ptr<float>(2), args.output_ptr<float>(3), args.output_ptr<float>(4), batch,
    };
    zeros.store(tid, prefix.load(tid));
    const IntervalWriter<float, Endpoint> interval{
        args.output_ptr<float>(5), args.output_ptr<float>(6), batch,
    };
    store_interval(interval, tid, load_range<float>(direct, tid));
    store_interval(jnp::Absent{}, tid, supplied);

    auto* aux = args.output_ptr<float>(7) + tid;
    aux[0] = scalar.load(tid).lo;
    aux[batch] = load_range<float>(jnp::Absent{}, tid).hi;
    aux[2 * batch] = bias.load(tid);
    aux[3 * batch] = feature_bias.load_for_query(tid, query);
    aux[4 * batch] = box[0].lo;
    aux[5 * batch] = box[1].hi;
}
JNP_DEFINE_KERNEL(body)
"""


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("contraction_axes", ((2,), (1, 0)))
def test_views_fixed_only_padding_and_packed_endpoint_store(
    backend: Backend, contraction_axes: tuple[int, ...]
) -> None:
    from jnp_bounds.runtime.compose import (
        _permuted_addressing,  # pyright: ignore[reportPrivateUsage]
        _range_addressing,  # pyright: ignore[reportPrivateUsage]
    )

    device = _device(backend)
    shape = (2, 3, 4)
    batch = prod(shape)
    range_shape = (2, 1, 4)
    range_layout = _range_addressing(range_shape, shape)
    contraction = ia.ContractionSpec(shape, contraction_axes)
    addressing = _permuted_addressing(contraction, queries=1)
    padding = ia.endpoint_matmul_padding(contraction.size, np.float32)

    def coordinates(axes: tuple[tuple[int, int], ...], component: int) -> str:
        return "{" + ", ".join(str(axis[component]) for axis in axes) + "}"

    source = (
        _VIEWS_KERNEL.replace("@AXES@", str(len(addressing)))
        .replace("@PADDING@", hexfloat(padding, np.float32))
        .replace("@RANGE_STRIDES@", coordinates(range_layout, 0))
        .replace("@RANGE_SIZES@", coordinates(range_layout, 1))
        .replace("@PERM_STRIDES@", coordinates(addressing, 0))
        .replace("@PERM_SIZES@", coordinates(addressing, 1))
    )
    real = np.arange(5 * batch, dtype=np.float32).reshape(5, batch) - 25
    a = np.arange(prod(range_shape), dtype=np.float32) - 10
    b = a + 15
    output_shapes = (
        (3, batch),
        (3, 3 * batch),
        (3, batch),
        (3, batch),
        (3, batch),
        (batch,),
        (batch,),
        (6, batch),
    )
    with jax.default_device(device):
        fixed, packed, prefix, prefix_lo, prefix_hi, direct_lo, direct_hi, aux = invoke_kernel(
            KernelSpec("coefficient_views", source),
            (jnp.asarray(real), jnp.asarray(a), jnp.asarray(b)),
            tuple(jax.ShapeDtypeStruct(s, np.float32) for s in output_shapes),
            batch=batch,
            in_ranks=(2, 1, 1),
            out_ranks=tuple(map(len, output_shapes)),
            scalars=(contraction.size, a.size),
            platform=backend,
        )
        promoted = real[3:].reshape((2, *shape))
        lower = np.concatenate((promoted, np.broadcast_to(a.reshape(range_shape), shape)[None]))
        upper = np.concatenate((promoted, np.broadcast_to(b.reshape(range_shape), shape)[None]))
        expected = np.stack(
            [
                np.asarray(
                    ia._prepare_endpoints(
                        Interval(jnp.asarray(lo), jnp.asarray(hi)), contraction
                    ).components
                )
                for lo, hi in zip(lower, upper, strict=True)
            ]
        ).reshape(3, 3 * batch)

    np.testing.assert_array_equal(fixed, real[:3])
    np.testing.assert_array_equal(packed, expected)
    np.testing.assert_array_equal(prefix, np.vstack((real[0], np.zeros((2, batch)))))
    np.testing.assert_array_equal(prefix_lo, np.zeros((3, batch)))
    np.testing.assert_array_equal(prefix_hi, np.zeros((3, batch)))
    np.testing.assert_array_equal(direct_lo, real[1])
    np.testing.assert_array_equal(direct_hi, real[2])
    np.testing.assert_array_equal(
        aux,
        np.stack(
            (
                np.full(batch, a[0]),
                np.full(batch, np.inf),
                np.resize(a, batch),
                np.tile(a[: batch // 4], 4),
                np.repeat(a[:4], batch // 4),
                np.repeat(b[4:], batch // 4),
            )
        ),
    )


def test_core_headers_fp32_ptx_clean() -> None:
    source = """
#include "jnp/core/views.hpp"
#include "jnp/codecs/midpoint_radius.hpp"
#include "jnp/math/native_jax.hpp"
#include "jnp/math/root_finding.hpp"

struct Residual {
    float target;

    JNP_HD JNP_FORCEINLINE float operator()(float x) const {
        return jnp::math::fma(x, x, -target);
    }
};

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 tid) {
    using namespace jnp::views;
    using jnp::codecs::MidpointRadius;
    using Native = jnp::math::NativeJax<float>;
    const CoeffReader<float, 2, 2, 3, 3, MidpointRadius> reader{
        args.input_ptr<float>(0), args.input_ptr<float>(1), args.input_ptr<float>(2), args.batch,
    };
    auto enc = reader.load(tid);
    const auto value = jnp::interval::add(enc.top[0], enc.top[1]);
    const auto packed = MidpointRadius::pack(value);
    enc.top[1] = MidpointRadius::unpack(packed[0], packed[1]);
    const auto target = 2.0f + Native::tanh(Native::div(value.lo, enc.fixed[0]));
    enc.fixed[1] = jnp::math::illinois_root<40, 16>(Residual{target}, 0.0f, 2.0f, -target,
                                                   4.0f - target);
    constexpr float padding = 0x1p-20f;
    const PackedEndpointWriter<float, 2, 2, 0> writer{
        args.output_ptr<float>(0), args.output_ptr<float>(1), args.batch, args.scalars[0],
        padding, {}, {},
    };
    writer.store(tid, enc);
}
JNP_DEFINE_KERNEL(body)
"""
    ptx = compile_cuda_ptx(source, compute_arch="compute_90")
    report = audit_ptx(ptx, arch="sm_90")
    assert_fp32_clean(report)
    if report.registers is None:
        pytest.skip("ptxas required to verify spills")
    assert report.spill_stores_bytes == report.spill_loads_bytes == 0


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_hexfloat_roundtrip_preserves_exact_bits(dtype: FloatType) -> None:
    bits_type = np.uint32 if dtype is np.float32 else np.uint64
    cpp_type = "float" if dtype is np.float32 else "double"
    cpp_bits = "jnp::u32" if dtype is np.float32 else "jnp::u64"
    info = np.finfo(dtype)
    values = np.asarray(
        [
            0.0,
            -0.0,
            1.1,
            -1.1,
            info.smallest_subnormal,
            -info.smallest_subnormal,
            info.tiny,
            -info.tiny,
            info.max,
            -info.max,
            np.inf,
            -np.inf,
            np.nan,
        ],
        dtype=dtype,
    )
    payload = 0xFFC10001 if dtype is np.float32 else 0xFFF8000000000101
    values = np.append(values, np.asarray([payload], dtype=bits_type).view(dtype))
    declaration = constexpr_array("values", list(values), dtype)
    source = f"""
#include "jnp/core/launch.hpp"

{declaration}

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64) {{
    auto* out = args.output_ptr<{cpp_bits}>(0);
    for (int i = 0; i < {len(values)}; ++i) {{
        const {cpp_type} value = values[i];
        out[i] = jnp::bit_cast<{cpp_bits}>(value);
    }}
}}
JNP_DEFINE_KERNEL(body)
"""
    with jax.enable_x64(True), jax.default_device(_device("cpu")):
        (result,) = invoke_kernel(
            KernelSpec("hexfloat_bits", source),
            (),
            (jax.ShapeDtypeStruct(values.shape, bits_type),),
            batch=1,
            in_ranks=(),
            out_ranks=(1,),
            platform="cpu",
        )
        np.testing.assert_array_equal(result, values.view(bits_type))


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_stored_neighbors_hex_brackets_exact_fraction(dtype: FloatType) -> None:
    for exact in (Fraction(1, 3), Fraction(-1, 3), Fraction(1) + Fraction(1, 2**80)):
        lo_hex, hi_hex = stored_neighbors_hex(exact, np.dtype(dtype))
        lo = Fraction(float.fromhex(lo_hex.removesuffix("f")))
        hi = Fraction(float.fromhex(hi_hex.removesuffix("f")))
        assert lo < exact < hi
        assert np.nextafter(dtype(float(lo)), dtype(np.inf)) == dtype(float(hi))

    assert stored_neighbors_hex(0.0, dtype) == (
        hexfloat(-np.finfo(dtype).smallest_subnormal, dtype),
        hexfloat(np.finfo(dtype).smallest_subnormal, dtype),
    )
