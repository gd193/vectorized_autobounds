"""CPU, CUDA and offline PTX gates for the native composition vertical slice."""

from itertools import product
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial, matmul_by_point
from jnp_bounds.primitives import catalog, dispatch
from jnp_bounds.primitives.composition import working_coefficient_layout
from jnp_bounds.runtime import KernelSpec, assert_fp32_clean, audit_ptx, compile_cuda_ptx, invoke_kernel
from jnp_bounds.runtime.compose_v2 import (
    Algorithm,
    Platform,
    Representation,
    compose_enclosure_v2,
    emit_compose_kernel,
    scalar_enclosure_v2,
)
from jnp_bounds.types import Interval, IntervalRep, MidpointRadius, MixedIntervalPolynomial
from tests._containment import ContainmentCheck
from tests._polynomial_references import exact_evaluate
from tests._primitive_references import EXP, SOFTPLUS, PrimitiveReference

_BACKENDS = ("cpu", pytest.param("cuda", marks=pytest.mark.warp))
_DTYPES = (np.float32, np.float64)
_REFERENCES = (pytest.param(EXP, id="exp"), pytest.param(SOFTPLUS, id="softplus"))
_CODECS = (pytest.param(Interval, id="endpoints"), pytest.param(MidpointRadius, id="midpoint_radius"))


def _device(backend: Platform) -> jax.Device:
    try:
        return jax.local_devices(backend=backend)[0]
    except (IndexError, RuntimeError, ValueError):
        if backend == "cpu":
            raise
        pytest.skip("CUDA device required")


def _close(actual: Any, expected: Any, dtype: np.dtype, *, budget: int = 96) -> None:
    eps = float(np.finfo(dtype).eps)
    np.testing.assert_allclose(
        actual, expected, rtol=budget * eps, atol=budget * eps, equal_nan=False
    )


def _poly_close(
    actual: MixedIntervalPolynomial, expected: MixedIntervalPolynomial, *, budget: int = 96
) -> None:
    assert actual.dim == expected.dim
    dtype = np.dtype(actual.dtype)
    _close(actual.real_coeffs, expected.real_coeffs, dtype)
    for a, b in zip(
        ia.endpoints(actual.interval_coeffs), ia.endpoints(expected.interval_coeffs), strict=True
    ):
        _close(a, b, dtype, budget=budget)


def _warp_scalar(
    primitive: str, center: jax.Array, region: Interval, degree: int
) -> MixedIntervalPolynomial:
    import warp as wp

    from jnp_bounds.warp_kernels import build_enclosure_kernel

    ordinal = getattr(next(iter(center.devices())), "local_hardware_id", None)
    assert ordinal is not None
    device = wp.get_device(f"cuda:{ordinal}")
    dtype = wp.float32 if center.dtype == np.dtype(np.float32) else wp.float64
    kernel = build_enclosure_kernel(primitive, dtype, degree, interval_representation=Interval)
    inputs = [wp.array(np.asarray(x), dtype=dtype, device=device) for x in (center, *ia.endpoints(region))]
    outputs = [wp.empty((n, center.size), dtype=dtype, device=device) for n in (degree, 1, 1)]
    wp.launch(kernel, dim=center.size, inputs=inputs, outputs=outputs, device=device)
    real, lo, hi = (jnp.asarray(value.numpy()) for value in outputs)
    return MixedIntervalPolynomial(real, Interval(lo, hi), dim=1)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("reference", _REFERENCES)
@pytest.mark.parametrize("degree", (1, 2, 3))
@pytest.mark.parametrize("dtype", _DTYPES)
def test_scalar_enclosures_match_reference_and_warp(
    backend: Platform, reference: PrimitiveReference, degree: int, dtype: type[np.floating]
) -> None:
    with jax.enable_x64(True), jax.default_device(_device(backend)):
        # Short and long offsets exercise both ratio formulas. These intervals
        # also straddle the quadratic peak and the cubic turning points.
        center = jnp.asarray([-2.0, -0.5, 0.0, 0.625, 2.0], dtype)
        region = Interval(
            jnp.asarray([-3.5, -0.875, -1.5, -0.75, 1.5], dtype),
            jnp.asarray([-1.5, 0.75, 1.5, 1.0, 3.125], dtype),
        )
        actual = scalar_enclosure_v2(reference.name, center, region, degree=degree, platform=backend)
        native = catalog.jax_enclosure(catalog.get(reference.name), degree, center.dtype)
        _poly_close(actual, jax.vmap(native, out_axes=1)(center, region), budget=768)
        if backend == "cuda":
            _poly_close(actual, _warp_scalar(reference.name, center, region, degree), budget=256)

        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        real = np.asarray(actual.real_coeffs)
        lower, upper = tuple(map(np.asarray, ia.endpoints(actual.interval_coeffs)))
        with mp.workdps(80):
            for lane, (c, l, u) in enumerate(
                zip(np.asarray(center), np.asarray(region.lower), np.asarray(region.upper), strict=True)
            ):
                evaluated: list[tuple[Any, Any, Any]] = []
                for x in np.linspace(l, u, 65, dtype=dtype):
                    x_mp, c_mp = mp.mpf(float(x)), mp.mpf(float(c))
                    lo, hi = exact_evaluate(
                        real[:, lane], lower[:, lane], upper[:, lane],
                        [(i,) for i in range(degree + 1)], (x_mp - c_mp,),
                    )
                    evaluated.append((lo, hi, reference.math(x_mp)))
                ll, uu, truth = (np.asarray(v, dtype=object) for v in zip(*evaluated, strict=True))
                check.observe(ll, uu, truth, msg=f"{reference.name}, center={c}, region=({l}, {u}), degree={degree}")
        check.finish()


def _case(
    dim: int,
    degree: int,
    dtype: type[np.floating],
    codec: Representation,
    shape: tuple[int, ...],
    *,
    fixed_only: bool = False,
) -> MixedIntervalPolynomial:
    rng = np.random.default_rng(128 + 16 * dim + degree)
    fixed, top = working_coefficient_layout(dim, degree)
    coeffs = rng.integers(-5, 6, size=(fixed + top, *shape)).astype(dtype) / dtype(32)
    coeffs[0] /= dtype(2)
    coeffs[1] += dtype(0.5)
    if fixed_only:
        # Keep a complete lower-degree polynomial where possible, exercising
        # zero padding as well as promotion of fixed coefficients to points.
        count = fixed if degree > 1 else fixed + top
        real = jnp.asarray(coeffs[:count])
        empty = jnp.empty((0, *shape), dtype)
        return MixedIntervalPolynomial(real, codec(empty, empty), dim=dim)
    real = jnp.asarray(coeffs[:fixed])
    mid = jnp.asarray(coeffs[fixed:])
    return MixedIntervalPolynomial(
        real, ia.from_endpoints(mid - dtype(1 / 64), mid + dtype(1 / 64), like=codec), dim=dim
    )


def _pointwise_reference(
    reference: PrimitiveReference,
    original: MixedIntervalPolynomial,
    actual: MixedIntervalPolynomial,
    region: IntervalRep,
    supplied: IntervalRep | None,
    image: IntervalRep | None,
) -> None:
    """Compare exact stored-polynomial evaluations over the box with the mathematical primitive."""
    shape = original.data_shape
    batch = prod(shape)
    rlo, rhi = (np.asarray(x) for x in ia.endpoints(region))
    bounds = None if supplied is None else tuple(
        np.broadcast_to(np.asarray(x), shape).reshape(batch) for x in ia.endpoints(supplied)
    )
    image_bounds = None if image is None else tuple(
        np.asarray(x).reshape(batch) for x in ia.endpoints(image)
    )
    polynomials = [
        (
            np.asarray(poly.real_coeffs).reshape(poly.num_real_coeffs, batch),
            *(np.asarray(x).reshape(poly.num_interval_coeffs, batch) for x in ia.endpoints(poly.interval_coeffs)),
            np.asarray(poly.exponents),
        )
        for poly in (original, actual)
    ]
    check = ContainmentCheck(dtype=actual.dtype, ulp_tolerance=4)
    rng = np.random.default_rng(791)
    points = np.vstack((
        np.zeros((1, original.dim)),
        np.asarray(list(product(*zip(rlo, rhi, strict=True)))),
        rng.uniform(rlo, rhi, (8, original.dim)),
    ))
    with mp.workdps(80):
        for lane in range(batch):
            for point in points:
                arg_lo, arg_hi = exact_evaluate(
                    *(array[:, lane] for array in polynomials[0][:3]), polynomials[0][3], point
                )
                if bounds is not None:
                    arg_lo = max(arg_lo, mp.mpf(float(bounds[0][lane])))
                    arg_hi = min(arg_hi, mp.mpf(float(bounds[1][lane])))
                if arg_lo > arg_hi:
                    continue
                truth = np.array([reference.math(arg_lo), reference.math(arg_hi)], dtype=object)
                lo, hi = exact_evaluate(
                    *(array[:, lane] for array in polynomials[1][:3]), polynomials[1][3], point
                )
                msg = f"{reference.name}, dim={actual.dim}, degree={actual.degree}, lane={lane}, offset={point}"
                check.observe(np.repeat(lo, 2), np.repeat(hi, 2), truth, msg=msg)
                if image_bounds is not None:
                    check.observe(
                        np.repeat(mp.mpf(float(image_bounds[0][lane])), 2),
                        np.repeat(mp.mpf(float(image_bounds[1][lane])), 2),
                        truth,
                        msg=f"value range: {msg}",
                    )
    check.finish()


_PARITY_CASES = (
    # (dim, degree, algorithm, dtype, codec, fixed_only, has_bias, has_range, requested)
    (1, 1, "generic", np.float32, Interval, False, False, False, True),
    (1, 1, "generic", np.float64, MidpointRadius, True, True, True, False),
    (1, 2, "generic", np.float32, Interval, False, True, True, True),
    (1, 2, "specialized", np.float32, Interval, False, False, False, True),
    (1, 2, "specialized", np.float32, MidpointRadius, False, True, True, True),
    (1, 2, "specialized", np.float64, Interval, True, True, True, False),
    (1, 3, "generic", np.float32, Interval, False, False, False, True),
    (1, 3, "specialized", np.float32, Interval, False, True, True, True),
    (1, 3, "specialized", np.float64, MidpointRadius, False, False, False, True),
    (2, 1, "generic", np.float32, MidpointRadius, True, True, False, True),
    (2, 2, "generic", np.float32, Interval, False, False, False, True),
    (2, 2, "specialized", np.float32, Interval, False, True, True, True),
    (2, 2, "specialized", np.float64, MidpointRadius, False, False, True, False),
    (3, 2, "specialized", np.float32, Interval, True, True, True, True),
    (3, 2, "specialized", np.float64, MidpointRadius, False, True, False, True),
    (2, 3, "generic", np.float32, Interval, False, False, False, True),
)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("reference", _REFERENCES)
@pytest.mark.parametrize(
    "dim, degree, algorithm, dtype, codec, fixed_only, has_bias, has_range, requested",
    _PARITY_CASES,
)
def test_compose_exp_and_softplus_all_algorithms_parity(
    backend: Platform,
    reference: PrimitiveReference,
    dim: int,
    degree: int,
    algorithm: Algorithm,
    dtype: type[np.floating],
    codec: Representation,
    fixed_only: bool,
    has_bias: bool,
    has_range: bool,
    requested: bool,
) -> None:
    with jax.enable_x64(True), jax.default_device(_device(backend)):
        inner = _case(dim, degree, dtype, codec, (2, 2), fixed_only=fixed_only)
        half = jnp.full((dim,), 0.5, dtype)
        region = ia.from_endpoints(-half, half, like=codec)
        bias = jnp.asarray([0.03125, -0.046875], dtype) if has_bias else None
        supplied = (
            ia.from_endpoints(jnp.asarray([[-0.25], [-0.125]], dtype),
                              jnp.asarray([[0.1875], [0.25]], dtype), like=codec)
            if has_range else None
        )
        kwargs = dict(
            degree=degree, algorithm=algorithm, bias=bias, supplied_range=supplied,
            return_value_range=requested, platform=backend,
        )
        actual, image = compose_enclosure_v2(reference.name, inner, region, **kwargs)
        assert isinstance(actual, MixedIntervalPolynomial)
        assert type(actual.interval_coeffs) is codec
        assert (image is not None) == requested
        if image is not None:
            assert type(image) is codec and image.shape == inner.data_shape
        if backend == "cuda":
            from jnp_bounds.warp_kernels.api import compose_enclosure

            plan = dispatch.plan(
                reference.name, inner, dispatch.Selection(degree, dim, algorithm, "warp"),
                has_bias=has_bias,
            )
            expected, warp_image = compose_enclosure(
                plan, inner, region, bias=bias, supplied_range=supplied, return_value_range=requested
            )
            _poly_close(actual, expected, budget=768)
            if requested:
                assert image is not None and warp_image is not None
                for a, b in zip(ia.endpoints(image), ia.endpoints(warp_image), strict=True):
                    _close(a, b, np.dtype(dtype))
            else:
                assert warp_image is None

        biased = inner
        if bias is not None:
            biased = MixedIntervalPolynomial(
                inner.real_coeffs.at[0].add(jnp.broadcast_to(bias, inner.data_shape)),
                inner.interval_coeffs,
                dim=dim,
            )
        plan = dispatch.plan(reference.name, biased, dispatch.Selection(degree, dim, algorithm))
        jax_reference, jax_image = plan.launch(biased, region, supplied, return_value_range=requested)
        same_transfer = degree == 1 or (
            algorithm == "specialized"
            and ((degree == 2 and dim > 1) or (degree == 3 and dim == 1 and reference is SOFTPLUS))
        )
        if same_transfer:
            _poly_close(actual, jax_reference, budget=768)
        else:
            _close(actual.real_coeffs, jax_reference.real_coeffs, np.dtype(dtype))
        # Higher-degree generic JAX defers degree reduction, and the sharp
        # implementations isolate stationary points differently.
        if image is not None:
            assert jax_image is not None
            for a, b in zip(ia.endpoints(image), ia.endpoints(jax_image), strict=True):
                _close(a, b, np.dtype(dtype), budget=768)
        _pointwise_reference(reference, biased, actual, region, supplied, image)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("reference", _REFERENCES)
def test_sharp_scalar_interior_stationary_witness(
    backend: Platform, reference: PrimitiveReference
) -> None:
    # Exp's concave quadratic and softplus's reflected convex quadratic each
    # put a maximum of the composed remainder ratio strictly inside the box.
    params = (-0.5, 1.5, -0.125, -1.0, 6.0) if reference is EXP else (-1.0, 2.0, 0.0625, -1.0, 3.0)
    c, g, a, lo, hi = params
    with jax.enable_x64(True), jax.default_device(_device(backend)):
        real = jnp.asarray([c, g, a], np.float64)
        empty = jnp.empty((0,), real.dtype)
        inner = MixedIntervalPolynomial(real, Interval(empty, empty), dim=1)
        region = Interval(jnp.asarray([lo], real.dtype), jnp.asarray([hi], real.dtype))
        sharp, image = compose_enclosure_v2(
            reference.name, inner, region, degree=2, return_value_range=True, platform=backend
        )
        generic, _ = compose_enclosure_v2(
            reference.name, inner, region, degree=2, algorithm="generic", platform=backend
        )
        assert isinstance(sharp, MixedIntervalPolynomial)
        assert isinstance(generic, MixedIntervalPolynomial)
        sl, su = (float(x[0]) for x in ia.endpoints(sharp.interval_coeffs))
        gl, gu = (float(x[0]) for x in ia.endpoints(generic.interval_coeffs))
        assert su - sl < gu - gl

        with mp.workdps(80):
            c_mp, g_mp, a_mp = (mp.mpf(value) for value in (c, g, a))
            f0, f1, *_ = reference.coefficients(c_mp)

            def ratio(t: Any) -> Any:
                if t == 0:
                    return f1 * a_mp + reference.coefficients(c_mp)[2] * g_mp**2
                y = c_mp + t * (g_mp + t * a_mp)
                return (reference.math(y) - f0 - f1 * g_mp * t) / t**2

            candidates = [ratio(mp.mpf(float(t))) for t in np.linspace(lo, hi, 513)]
            witness = max(candidates)
            assert witness > max(candidates[0], candidates[-1], ratio(mp.mpf(0)))
            assert abs(float(witness) - su) < 1e-4 * max(1.0, abs(su))
        _pointwise_reference(reference, inner, sharp, region, None, image)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("reference", _REFERENCES)
@pytest.mark.parametrize("codec", _CODECS)
@pytest.mark.parametrize("axes", ((2,), (0,), (2, 0)))
def test_prepared_dot_epilogue_trailing_and_nontrailing_axes(
    backend: Platform, reference: PrimitiveReference, codec: Representation, axes: tuple[int, ...]
) -> None:
    dtype = np.float32
    query_shape, features = (2,), (2, 3, 4)
    shape = query_shape + features
    with jax.default_device(_device(backend)):
        inner = _case(2, 2, dtype, codec, shape)
        box = jnp.asarray([[0.375, 0.25], [0.25, 0.5]], dtype)
        region = ia.from_endpoints(-box, box, like=codec)
        contraction = ia.ContractionSpec(features, axes)
        bias = jnp.asarray([0.0625, -0.03125, 0.015625, 0.0], dtype)
        y = jnp.arange(6, dtype=dtype).reshape(2, 1, 3, 1) / dtype(128)
        supplied = ia.from_endpoints(y - dtype(0.21875), y + dtype(0.15625), like=codec)
        prepared, image = compose_enclosure_v2(
            reference.name, inner, region, degree=2, batched=True, contraction=contraction,
            bias=bias, supplied_range=supplied, return_value_range=True, platform=backend,
        )
        assert isinstance(prepared, PreparedMatmulPolynomial) and image is not None
        assert prepared.representation is codec
        regular, direct_image = compose_enclosure_v2(
            reference.name, inner, region, degree=2, batched=True, bias=bias,
            supplied_range=supplied, return_value_range=True, platform=backend,
        )
        assert isinstance(regular, MixedIntervalPolynomial) and direct_image is not None
        for a, b in zip(ia.endpoints(image), ia.endpoints(direct_image), strict=True):
            np.testing.assert_array_equal(a, b)

        weight_shape = (*contraction.extents, 5)
        weights = jnp.reshape(jnp.linspace(-0.75, 0.5, prod(weight_shape), dtype=dtype), weight_shape)
        dims = ((axes, tuple(range(len(axes)))), ((), ()))

        def contract_one(
            poly: MixedIntervalPolynomial | PreparedMatmulPolynomial,
        ) -> MixedIntervalPolynomial:
            return matmul_by_point(
                poly, weights, polynomial_on_left=True,
                output_shape=(*contraction.outer_shape, 5),
                output_dtype=dtype, dimension_numbers=dims,
            )

        def contract(
            poly: MixedIntervalPolynomial | PreparedMatmulPolynomial,
        ) -> MixedIntervalPolynomial:
            return jax.vmap(contract_one, in_axes=1, out_axes=1)(poly)

        actual = contract(prepared)
        _poly_close(actual, contract(regular))
        if backend == "cuda":
            plan = dispatch.plan(
                reference.name, inner, dispatch.Selection(2, 2, "specialized", "warp"),
                has_bias=True, contraction=contraction,
            )
            expected, _ = plan.launch(inner, region, supplied, batched=True, bias=bias, return_value_range=True)
            assert isinstance(expected, PreparedMatmulPolynomial)
            _poly_close(actual, contract(expected))


_EMBEDDED = """\
#include "jnp/core/launch.hpp"
#include "jnp/core/views.hpp"
#include "jnp/composition/compose.hpp"
#include "jnp/primitives/exp.hpp"
#include "jnp/primitives/softplus.hpp"

using namespace jnp;

JNP_HD JNP_FORCEINLINE void body(const LaunchArgs& args, i64 tid) {
    const auto p = views::CoeffReader<float, 1, 2, 2, 1, codecs::Endpoint>{
        args.input_ptr<float>(0), args.input_ptr<float>(1), args.input_ptr<float>(2), args.batch
    }.load(tid);
    Box<float, 1> x{};
    x[0] = {-0.5f, 0.5f};
    const Interval<float> y{-0.25f, 0.75f};
    const auto exp = compose<prim::Exp<float>, algo::SharpScalar>(p, x, y);
    const auto softplus = compose<prim::Softplus<float>, algo::SharpScalar>(exp.enclosure, x, exp.range);
    views::CoeffWriter<float, 1, 2, codecs::Endpoint>{
        args.output_ptr<float>(0), args.output_ptr<float>(1), args.output_ptr<float>(2), args.batch
    }.store(tid, softplus.enclosure);
}
JNP_DEFINE_KERNEL(body)
"""


@pytest.mark.parametrize("backend", _BACKENDS)
def test_caller_owned_cpp_kernel_embeds_compose_directly(backend: Platform) -> None:
    with jax.default_device(_device(backend)):
        n = 8
        shape = (n,)
        p = _case(1, 2, np.float32, Interval, shape)
        lower, upper = ia.endpoints(p.interval_coeffs)
        real, lo, hi = invoke_kernel(
            KernelSpec("caller_owned_compose", _EMBEDDED, fast_math=True),
            (p.real_coeffs, lower, upper),
            tuple(jax.ShapeDtypeStruct((count, n), np.float32) for count in (2, 1, 1)),
            batch=n, in_ranks=(2, 2, 2), out_ranks=(2, 2, 2), platform=backend,
        )
        actual = MixedIntervalPolynomial(real, Interval(lo, hi), dim=1)
        region = Interval(jnp.asarray([-0.5], np.float32), jnp.asarray([0.5], np.float32))
        y = Interval(jnp.asarray(-0.25, np.float32), jnp.asarray(0.75, np.float32))
        exp, image = compose_enclosure_v2(
            "exp", p, region, degree=2, supplied_range=y, return_value_range=True, platform=backend
        )
        assert isinstance(exp, MixedIntervalPolynomial) and image is not None
        expected, _ = compose_enclosure_v2(
            "softplus", exp, region, degree=2, supplied_range=image, platform=backend
        )
        assert isinstance(expected, MixedIntervalPolynomial)
        _poly_close(actual, expected)


@pytest.mark.parametrize(
    "primitive, dim, degree, algorithm, codec, prepared",
    (
        ("exp", 1, 2, "specialized", Interval, False),
        ("exp", 3, 2, "specialized", Interval, False),
        ("exp", 3, 3, "generic", Interval, False),
        ("softplus", 1, 2, "specialized", Interval, False),
        ("softplus", 3, 2, "specialized", Interval, False),
        ("softplus", 1, 3, "specialized", Interval, False),
        ("softplus", 3, 3, "generic", Interval, False),
        ("exp", 2, 2, "specialized", Interval, True),
        ("softplus", 2, 2, "specialized", MidpointRadius, True),
    ),
)
def test_vertical_slice_fp32_ptx_clean_and_register_budget(
    primitive: str, dim: int, degree: int, algorithm: Algorithm, codec: Representation, prepared: bool
) -> None:
    spec = emit_compose_kernel(
        primitive,
        dtype=np.dtype(np.float32),
        dim=dim,
        degree=degree,
        stored=working_coefficient_layout(dim, degree),
        representation=codec,
        algorithm=algorithm,
        has_bias=True,
        range_axes=1,
        return_value_range=True,
        contraction_size=8 if prepared else None,
        perm_axes=2 if prepared and codec is Interval else 0,
    )
    ptx = compile_cuda_ptx(spec.source, compute_arch="compute_90", fast_math=spec.fast_math)
    report = audit_ptx(ptx, arch="sm_90")
    assert report.registers is not None, "ptxas register statistics required for the vertical-slice gate"
    assert report.spill_stores_bytes == report.spill_loads_bytes == 0
    # 3D cubic generic (30 scalars/enclosure) uses an out-of-line reduced_product call frame
    # with zero register spills and zero FP64 instructions (same known limit as Warp).
    assert_fp32_clean(
        report,
        allow_local_memory=(dim == 3 and degree == 3 and algorithm == "generic"),
        max_registers=255,
    )


@pytest.mark.parametrize("backend", _BACKENDS)
def test_runtime_batch_no_recompile(backend: Platform) -> None:
    with jax.default_device(_device(backend)):
        region = Interval(jnp.asarray([-0.25], np.float32), jnp.asarray([0.25], np.float32))

        def apply(p: MixedIntervalPolynomial):
            return compose_enclosure_v2("exp", p, region, degree=2, platform=backend)

        keys = set()
        for batch in (128, 1024, 4096):
            inner = _case(1, 2, np.float32, Interval, (batch,), fixed_only=True)
            jaxpr = jax.make_jaxpr(apply)(inner).jaxpr
            (ffi,) = (eq for eq in jaxpr.eqns if eq.primitive.name == "ffi_call")
            attrs = dict(ffi.params["attributes"])
            assert attrs["batch"] == batch
            assert len(ffi.invars) == len(ffi.outvars) == 3
            keys.add(attrs["artifact_key"])
            actual, image = apply(inner)
            assert isinstance(actual, MixedIntervalPolynomial) and image is None
            np.testing.assert_allclose(actual.real_coeffs[0], jnp.exp(inner.real_coeffs[0]), rtol=4e-7)
        assert len(keys) == 1
