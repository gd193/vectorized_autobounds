"""Warp enclosure launch, representation, fusion, fallback and root integration."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from jnp_bounds.types import (
    IntermediateEnclosure,
    Interval,
    IntervalRep,
    MidpointRadius,
    MixedIntervalPolynomial,
)
from tests._helpers import warp_plan

jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.warp

# Explicit Warp composition selection for the optimized Softplus kernels.
SOFTPLUS: dict[str, Any] = {"primitive": "softplus", "algorithm": "specialized"}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize(
    "primitive,algorithm,supplied",
    [
        ("softplus", "specialized", True),
        ("exp", "specialized", True),
        ("exp", "specialized", False),
        ("log", "specialized", True),
        ("log", "specialized", False),
        ("pow", "specialized", True),
        ("pow", "specialized", False),
        ("exp", "generic", True),
        ("log", "generic", False),
    ],
)
def test_scalar_radius_composition_compact_ffi_and_outer_vmap(
    dtype, fused, primitive, algorithm, supplied
):
    """Coefficient/query groups stay independent across compact FFI launches."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.types import ScalarRadius

    queries, features, dim = 2, 32, 2
    real = jnp.linspace(-0.3, 0.4, 3 * queries * features, dtype=dtype).reshape(
        3, queries, features
    )
    if primitive in ("log", "pow"):
        real = real.at[0].add(2)
    midpoint = real / 8
    radius = jnp.asarray([0.01, 0.03, 0.02, 0.06, 0.04, 0.09], dtype).reshape(3, queries, 1)
    poly = MixedIntervalPolynomial.create(real, ScalarRadius(midpoint, radius), dim=dim)
    region = ScalarRadius(jnp.zeros((queries, dim), dtype), jnp.asarray([[0.3], [0.4]], dtype))
    actual = Interval(real[0] - dtype(0.1), real[0] + dtype(0.1)) if supplied else None
    with_range = primitive in ("exp", "log", "pow")

    def call(p, z, y):
        from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

        arithmetic = TaylorEnclosureArithmetic(
            2,
            Interval(jnp.zeros(dim, dtype), jnp.zeros(dim, dtype)),
            composition_algorithm=algorithm,
            composition_implementation="warp_fused" if fused else "warp",
        )
        params = (("exponent", -1.0), ("native", "reciprocal")) if primitive == "pow" else ()
        value = arithmetic.get_elementwise_fun(
            primitive, params=params, query_region=z, return_intermediate=True
        )(p, y)
        return (value.enclosure, value.trust_region) if with_range else value.enclosure

    full_result = jax.jit(call)(poly, region, actual)
    result = full_result[0] if with_range else full_result
    assert np.all(np.isfinite(ia.lower(result.interval_coeffs)))
    assert np.all(np.isfinite(ia.upper(result.interval_coeffs)))
    assert result.interval_coeffs.radius.shape == (3, queries, 1)
    assert result.interval_coeffs.radius.size * features == result.interval_coeffs.midpoint.size
    # Distinct launches and query values catch both outer FFI and inner query
    # indexing. No expanded radius buffers cross the FFI boundary.
    polys = jax.tree.map(lambda x: jnp.stack((x, x * 1.5)), poly)
    regions = jax.tree.map(lambda x: jnp.stack((x, x * 0.5)), region)
    actuals = jax.tree.map(lambda x: jnp.stack((x, x * dtype(1.5))), actual)
    mapped = jax.jit(jax.vmap(call))(polys, regions, actuals)
    for i in range(2):
        expected = jax.jit(call)(
            jax.tree.map(lambda x: x[i], polys),
            jax.tree.map(lambda x: x[i], regions),
            jax.tree.map(lambda x: x[i], actuals),
        )
        for mapped_leaf, wanted in zip(
            jax.tree.leaves(mapped), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_array_equal(mapped_leaf[i], wanted)
    program = jax.make_jaxpr(call)(poly, region, actual).jaxpr
    calls = [eq for eq in program.eqns if eq.primitive.name == "ffi_call"]
    assert len(calls) == (1 if fused else 2)
    assert len(calls[-1].outvars) == (5 if with_range else 3)
    # Last coefficient input is the radius, with one column per query.
    assert all(eq.invars[-1].aval.shape == (3, queries) for eq in calls)
    assert all(eq.invars[1].aval.shape == (1, queries) for eq in calls)
    if fused and with_range:

        def chain(p, z, y):
            first, image = call(p, z, y)
            return call(first, z, image)

        # A singleton query makes the input-region transpose a metadata view;
        # then any loop fusion would expose extra arithmetic around composition.
        query = (
            jax.tree.map(lambda x: x[:, :1], poly),
            jax.tree.map(lambda x: x[:1], region),
            jax.tree.map(lambda x: x[:1], actual),
        )
        program = jax.make_jaxpr(chain)(*query).jaxpr
        assert sum(eq.primitive.name == "ffi_call" for eq in program.eqns) == 2
        assert {eq.primitive.name for eq in program.eqns} <= {
            "ffi_call",
            "reshape",
            "broadcast_in_dim",
            "transpose",
        }
        compiled = jax.jit(chain).lower(*query).compile()
        assert "kind=kLoop" not in compiled.as_text()
        _, image = compiled(*query)
        native = {"exp": jnp.exp, "log": jnp.log, "pow": jnp.reciprocal}[primitive]
        truth = jax.jit(lambda x: native(native(x)))(real[0, :1])
        assert np.all(image.lower <= truth) and np.all(truth <= image.upper)
    if fused:
        dense = MixedIntervalPolynomial.create(
            real, ia.scalar_radius_expand(poly.interval_coeffs), dim=dim
        )
        reference = jax.jit(call)(dense, region, actual)
        if with_range:
            reference = reference[0]
        np.testing.assert_array_equal(result.real_coeffs, reference.real_coeffs)
        from tests._helpers import assert_close

        # The feature loop changes CUDA arithmetic scheduling: coefficient
        # agreement is a numerical comparison, independent of the exact/4-ULP
        # sampled containment checks in test_scalar_radius_bounds.py.
        assert_close(result.interval_coeffs.midpoint, reference.interval_coeffs.midpoint, n_ulp=4)
        assert_close(
            result.interval_coeffs.radius,
            jnp.max(reference.interval_coeffs.radius, axis=-1, keepdims=True),
            n_ulp=4,
        )


@pytest.mark.parametrize(
    "dtype,dim,features",
    [(dtype, dim, 16) for dtype in (jnp.float32, jnp.float64) for dim in (1, 2, 3)]
    + [(jnp.float32, 3, 7)]
    + [(dtype, dim, 1) for dtype in (jnp.float32, jnp.float64) for dim in (1, 2, 3)],
)
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
def test_softplus_opt_in_launches_and_vmap(dtype, dim, features, affine, representation):
    """Production dispatch, separate/fused identity, native AD and query layout."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
    from jnp_bounds.types import MidpointRadius

    iv = Interval if representation == "endpoints" else MidpointRadius
    from tests._helpers import assert_close

    if jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    rng = np.random.default_rng(819)
    queries = 4
    n = 0 if affine else dim * (dim + 1) // 2
    real = jnp.asarray(rng.uniform(-2, 2, (queries, dim + 1, features)), dtype)
    lower = jnp.asarray(rng.uniform(-2, 0, (queries, n, features)), dtype)
    upper = jnp.asarray(rng.uniform(0, 2, (queries, n, features)), dtype)
    zl = jnp.asarray(rng.uniform(-1, 0, (queries, dim)), dtype)
    zu = jnp.asarray(rng.uniform(0, 1, (queries, dim)), dtype)

    if representation == "midpoint_radius":
        coeffs = ia.from_endpoints(lower, upper, like=MidpointRadius)
        region = ia.from_endpoints(zl, zu, like=MidpointRadius)
        lower, upper = coeffs.midpoint, coeffs.radius
        zl, zu = region.midpoint, region.radius

    def one(r, l, h, lo, hi, implementation):
        inner = MixedIntervalPolynomial.create(r, iv(l, h), dim=dim)
        arithmetic = TaylorEnclosureArithmetic(
            2,
            iv(lo, hi),
            composition_algorithm="specialized",
            composition_implementation=implementation,
        )
        return arithmetic.get_elementwise_fun("softplus")(inner)

    results = []
    for implementation in ("warp", "warp_fused"):
        call = lambda r, l, h, lo, hi: one(r, l, h, lo, hi, implementation)
        batched = jax.jit(jax.vmap(call))(real, lower, upper, zl, zu)
        for q in range(queries):
            single = call(real[q], lower[q], upper[q], zl[q], zu[q])
            jax.tree.map(
                np.testing.assert_array_equal,
                jax.tree.map(lambda x: x[q], batched),
                single,
            )
        # Direct coefficient-major launch: no per-query coefficient transpose
        # at the FFI boundary. Distinct regions catch query/feature indexing bugs.
        from jnp_bounds.warp_kernels.api import compose_enclosure

        inner_batch = MixedIntervalPolynomial.create(
            jnp.moveaxis(real, 0, 1),
            iv(jnp.moveaxis(lower, 0, 1), jnp.moveaxis(upper, 0, 1)),
            dim=dim,
        )

        def direct_call(p, z):
            return compose_enclosure(
                warp_plan(p, fused=implementation == "warp_fused", **SOFTPLUS), p, z, batched=True
            )

        direct = jax.jit(direct_call)(inner_batch, iv(zl, zu))
        # Bias is applied once to c0 by both modular and fused loaders.
        # Distinct feature values catch query/feature addressing errors.
        for bias in (jnp.asarray(0.37, dtype), jnp.linspace(-0.7, 0.4, features, dtype=dtype)):
            shifted = MixedIntervalPolynomial.create(
                inner_batch.real_coeffs.at[0].add(bias),
                inner_batch.interval_coeffs,
                dim=dim,
            )
            with_bias = jax.jit(
                lambda p, z, b: compose_enclosure(
                    warp_plan(p, fused=implementation == "warp_fused", bias=b, **SOFTPLUS),
                    p,
                    z,
                    batched=True,
                    bias=b,
                )
            )(inner_batch, iv(zl, zu), bias)
            jax.tree.map(
                np.testing.assert_array_equal, with_bias, jax.jit(direct_call)(shifted, iv(zl, zu))
            )

        program = jax.make_jaxpr(direct_call)(inner_batch, iv(zl, zu)).jaxpr
        # Adapter performs layout plumbing only, never endpoint arithmetic.
        assert {eq.primitive.name for eq in program.eqns} <= {
            "reshape",
            "transpose",
            "ffi_call",
            "broadcast_in_dim",
            "slice",
            "squeeze",
        }
        calls = [eq for eq in program.eqns if eq.primitive.name == "ffi_call"]
        assert len(calls) == (1 if implementation == "warp_fused" else 2)
        # Output-only buffers must not be passed back as initialized inputs.
        count = 3 if affine else 5
        assert [len(eq.invars) for eq in calls] == (
            [count] if implementation == "warp_fused" else [count, count + 1]
        )
        assert all(eq.invars[0].aval.shape == (dim, queries) for eq in calls)
        assert all(
            eq.invars[0].aval.shape == (queries, dim)
            for eq in program.eqns
            if eq.primitive.name == "transpose"
        )
        jax.tree.map(
            np.testing.assert_array_equal,
            direct,
            jax.tree.map(lambda x: jnp.moveaxis(x, 0, 1), batched),
        )
        if affine:
            # Register-zero specialization agrees with an explicitly quadratic
            # input whose top coefficients are zero; no tolerance change.
            zero = jnp.zeros((dim * (dim + 1) // 2, queries, features), dtype)
            padded = MixedIntervalPolynomial.create(
                inner_batch.real_coeffs, iv(zero, zero), dim=dim
            )
            jax.tree.map(
                np.testing.assert_array_equal,
                direct,
                jax.jit(direct_call)(padded, iv(zl, zu)),
            )
        # The adapter also accepts scalar polynomials and multi-axis batches.
        for shape in ((), (2, features // 2) if features % 2 == 0 else (1, features)):
            take = 1 if not shape else features
            reshaped = call(
                real[0, :, :take].reshape(dim + 1, *shape),
                lower[0, :, :take].reshape(n, *shape),
                upper[0, :, :take].reshape(n, *shape),
                zl[0],
                zu[0],
            )
            np.testing.assert_array_equal(
                reshaped.real_coeffs.reshape(dim + 1, take),
                np.asarray(batched.real_coeffs[0, :, :take]),
            )
            np.testing.assert_array_equal(
                ia.lower(reshaped.interval_coeffs).reshape(dim * (dim + 1) // 2, take),
                np.asarray(ia.lower(batched.interval_coeffs)[0, :, :take]),
            )
            np.testing.assert_array_equal(
                ia.upper(reshaped.interval_coeffs).reshape(dim * (dim + 1) // 2, take),
                np.asarray(ia.upper(batched.interval_coeffs)[0, :, :take]),
            )
        results.append(batched)
    if representation == "endpoints":
        jax.tree.map(np.testing.assert_array_equal, *results)
    else:
        # Separate mode rounds the elemental interval through m/r storage;
        # fused mode keeps it in registers. Fixed coefficients still agree.
        np.testing.assert_array_equal(results[0].real_coeffs, results[1].real_coeffs)

    # A shared (dim,) region is read once per query; per-output regions keep the
    # general (dim, features) layout. Identical values must give identical bits.
    inner = MixedIntervalPolynomial.create(real[0], iv(lower[0], upper[0]), dim=dim)
    wide = iv(*(jnp.broadcast_to(z[0][:, None], (dim, features)) for z in (zl, zu)))
    for fused in (False, True):
        jax.tree.map(
            np.testing.assert_array_equal,
            compose_enclosure(warp_plan(inner, fused=fused, **SOFTPLUS), inner, iv(zl[0], zu[0])),
            compose_enclosure(warp_plan(inner, fused=fused, **SOFTPLUS), inner, wide),
        )
    result = results[0]
    if dtype == jnp.float32 and dim == 3 and not affine:
        from jnp_bounds.warp_kernels.api import build_composition_kernel

        # Native Warp callers may use strided views; only the JAX FFI path
        # specializes to packed buffers. Compare both paths on identical data.
        host = [
            np.broadcast_to(np.asarray(x)[..., None], (queries, dim, features)) for x in (zl, zu)
        ] + [np.asarray(x) for x in (real, lower, upper)]
        buffers = [
            wp.array(np.ascontiguousarray(x.reshape(-1, features).T), device="cuda:0").transpose()
            for x in host
        ]
        native = build_composition_kernel(
            warp_plan(inner, **SOFTPLUS),
            features,
            return_jax_ffi_flag=False,
            interval_representation=representation,
        )
        wp.launch(
            native,
            dim=queries * features,
            inputs=buffers,
            device="cuda:0",
        )
        expected = (results[1].real_coeffs, *jax.tree.leaves(results[1].interval_coeffs))
        for actual, wanted in zip(buffers[2:], expected):
            np.testing.assert_array_equal(actual.numpy(), np.asarray(wanted).reshape(-1, features))
    assert np.all(ia.lower(result.interval_coeffs) <= ia.upper(result.interval_coeffs))
    # Fixed-coefficient comparison is against native JAX forward/JVP, not an
    # independently evaluated mathematical sigmoid. Transcendental backends
    # need not agree bitwise; this is an implementation comparison, not validity.
    c = real[:, 0]
    p0, p1 = jax.jvp(jax.nn.softplus, (c,), (jnp.ones_like(c),))
    assert_close(result.real_coeffs[:, 0], p0, n_ulp=4, dtype=dtype)
    assert_close(result.real_coeffs[:, 1:], p1[:, None] * real[:, 1:], n_ulp=4, dtype=dtype)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("fuse_fp", [False, True], ids=["no-fma", "production-fma"])
def test_softplus_nan_fallback_matches_checked(dtype, dim, fuse_fp):
    """Unchecked pass plus per-thread exact redo equals checked composition bitwise.

    Ordinary data never reaches the redo, so inject infinities, NaN, signed
    zeros, extremes and subnormals. Reference: one kernel of checked functions.
    Keep both algorithm-isolation (no FMA) and production compilation. The
    latter documents known one-ULP f64 differences from contraction choices;
    this is implementation agreement, not a containment test.
    """
    from jnp_bounds.warp_kernels import get_composition_thread
    from jnp_bounds.warp_kernels.orchestration import _build_composition_kernel

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    wd = wp.dtype_from_jax(dtype)
    n, features, queries = dim * (dim + 1) // 2, 32, 64
    top = jnp.zeros(n, dtype=dtype)
    inner = MixedIntervalPolynomial.create(
        jnp.zeros(dim + 1, dtype=dtype), Interval(top, top), dim=dim
    )
    plan = warp_plan(inner, **SOFTPLUS)
    compose, _, _ = get_composition_thread(replace(plan, arithmetic="checked"))
    interval_t = wp.types.vector(length=2, dtype=wd)
    r_t, a_t, z_t = (wp.types.vector(length=k, dtype=wd) for k in (dim + 1, 2 * n, dim))
    arr = wp.array2d(dtype=wd)

    def reference(zl, zu, r, al, au):
        tid = wp.tid()
        b, h = tid // features, tid % features
        real, top, lo, hi = r_t(), a_t(), z_t(), z_t()
        for i in range(wp.static(dim + 1)):
            real[i] = r[b * (dim + 1) + i, h]
        for i in range(wp.static(n)):
            top[2 * i] = al[b * n + i, h]
            top[2 * i + 1] = au[b * n + i, h]
        for i in range(wp.static(dim)):
            lo[i] = zl[b * dim + i, h]
            hi[i] = zu[b * dim + i, h]
        res, out, _ = compose(real, top, lo, hi, interval_t())
        for i in range(wp.static(dim + 1)):
            r[b * (dim + 1) + i, h] = res[i]
        for i in range(wp.static(n)):
            al[b * n + i, h] = out[2 * i]
            au[b * n + i, h] = out[2 * i + 1]

    # This module uses string annotations; give Warp the dtype-specific types.
    reference.__annotations__ = dict.fromkeys(("zl", "zu", "r", "al", "au"), arr)
    options = {"fuse_fp": fuse_fp}
    reference = wp.kernel(enable_backward=False, module="unique", module_options=options)(reference)

    # Fresh kernels keep per-test compiler options isolated from cached ones.
    def build(
        batch, *, return_jax_ffi_flag=True, interval_representation=Interval, prepare_matmul=0
    ):
        from jnp_bounds.primitives import catalog

        local_plan = replace(plan, epilogue="affine") if prepare_matmul else plan
        return _build_composition_kernel.__wrapped__(
            local_plan,
            catalog.get(plan.primitive, plan.provider),
            batch,
            wd,
            return_jax_ffi_flag,
            1,
            interval_representation,
            0,
            prepare_matmul,
            1,
            interval_representation,
            None,
            1,
        )

    dt = np.dtype(dtype)
    info = np.finfo(dt)
    rng = np.random.default_rng(311 + dim)
    size = queries * features
    r = rng.uniform(-2, 2, (dim + 1, size)).astype(dt)
    r[0] = rng.choice([-40, -1e-8, 0, 0.37, 40], size)
    lo, hi = (s * rng.uniform(0, 2, (dim, size)).astype(dt) for s in (-1, 1))
    al = rng.uniform(-8, 0, (n, size)).astype(dt)
    au = (al + rng.uniform(0, 8, (n, size))).astype(dt)
    special = np.array(
        [np.inf, -np.inf, np.nan, 0.0, -0.0, info.max, -info.max, info.smallest_subnormal], dt
    )
    for x in (lo, hi, r, al, au):
        mask = rng.random(x.shape) < 0.3 / x.shape[0]
        x[mask] = rng.choice(special, int(mask.sum()))
    # One deterministic lane produces unchecked 0*inf when forming V.
    r[:, 0], lo[:, 0], hi[:, 0], al[:, 0], au[:, 0] = 0, 0, np.inf, 0, 0
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    al, au = np.minimum(al, au), np.maximum(al, au)
    host = [
        np.moveaxis(x.reshape(len(x), queries, features), 0, 1).reshape(-1, features).copy()
        for x in (lo, hi, r, al, au)
    ]
    outputs = []
    for kernel in (
        reference,
        build(features, return_jax_ffi_flag=False),
        build(features).kernel,
    ):
        kernel.module.options.update(options)
        kernel.module.mark_modified()
        buffers = [wp.array(x, device="cuda:0") for x in host]
        wp.launch(kernel, dim=size, inputs=buffers, device="cuda:0")
        outputs.append([b.numpy() for b in buffers[2:]])
    # Same pathological inputs in coefficient-major buffers exercise volatile
    # reloads as well as the ordinary fast-path addressing.
    kernel = build(size).kernel
    kernel.module.options.update(options)
    kernel.module.mark_modified()
    buffers = [wp.array(np.ascontiguousarray(x), device="cuda:0") for x in (lo, hi, r, al, au)]
    wp.launch(
        kernel,
        dim=size,
        inputs=buffers,
        device="cuda:0",
    )
    outputs.append(
        [
            np.moveaxis(b.numpy().reshape(-1, queries, features), 0, 1).reshape(-1, features)
            for b in buffers[2:]
        ]
    )
    # Check the layout change before any known checked-vs-FMA discrepancy.
    for _, lower, upper in outputs:
        np.testing.assert_array_equal(lower[:n, 0], 0)
        np.testing.assert_array_equal(upper[:n, 0], 0)
    for got, want in zip(outputs[-1], outputs[2]):
        np.testing.assert_array_equal(got, want)
    if dtype == jnp.float32 and dim == 3:
        # Exercise prepared stores through the fast AND checked-fallback paths.
        # Q is checked against the same rounded midpoint/radius output.
        from jnp_bounds import interval_arithmetic as ia

        prepared_outputs = []
        for prepare in (0, 32):
            kernel = build(
                size,
                interval_representation=MidpointRadius,
                prepare_matmul=prepare,
            ).kernel
            kernel.module.options.update(options)
            kernel.module.mark_modified()
            arrays = (lo, np.abs(hi), r, al, np.abs(au))
            buffers = [wp.array(np.ascontiguousarray(x), device="cuda:0") for x in arrays]
            wp.launch(
                kernel,
                dim=size,
                inputs=buffers,
                device="cuda:0",
            )
            prepared_outputs.append([b.numpy() for b in buffers[2:]])
        ordinary, prepared = prepared_outputs
        for got, want in zip(prepared[:2], ordinary[:2], strict=True):
            np.testing.assert_array_equal(got, want)
        alpha, beta = ia.midpoint_radius_matmul_factors(32, dtype)
        with np.errstate(invalid="ignore", over="ignore"):
            expected = alpha * np.abs(ordinary[1]) + beta * ordinary[2]
        # One FMA versus separately rounded multiply+add can differ by one ULP.
        np.testing.assert_array_max_ulp(prepared[2], expected, maxulp=1)

    for actual in outputs[1:]:
        for got, want in zip(actual, outputs[0]):
            np.testing.assert_array_equal(got, want)  # NaN == NaN
            finite = ~np.isnan(want)
            np.testing.assert_array_equal(np.signbit(got[finite]), np.signbit(want[finite]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_softplus_opt_in_rejects_mixed_precision(dtype):
    from jnp_bounds.warp_kernels.api import build_composition_kernel

    top = jnp.zeros(6, dtype=dtype)
    inner = MixedIntervalPolynomial.create(jnp.zeros(4, dtype=dtype), Interval(top, top), dim=3)
    plan = warp_plan(inner, **SOFTPLUS)
    other = jnp.float64 if dtype == jnp.float32 else jnp.float32
    with pytest.raises(ValueError, match="mixed precision"):
        build_composition_kernel(plan, 1, compute_dtype=other)

    prepared = replace(plan, epilogue="affine")
    with pytest.raises(ValueError, match="Prepared matmul output"):
        build_composition_kernel(prepared, 1, prepare_matmul=4)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    "consumer",
    [
        "single",
        "shared-bias",
        "shared-dot",
        "shared-activation",
        "no-bias",
        "late-point",
        "producer-no-bias",
    ],
)
def test_softplus_affine_graph_fusion(
    dtype, representation, implementation, batched, consumer, monkeypatch
):
    """Bias/producer fusion preserves coefficients and respects shared consumers."""
    from jnp_bounds.autobounds import taylor_bounds

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    w = jnp.asarray([[0.3, -0.7, 0.2], [0.4, 0.1, -0.2]], dtype)
    b = jnp.asarray([0.13, -0.27], dtype)
    x = jnp.asarray([[0.2, -0.3, 0.1], [-0.5, 0.1, 0.7]], dtype)
    if not batched:
        x = x[0]

    def network(w, b, x):
        # Adjacent producer-consumer fusion requires the point operand ready.
        weight = None if consumer == "late-point" else w[:, :2]
        if consumer == "no-bias":
            weight = weight.T
        first = w @ x
        hidden = jax.nn.softplus(first if consumer == "producer-no-bias" else first + b)
        if consumer == "late-point":
            weight = w[:, :2]  # deliberately separates Softplus from its dot
        affine = hidden @ weight if consumer == "no-bias" else weight @ hidden
        y = affine if consumer == "no-bias" else affine + b
        z = jax.nn.softplus(y)
        if consumer == "shared-activation":
            return z + hidden
        if consumer == "shared-bias":
            return z + y
        if consumer == "shared-dot":
            return z + affine
        return z

    options = {
        "batched": batched,
        "interval_representation": representation,
        "composition_algorithm": "specialized",
        "composition_implementation": implementation,
    }
    optimized = taylor_bounds(
        network, 2, precision_mode="fp32" if dtype == jnp.float32 else "fp64", **options
    )
    observed = taylor_bounds(network, 2, optimize=False, **options)
    kwargs = {"trust_region_size": jnp.asarray(0.04, dtype)}
    got = jax.jit(optimized)(w, b, x, **kwargs)
    want = jax.jit(observed)(w, b, x, **kwargs)
    jax.tree.map(np.testing.assert_array_equal, got, want)
    if not batched and consumer == "single":
        biases = jnp.stack((b, -b))
        centers = jnp.stack((x, -x))
        outer = jax.jit(jax.vmap(lambda bias, center: optimized(w, bias, center, **kwargs)))(
            biases, centers
        )
        reference = jax.jit(jax.vmap(lambda bias, center: observed(w, bias, center, **kwargs)))(
            biases, centers
        )
        jax.tree.map(np.testing.assert_array_equal, outer, reference)
    program = jax.make_jaxpr(optimized)(w, b, x, **kwargs)

    def calls(jaxpr):
        for eq in jaxpr.eqns:
            if eq.primitive.name == "ffi_call":
                yield eq
            for value in eq.params.values():
                nested = getattr(value, "jaxpr", None)
                if nested is not None:
                    yield from calls(nested)

    ffi = list(calls(program.jaxpr))
    per_layer = 1 if implementation == "warp_fused" else 2
    assert len(ffi) == 2 * per_layer
    eligible = representation == "midpoint_radius" and consumer not in (
        "shared-activation",
        "late-point",
    )
    first_has_bias = consumer != "producer-no-bias"
    second_has_bias = consumer not in ("shared-bias", "no-bias")
    # The first layer uses fixed-only coefficients and two independent range
    # endpoints. The second receives interval coefficients and no supplied range.
    for layer, has_bias in ((0, first_has_bias), (1, second_has_bias)):
        calls_for_layer = ffi[layer * per_layer : (layer + 1) * per_layer]
        count = 5 + has_bias
        assert [len(eq.invars) for eq in calls_for_layer] == (
            [count] if per_layer == 1 else [count, count + 1]
        )
        assert all(0 not in v.aval.shape for eq in calls_for_layer for v in eq.invars)
        if has_bias:
            assert all(eq.invars[2].aval.shape == (2,) for eq in calls_for_layer)
    if not batched and consumer == "single":
        hooked = taylor_bounds(network, 2, trace_hook=lambda *args: None, **options)
        jax.tree.map(np.testing.assert_array_equal, jax.jit(hooked)(w, b, x, **kwargs), got)
        hooked_ffi = list(calls(jax.make_jaxpr(hooked)(w, b, x, **kwargs).jaxpr))
        assert [tuple(v.aval.shape for v in eq.invars) for eq in hooked_ffi] == [
            tuple(v.aval.shape for v in eq.invars) for eq in ffi
        ]

    # Observe trace-time specialization, independently of generated kernel names.

    from jnp_bounds.warp_kernels import api as softplus

    build = softplus.build_composition_kernel
    sizes = []

    def record(*args, **kwargs):
        sizes.append(kwargs.get("prepare_matmul", 0))
        return build(*args, **kwargs)

    monkeypatch.setattr(softplus, "build_composition_kernel", record)
    fresh = taylor_bounds(network, 2, trace_hook=lambda *args: None, **options)
    jax.make_jaxpr(fresh)(w, b, x, **kwargs)
    assert (2 in sizes) == eligible


@pytest.mark.warp
@pytest.mark.parametrize(
    "degree,dim,dtype,representation,implementation,activation",
    [
        (2, 1, jnp.float64, "midpoint_radius", "warp", jax.nn.softplus),
        (2, 2, jnp.float32, "midpoint_radius", "warp_fused", jnp.exp),
        (3, 1, jnp.float32, "midpoint_radius", "warp", jax.nn.softplus),
        (3, 2, jnp.float64, "midpoint_radius", "warp_fused", jax.nn.softplus),
        (3, 3, jnp.float32, "endpoints", "warp_fused", jax.nn.softplus),
        (2, 2, jnp.float64, "scalar_radius", "warp", jax.nn.softplus),
    ],
)
def test_mlp_affine_epilogue_matches_separate_operations(
    degree, dim, dtype, representation, implementation, activation, monkeypatch
):
    from jnp_bounds.autobounds import taylor_bounds
    from jnp_bounds.warp_kernels import api

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    w = jnp.asarray([[0.25, -0.5, 0.125], [0.75, 0.25, -0.375]], dtype)[:, :dim]
    projection = jnp.asarray([[0.5, -0.75], [-0.125, 0.25]], dtype)
    bias = jnp.asarray([0.25, -0.125], dtype)
    center = jnp.asarray([0.125, 0.5, -0.25], dtype)[:dim]

    def network(w, projection, bias, x):
        return projection @ activation(w @ x + bias)

    options = {
        "interval_representation": representation,
        "composition_algorithm": "specialized",
        "composition_implementation": implementation,
    }
    build = api.build_composition_kernel
    requests = []

    def record(plan, *args, **kwargs):
        requests.append(
            (
                plan.degree,
                plan.dim,
                plan.supplied_range,
                plan.image,
                kwargs["compute_dtype"],
                kwargs["prepare_matmul"],
            )
        )
        return build(plan, *args, **kwargs)

    monkeypatch.setattr(api, "build_composition_kernel", record)
    inputs = (w, projection, bias, center)
    radius = jnp.asarray(0.035, dtype)
    fused = jax.jit(taylor_bounds(network, degree, **options))(*inputs, trust_region_size=radius)
    assert requests == [
        (
            degree,
            dim,
            True,
            activation is jnp.exp,
            dtype,
            2 if representation == "midpoint_radius" else 0,
        )
    ]
    separate = jax.jit(taylor_bounds(network, degree, optimize=False, **options))(
        *inputs, trust_region_size=radius
    )
    for got, want in zip(jax.tree.leaves(fused), jax.tree.leaves(separate), strict=True):
        assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "degree,dim,nested",
    [(1, 3, True), (2, 3, False), (2, 3, True), (3, 1, True)],
)
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius", "scalar_radius"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_softplus_prepared_parameters(dtype, degree, dim, nested, representation, batched, shared):
    """Dynamic magnitudes cross nested calls, fusion and ordinary fallback paths."""
    from jnp_bounds.autobounds import prepare_parameters, taylor_bounds

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    params = (
        jnp.asarray([[0.3, -0.7, 0.2], [0.4, 0.1, -0.2]], dtype)[:, :dim],
        jnp.asarray([[0.2, -0.4], [0.1, 0.5]], dtype),
    )
    x = jnp.asarray([[0.2, -0.3, 0.1], [-0.5, 0.1, 0.7]], dtype)[:, :dim]
    if not batched:
        x = x[0]

    def network(p, x):
        h = jax.nn.softplus(p[0] @ x)
        y = p[1] @ h
        return y + h if shared else y

    target = jax.jit(lambda p, x: jax.jit(network)(p, x)) if nested else network
    bound = jax.jit(
        taylor_bounds(
            target,
            degree,
            batched=batched,
            interval_representation=representation,
            composition_algorithm="specialized",
            composition_implementation="warp_fused",
        )
    )
    for scale in (1.0, -2.0):
        current = jax.tree.map(lambda w: w * scale, params)
        prepared = prepare_parameters(current)
        center = x * scale
        got = bound(prepared, center, trust_region_size=dtype(0.04))
        want = bound(current, center, trust_region_size=dtype(0.04))
        jax.tree.map(np.testing.assert_array_equal, got, want)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree,dim", [(2, 3), (3, 1)])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
def test_composition_and_roots_share_register_functions(dtype, degree, dim, representation):
    """Compare existing two/one-FFI composition modes with one embedded raw kernel."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.mixed_polynomials_arithmetic import restrict_to_line
    from jnp_bounds.polynomial_roots import ray_envelope_roots, solve_3rd_order_bound
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
    from jnp_bounds.warp_kernels import (
        compose_enclosure,
        cubic_bound_function,
        get_composition_thread,
        real_root_function,
        restriction_function,
    )
    from jnp_bounds.warp_kernels.common.io.arrays import array_reader, array_writer
    from jnp_bounds.warp_kernels.common.io.enclosures import coefficient_reader, region_reader
    from jnp_bounds.warp_kernels.common.io.intervals import interval_codec

    batch, wd = 3, wp.dtype_from_jax(dtype)
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    count = dim_degree_to_coeff_len_cache[dim, degree] - fixed
    codec = interval_codec(representation)
    options = {
        "primitive": "pow",
        "algorithm": "generic",
        "degree": degree,
        "params": (("exponent", float(degree)), ("native", "pow")),
    }
    # Exact dyadic coefficients: f(z)=(c+g.z)**degree crosses each selected level
    # at t=1/2 along direction (1,...,1). Storage does not round these coefficients.
    real = jnp.zeros((fixed, batch), dtype).at[0].set(jnp.asarray([0.25, 0.5, 0.75], dtype))
    gradient = jnp.asarray([0.5, 0.25, 0.125][:dim], dtype)
    real = real.at[1 : dim + 1].set(jnp.broadcast_to(gradient[:, None], (dim, batch)))
    inner = MixedIntervalPolynomial.create(
        real, ia.from_point(jnp.zeros((count, batch), dtype), like=codec.representation), dim=dim
    )
    region = ia.from_endpoints(
        jnp.full(dim, -0.25, dtype), jnp.full(dim, 0.75, dtype), like=codec.representation
    )
    directions = jnp.ones((dim, batch), dtype)
    level = (real[0] + jnp.sum(gradient) / 2) ** degree
    queries = jnp.stack(
        [jnp.ones(batch, dtype), jnp.zeros(batch, dtype), jnp.ones(batch, dtype), level]
    )

    compose, _, _ = get_composition_thread(warp_plan(inner, **options))
    interval_t = wp.types.vector(length=2, dtype=wd)
    restrict = restriction_function(wd, dim, degree, True)
    solve = real_root_function(wd, degree, False)
    radius = cubic_bound_function(wd, 6)
    read = coefficient_reader(
        wd, (fixed, count), (fixed, count), batch, interval_representation=representation
    )
    read_region = region_reader(wd, dim, 1, interval_representation=representation)
    read_direction = array_reader(dim, wd, batch)
    read_query = array_reader(4, wd, batch)
    write_roots = array_writer(3, wd, batch)
    write_status = array_writer(1, wp.int32, batch)
    write_radius = array_writer(1, wd, batch)
    direction_t = wp.types.vector(length=dim, dtype=wd)
    query_t = wp.types.vector(length=4, dtype=wd)
    status_t = wp.types.vector(length=1, dtype=wp.int32)
    radius_t = wp.types.vector(length=1, dtype=wd)

    @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
    def embedded(
        zl: wp.array2d(dtype=wd),
        zu: wp.array2d(dtype=wd),
        r: wp.array2d(dtype=wd),
        al: wp.array2d(dtype=wd),
        au: wp.array2d(dtype=wd),
        direction: wp.array2d(dtype=wd),
        query: wp.array2d(dtype=wd),
        roots: wp.array2d(dtype=wd),
        status: wp.array2d(dtype=wp.int32),
        radii: wp.array2d(dtype=wd),
    ):
        tid = wp.tid()
        real, top = read(r, al, au, tid)
        lo, hi = read_region(zl, zu, wp.int32(0))
        result_real, result_top, _ = compose(real, top, lo, hi, interval_t())
        line, endpoint = restrict(
            result_real, result_top, read_direction(direction, direction_t(), tid)
        )
        q = read_query(query, query_t(), tid)
        d, e, b, a = line[0] - q[3], line[1], endpoint[1], wd(0)
        if wp.static(degree == 3):
            b, a = line[2], endpoint[1]
        values, code = solve(d, e, b, a, q[1], q[2])
        write_roots(roots, values, tid)
        write_status(status, status_t(code), tid)
        write_radius(radii, radius_t(radius(wp.abs(d), wp.abs(e), wp.abs(b), wp.abs(a))), tid)

    inputs = [x.reshape(dim, 1) for x in codec.components(region)] + [
        inner.real_coeffs,
        *codec.components(inner.interval_coeffs),
        directions,
        queries,
    ]
    buffers = [wp.array(np.asarray(x), dtype=wd, device="cuda:0") for x in inputs]
    outputs = [
        wp.empty((rows, batch), dtype=kind, device="cuda:0")
        for rows, kind in [(3, wd), (1, wp.int32), (1, wd)]
    ]
    wp.launch(embedded, batch, inputs=buffers, outputs=outputs, device="cuda:0")
    embedded_roots, embedded_status, embedded_radii = (x.numpy() for x in outputs)

    for fused in (False, True):

        def query(p):
            composed = compose_enclosure(warp_plan(p, fused=fused, **options), p, region)
            roots = ray_envelope_roots(
                composed,
                directions,
                side=1,
                domain=(0.0, 1.0),
                lower_open=False,
                level=level,
                implementation="warp",
            )
            line = restrict_to_line(composed, directions)
            coefficients = jnp.concatenate([line.real_coeffs, ia.upper(line.interval_coeffs)])
            k0 = jnp.abs(coefficients[0] - level)
            k1, k2 = jnp.abs(coefficients[1]), jnp.abs(coefficients[2])
            k3 = jnp.abs(coefficients[3]) if degree == 3 else jnp.zeros_like(k0)
            radii = solve_3rd_order_bound(k0, k1, k2, k3, implementation="warp")
            return composed, roots, radii

        composed, actual, actual_radii = jax.jit(query)(inner)
        reference = jax.jit(
            lambda p: ray_envelope_roots(
                p, directions, side=1, domain=(0.0, 1.0), lower_open=False, level=level
            )
        )(composed)
        np.testing.assert_array_equal(actual.valid, reference.valid)
        np.testing.assert_array_equal(actual.status, reference.status)
        np.testing.assert_array_equal(embedded_status[0], actual.status)
        np.testing.assert_allclose(
            actual.roots, reference.roots, rtol=4 * np.finfo(dtype).eps, atol=0, equal_nan=True
        )
        np.testing.assert_array_equal(embedded_roots, actual.roots)
        np.testing.assert_array_max_ulp(actual.roots[0], np.full(batch, 0.5, dtype), maxulp=4)
        np.testing.assert_array_max_ulp(embedded_radii[0], np.full(batch, 0.5, dtype), maxulp=4)
        np.testing.assert_array_max_ulp(np.asarray(actual_radii), embedded_radii[0], maxulp=4)
        calls = [
            eq for eq in jax.make_jaxpr(query)(inner).jaxpr.eqns if eq.primitive.name == "ffi_call"
        ]
        assert len(calls) == (3 if fused else 4)


@pytest.mark.parametrize(
    "activation,degree,dim,algorithm,backend,with_bias,with_dot,batched",
    [
        (jax.lax.tanh, 1, 3, "specialized", "warp", True, False, False),
        (jax.lax.tanh, 2, 3, "specialized", "warp_fused", True, True, False),
        (jax.lax.tanh, 3, 1, "specialized", "warp_fused", True, False, False),
        (jax.nn.softplus, 2, 3, "specialized", "warp_fused", True, True, False),
        (jax.lax.exp, 2, 3, "specialized", "warp_fused", True, True, True),
        (jax.lax.log, 2, 3, "generic", "warp_fused", False, True, True),
        (jax.lax.sqrt, 2, 3, "specialized", "warp_fused", True, True, False),
        (
            lambda x: jax.lax.pow(x, jnp.float32(1.5)),
            2,
            3,
            "specialized",
            "warp_fused",
            True,
            True,
            True,
        ),
    ],
    ids=["linear", "quadratic", "cubic", "softplus", "exp", "log", "sqrt", "pow"],
)
def test_generalized_activation_graph_fusion(
    activation, degree, dim, algorithm, backend, with_bias, with_dot, batched
):
    from dataclasses import replace

    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds import tracing
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
    from jnp_bounds.intermediate_enclosures import constant_intermediate_enclosure
    from jnp_bounds.interpreter import Context, Value, evaluate
    from jnp_bounds.primitives import bindings
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

    dtype = jnp.float32
    center = jnp.asarray([2.0, 3.0], dtype)
    bias = jnp.asarray([0.2, -0.3], dtype)
    weight = jnp.asarray([[0.3, -0.2], [0.1, 0.4]], dtype)
    features = (3, 2) if batched else (2,)
    box = cast(IntervalRep, MidpointRadius(jnp.zeros(dim, dtype), jnp.full(dim, 0.25, dtype)))
    region = jax.tree.map(lambda v: jnp.broadcast_to(v, (3, dim)), box) if batched else box
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    top = dim_degree_to_coeff_len_cache[dim, degree] - fixed
    real = jnp.full((fixed, *features), 0.125, dtype).at[0].set(center)
    interval = cast(
        IntervalRep,
        MidpointRadius(
            jnp.full((top, *features), 0.25, dtype), jnp.full((top, *features), 0.125, dtype)
        ),
    )
    polynomial = MixedIntervalPolynomial.create(real, interval, dim=dim)
    center = jnp.broadcast_to(center, features)
    # Independent range information survives the bias and reaches composition.
    supplied = Interval(center - dtype(0.11), center + dtype(0.11))

    def network(w, b, x):
        activated = activation(b + x if with_bias else x)
        if with_dot:
            return w @ activated if with_bias else activated @ w
        return activated

    def make_arithmetic(local_region):
        return TaylorEnclosureArithmetic(
            degree,
            local_region,
            composition_algorithm=algorithm,
            composition_implementation=backend,
        )

    registry = bindings.snapshot()
    graph = tracing.plan(jax.make_jaxpr(network)(weight, bias, center.reshape(-1, 2)[0]), registry)
    fused_operations = []
    context = Context(
        make_arithmetic(box),
        make_arithmetic,
        region,
        registry,
        batched=batched,
        trace_hook=lambda op, *_: fused_operations.append(op),
    )

    def execute(poly, actual, w, b, *, optimize):
        values = (
            Value(constant_intermediate_enclosure(w, dim=dim, like=box), magnitude=jnp.abs(w)),
            Value(constant_intermediate_enclosure(b, dim=dim, like=box)),
            Value(IntermediateEnclosure(poly, actual), mapped=batched),
        )
        local = context if optimize else replace(context, optimize=False, trace_hook=None)
        return evaluate(graph, values, local)[0].intermediate

    got = jax.jit(partial(execute, optimize=True))(polynomial, supplied, weight, bias)
    want = jax.jit(partial(execute, optimize=False))(polynomial, supplied, weight, bias)
    assert len(fused_operations) == 1
    operation = fused_operations[0]
    with_static_exponent = any(eqn.primitive is jax.lax.pow_p for eqn in operation.eqns)
    assert len(operation.invars) == 1 + with_bias + with_dot + with_static_exponent
    assert np.all(np.isfinite(ia.endpoints(got.enclosure.interval_coeffs)))
    jax.tree.map(np.testing.assert_array_equal, got.enclosure, want.enclosure)
    if with_dot and activation not in (jax.lax.tanh, jax.nn.softplus):
        assert got.trust_region is not None and want.trust_region is not None
        assert np.all(np.isfinite(ia.endpoints(got.trust_region)))
    jax.tree.map(np.testing.assert_array_equal, got.trust_region, want.trust_region)
