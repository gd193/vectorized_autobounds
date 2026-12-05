"""Warp enclosure launch, representation, affine fusion and root integration."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import (
    IntermediateEnclosure,
    Interval,
    IntervalRep,
    MidpointRadius,
    MixedIntervalPolynomial,
)
from tests._containment import ContainmentCheck
from tests._helpers import warp_plan

jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.warp

# Explicit Warp composition selection for the optimized Softplus kernels.
SOFTPLUS: dict[str, Any] = {"primitive": "softplus", "algorithm": "specialized"}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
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
    dtype, primitive, algorithm, supplied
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
    poly = MixedIntervalPolynomial(real, ScalarRadius(midpoint, radius), dim=dim)
    region = ScalarRadius(jnp.zeros((queries, dim), dtype), jnp.asarray([[0.3], [0.4]], dtype))
    actual = Interval(real[0] - dtype(0.1), real[0] + dtype(0.1)) if supplied else None
    with_range = primitive in ("exp", "log", "pow")

    def call(p, z, y):
        from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

        arithmetic = TaylorEnclosureArithmetic(
            2,
            Interval(jnp.zeros(dim, dtype), jnp.zeros(dim, dtype)),
            composition_algorithm=algorithm,
            composition_implementation="warp",
        )
        params = (("exponent", -1.0), ("native", "reciprocal")) if primitive == "pow" else ()
        value = arithmetic.get_elementwise_fun(
            primitive, params=params, query_region=z, return_intermediate=with_range
        )(p, y)
        return (value.enclosure, value.trust_region) if with_range else value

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
    assert len(calls) == 1
    assert len(calls[-1].outvars) == (5 if with_range else 3)
    # Last coefficient input is the radius, with one column per query.
    assert all(eq.invars[-1].aval.shape == (3, queries) for eq in calls)
    assert all(eq.invars[1].aval.shape == (1, queries) for eq in calls)
    if with_range:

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
    dense = MixedIntervalPolynomial(real, ia.scalar_radius_expand(poly.interval_coeffs), dim=dim)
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
    "dtype,dim,features,affine,representation",
    [
        (jnp.float32, 1, 1, False, "endpoints"),
        (jnp.float64, 2, 16, True, "midpoint_radius"),
        (jnp.float32, 3, 7, True, "endpoints"),
        (jnp.float64, 3, 1, False, "midpoint_radius"),
    ],
)
def test_softplus_opt_in_launches_and_vmap(dtype, dim, features, affine, representation):
    """Production dispatch, native AD and query layout across Warp selections."""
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

    def call(r, l, h, lo, hi):
        inner = MixedIntervalPolynomial(r, iv(l, h), dim=dim)
        arithmetic = TaylorEnclosureArithmetic(
            2,
            iv(lo, hi),
            composition_algorithm="specialized",
            composition_implementation="warp",
        )
        return arithmetic.get_elementwise_fun("softplus")(inner)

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

    inner_batch = MixedIntervalPolynomial(
        jnp.moveaxis(real, 0, 1),
        iv(jnp.moveaxis(lower, 0, 1), jnp.moveaxis(upper, 0, 1)),
        dim=dim,
    )

    def direct_call(p, z):
        return compose_enclosure(warp_plan(p, **SOFTPLUS), p, z, batched=True)[0]

    direct = jax.jit(direct_call)(inner_batch, iv(zl, zu))
    # Bias is applied once to c0.
    # Distinct feature values catch query/feature addressing errors.
    for bias in (jnp.asarray(0.37, dtype), jnp.linspace(-0.7, 0.4, features, dtype=dtype)):
        shifted = MixedIntervalPolynomial(
            inner_batch.real_coeffs.at[0].add(bias),
            inner_batch.interval_coeffs,
            dim=dim,
        )
        with_bias = jax.jit(
            lambda p, z, b: compose_enclosure(
                warp_plan(p, bias=b, **SOFTPLUS),
                p,
                z,
                batched=True,
                bias=b,
            )[0]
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
    assert len(calls) == 1
    # Output-only buffers must not be passed back as initialized inputs.
    count = 3 if affine else 5
    assert len(calls[0].invars) == count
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
        padded = MixedIntervalPolynomial(inner_batch.real_coeffs, iv(zero, zero), dim=dim)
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

    # A shared (dim,) region is read once per query; per-output regions keep the
    # general (dim, features) layout. Identical values must give identical bits.
    inner = MixedIntervalPolynomial(real[0], iv(lower[0], upper[0]), dim=dim)
    wide = iv(*(jnp.broadcast_to(z[0][:, None], (dim, features)) for z in (zl, zu)))
    jax.tree.map(
        np.testing.assert_array_equal,
        compose_enclosure(warp_plan(inner, **SOFTPLUS), inner, iv(zl[0], zu[0]))[0],
        compose_enclosure(warp_plan(inner, **SOFTPLUS), inner, wide)[0],
    )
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
        )
        wp.launch(
            native,
            dim=queries * features,
            inputs=buffers,
            device="cuda:0",
        )
        expected = (batched.real_coeffs, *jax.tree.leaves(batched.interval_coeffs))
        for actual, wanted in zip(buffers[2:], expected):
            np.testing.assert_array_equal(actual.numpy(), np.asarray(wanted).reshape(-1, features))
    assert np.all(ia.lower(batched.interval_coeffs) <= ia.upper(batched.interval_coeffs))
    # Fixed-coefficient comparison is against native JAX forward/JVP, not an
    # independently evaluated mathematical sigmoid. Transcendental backends
    # need not agree bitwise; this is an implementation comparison, not validity.
    c = real[:, 0]
    p0, p1 = jax.jvp(jax.nn.softplus, (c,), (jnp.ones_like(c),))
    assert_close(batched.real_coeffs[:, 0], p0, n_ulp=4, dtype=dtype)
    assert_close(batched.real_coeffs[:, 1:], p1[:, None] * real[:, 1:], n_ulp=4, dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_softplus_opt_in_rejects_mixed_precision(dtype):
    top = jnp.zeros(6, dtype=dtype)
    inner = MixedIntervalPolynomial(jnp.zeros(4, dtype=dtype), Interval(top, top), dim=3)
    other = jnp.float64 if dtype == jnp.float32 else jnp.float32
    with pytest.raises(ValueError, match="mixed precision"):
        warp_plan(inner, **SOFTPLUS, compute_dtype=other)

    with pytest.raises(NotImplementedError, match="affine epilogue"):
        warp_plan(inner, **SOFTPLUS, prepare_matmul=4)


@pytest.mark.parametrize(
    "consumer,dtype,representation,batched",
    [
        ("single", jnp.float32, "midpoint_radius", True),
        ("single", jnp.float64, "endpoints", False),
        ("shared-bias", jnp.float64, "endpoints", True),
        ("shared-dot", jnp.float32, "midpoint_radius", False),
        ("shared-activation", jnp.float32, "endpoints", True),
        ("no-bias", jnp.float64, "midpoint_radius", True),
        ("late-point", jnp.float32, "endpoints", False),
        ("producer-no-bias", jnp.float64, "midpoint_radius", False),
    ],
)
def test_softplus_affine_graph_fusion(dtype, representation, batched, consumer, monkeypatch):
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
        "composition_implementation": "warp",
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
    assert len(ffi) == 2
    eligible = representation == "midpoint_radius" and consumer not in (
        "shared-activation",
        "late-point",
    )
    first_has_bias = consumer != "producer-no-bias"
    second_has_bias = consumer not in ("shared-bias", "no-bias")
    # The first layer receives fixed-only coefficients. The second receives
    # interval coefficients and the propagated value range.
    for layer, has_bias in ((0, first_has_bias), (1, second_has_bias)):
        inputs = ffi[layer].invars
        assert len(inputs) == (5 if layer == 0 else 7) + has_bias
        assert all(0 not in v.aval.shape for v in inputs)
        if has_bias:
            assert inputs[2].aval.shape == (2,)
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
        sizes.append(args[0].prepare_matmul)
        return build(*args, **kwargs)

    monkeypatch.setattr(softplus, "build_composition_kernel", record)
    fresh = taylor_bounds(network, 2, trace_hook=lambda *args: None, **options)
    jax.make_jaxpr(fresh)(w, b, x, **kwargs)
    assert (2 in sizes) == eligible


@pytest.mark.warp
@pytest.mark.parametrize(
    "degree,dim,dtype,representation,activation",
    [
        (2, 1, jnp.float64, "midpoint_radius", jax.nn.softplus),
        (2, 2, jnp.float32, "midpoint_radius", jnp.exp),
        (3, 1, jnp.float32, "midpoint_radius", jax.nn.softplus),
        (3, 2, jnp.float64, "midpoint_radius", jax.nn.softplus),
        (3, 3, jnp.float32, "endpoints", jax.nn.softplus),
        (2, 2, jnp.float64, "scalar_radius", jax.nn.softplus),
    ],
)
def test_mlp_affine_epilogue_matches_separate_operations(
    degree, dim, dtype, representation, activation, monkeypatch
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
        "composition_implementation": "warp",
    }
    build = api.build_composition_kernel
    requests = []

    def record(plan, *args, **kwargs):
        requests.append(
            (
                plan.composition.degree,
                plan.composition.dim,
                kwargs["range_layout"] is not None,
                kwargs["return_value_range"],
                plan.composition.dtype,
                plan.prepare_matmul,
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
            False,  # The terminal projection consumes only coefficients.
            dtype,
            2 if representation == "midpoint_radius" else 0,
        )
    ]
    separate = jax.jit(taylor_bounds(network, degree, optimize=False, **options))(
        *inputs, trust_region_size=radius
    )
    for got, want in zip(jax.tree.leaves(fused), jax.tree.leaves(separate), strict=True):
        assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


@pytest.mark.parametrize(
    "dtype,degree,dim,nested,representation,batched,shared",
    [
        (jnp.float32, 1, 3, True, "endpoints", True, True),
        (jnp.float64, 2, 3, False, "scalar_radius", True, False),
        (jnp.float32, 2, 3, True, "midpoint_radius", False, True),
        (jnp.float64, 3, 1, True, "midpoint_radius", True, False),
    ],
)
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
            composition_implementation="warp",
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
    """Compare adapter launches with composition embedded in a root kernel."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.mixed_polynomials_arithmetic import restrict_to_line
    from jnp_bounds.polynomial_roots import ray_envelope_roots, solve_3rd_order_bound
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
    from jnp_bounds.warp_kernels import (
        compose_enclosure,
        cubic_bound_function,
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
    inner = MixedIntervalPolynomial(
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

    from jnp_bounds.warp_kernels.composition.nodes import layout

    compose = warp_plan(inner, **options).composition.warp
    types = layout(wd, dim, degree)
    enclosure_t, box_t = types.enclosure, types.box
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
        output, _ = compose(
            enclosure_t(real, top), box_t(lo, hi), interval_t(wd(-wp.inf), wd(wp.inf))
        )
        result_real, result_top = output.fixed, output.remainder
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

    def query(p):
        composed = compose_enclosure(warp_plan(p, **options), p, region)[0]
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
    assert len(calls) == 3


@pytest.mark.parametrize(
    "activation,degree,dim,algorithm,with_bias,with_dot,batched",
    [
        (jax.lax.tanh, 1, 3, "specialized", True, False, False),
        (jax.lax.tanh, 2, 3, "specialized", True, True, False),
        (jax.lax.tanh, 3, 1, "specialized", True, False, False),
        (jax.nn.softplus, 2, 3, "specialized", True, True, False),
        (jax.lax.exp, 2, 3, "specialized", True, True, True),
        (jax.lax.log, 2, 3, "generic", False, True, True),
        (jax.lax.sqrt, 2, 3, "specialized", True, True, False),
        (
            lambda x: jax.lax.pow(x, jnp.float32(1.5)),
            2,
            3,
            "specialized",
            True,
            True,
            True,
        ),
    ],
    ids=["linear", "quadratic", "cubic", "softplus", "exp", "log", "sqrt", "pow"],
)
def test_generalized_activation_graph_fusion(
    activation, degree, dim, algorithm, with_bias, with_dot, batched
):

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
    polynomial = MixedIntervalPolynomial(real, interval, dim=dim)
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
            composition_implementation="warp",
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


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_external_kernel_composes_affine_square(dtype):
    """An external kernel gets both Taylor coefficients and the admitted image."""
    from jnp_bounds.warp_kernels.composition.nodes import layout

    scalar = wp.dtype_from_jax(dtype)
    types = layout(scalar, 1, 2)
    real_t, top_t, region_t = types.real, types.top, types.region
    enclosure_t, box_t, interval_t = types.enclosure, types.box, types.interval
    inner = MixedIntervalPolynomial(jnp.ones(2, dtype), ia.from_point(jnp.zeros(1, dtype)), dim=1)
    compose = warp_plan(
        inner, primitive="ipow", algorithm="specialized", params=(("exponent", 2),)
    ).composition.warp

    @wp.kernel(enable_backward=False, module="unique")
    def embedded(centers: wp.array(dtype=scalar), out: wp.array2d(dtype=scalar)):
        i = wp.tid()
        c = centers[i]
        poly, image = compose(
            enclosure_t(real_t(c, scalar(1)), top_t(scalar(0), scalar(0))),
            box_t(region_t(scalar(-0.25)), region_t(scalar(0.5))),
            interval_t(c, c + scalar(0.25)),
        )
        for k in range(2):
            out[i, k] = poly.fixed[k]
            out[i, 2 + k] = poly.remainder[k]
            out[i, 4 + k] = image[k]

    centers = np.asarray([1, 2], dtype)
    out = wp.empty((len(centers), 6), dtype=scalar, device="cuda:0")
    wp.launch(
        embedded, len(centers), inputs=[wp.array(centers, device="cuda:0"), out], device="cuda:0"
    )
    value, slope, lo, hi, image_lo, image_hi = out.numpy().T
    np.testing.assert_array_equal(value, centers**2)
    np.testing.assert_array_equal(slope, 2 * centers)
    assert np.all(lo <= 1) and np.all(hi >= 1)
    assert np.all((centers - 0.25) ** 2 < image_lo) and np.all(image_lo <= value)
    assert np.all((centers + 0.25) ** 2 <= image_hi) and np.all(image_hi < (centers + 0.5) ** 2)


@pytest.mark.parametrize(
    "dtype,degree,dim,representation",
    [(jnp.float32, 1, 3, "endpoints"), (jnp.float64, 3, 1, "midpoint_radius")],
)
def test_softplus_odd_warp_batched_layout(dtype, degree, dim, representation, monkeypatch):
    """Independent query boxes, affine normalization, grlex and feature stride."""
    from jnp_bounds.autobounds import taylor_bounds
    from jnp_bounds.warp_kernels import api as kernels

    calls = []
    original = kernels.compose_enclosure

    def observe(plan, inner, region, **kwargs):
        calls.append((kwargs.get("batched"), inner.real_coeffs.shape[1:], region.shape))
        return original(plan, inner, region, **kwargs)

    monkeypatch.setattr(kernels, "compose_enclosure", observe)
    w = jnp.asarray(np.linspace(-1.1, 1.3, dim * 4).reshape(dim, 4), dtype)
    bias = jnp.asarray([-0.2, 0.3, -0.4, 0.5], dtype)

    def forward(x):
        return jax.nn.softplus(jax.nn.softplus(jnp.dot(x, w, precision="highest") + bias))

    build = taylor_bounds(
        forward,
        degree,
        batched=True,
        composition_algorithm="specialized",
        composition_implementation="warp",
        interval_representation=representation,
    )
    centers = jnp.asarray(np.linspace(-0.7, 0.9, 3 * dim).reshape(3, dim), dtype)
    widths = jnp.asarray([[0.1], [0.3], [0.5]], dtype)
    bound = jax.jit(lambda c, widths: build(c, trust_region_size=widths))(centers, widths)
    polynomial = bound.polynomial_enclosure
    if degree == 3:
        second = jax.jit(jax.vmap(jax.jacfwd(jax.jacfwd(forward))))(centers)[..., 0, 0]
        np.testing.assert_allclose(
            polynomial.real_coeffs[2], second / 2, rtol=2 * np.finfo(dtype).eps
        )
    assert polynomial.real_coeffs.shape == (degree, 3, 4)
    assert polynomial.num_interval_coeffs == (dim if degree == 1 else 1)
    assert polynomial.dtype == dtype
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    evaluate = jax.jit(lambda b, x: b(x))
    reference = jax.jit(forward)
    for t in np.linspace(-0.5, 0.5, 11):
        signs = jnp.asarray((-1.0) ** np.arange(dim), dtype)
        points = centers + dtype(t) * widths * signs
        lo, hi = ia.endpoints(evaluate(bound, points))
        check.observe(
            np.asarray(lo),
            np.asarray(hi),
            np.asarray(reference(points)),
            msg=f"warp {dtype} d={degree} dim={dim} {representation} t={t}",
        )
    # Outer vmap stacks complete FFI launches while preserving region_features.
    stacked = jax.jit(jax.vmap(lambda c: build(c, trust_region_size=widths)))(
        jnp.stack((centers, centers))
    )
    np.testing.assert_array_equal(
        stacked.polynomial_enclosure.real_coeffs[0], polynomial.real_coeffs
    )
    assert calls and all(call == (True, (3, 4), (3, dim)) for call in calls)
    check.finish()


def _winning_formula_cases(*cases):
    return [
        pytest.param(dtype, *case.values, id=f"{case.id}-{dtype.__name__}")
        for case in cases
        for dtype in (jnp.float32, jnp.float64)
        if dtype == jnp.float64 or not case.id.startswith("softplus_scalar-")
    ]


@pytest.mark.parametrize(
    "dtype,primitive,params,winner,real,lower,upper,left,right,admitted",
    _winning_formula_cases(
        pytest.param(
            "log",
            (),
            0,
            (0.79246, 1.419519),
            (1.264087,),
            (2.488949,),
            (-0.019343,),
            (1.109253,),
            (-1.625349, 4.393119),
            id="log-base",
        ),
        pytest.param(
            "log",
            (),
            1,
            (3.460364, 1.376551),
            (0.388131,),
            (1.730295,),
            (-0.397124,),
            (0.707672,),
            (2.57518, 3.918547),
            id="log-centered",
        ),
        pytest.param(
            "softplus",
            (),
            0,
            (-5.159137, 1.419519),
            (1.264087,),
            (2.488949,),
            (-0.019343,),
            (1.109253,),
            (-7.576946, -1.558478),
            id="softplus_scalar-base",
        ),
        pytest.param(
            "softplus",
            (),
            1,
            (-0.464693, 0.924019),
            (-1.593632,),
            (-1.007584,),
            (-0.020786,),
            (0.742149,),
            (-1.950055, 1.858766),
            id="softplus_scalar-softplus_scalar",
        ),
        pytest.param(
            "softplus",
            (),
            0,
            (-5.159137, 1.419519, 2.814776),
            (-0.110779, -2.858932, 0.850747),
            (1.010226, -1.080788, 2.241206),
            (-0.664121, -0.125902),
            (0.687065, 0.158441),
            (-7.765512, -4.159325),
            id="softplus_convex-base",
        ),
        pytest.param(
            "softplus",
            (),
            1,
            (5.78611, 1.376551, 1.58882),
            (0.549556, -0.767375, 0.012661),
            (0.819103, -0.735052, 0.488448),
            (-0.852711, -0.836154),
            (0.78787, 0.672103),
            (4.689275, 6.342236),
            id="softplus_convex-softplus_convex",
        ),
        pytest.param(
            "pow",
            (("exponent", -1.0), ("native", "pow")),
            0,
            (2.261747, -2.092055),
            (0.091776,),
            (1.06297,),
            (-0.710815,),
            (0.933015,),
            (1.503037, 4.629725),
            id="reciprocal-base",
        ),
        pytest.param(
            "pow",
            (("exponent", -1.0), ("native", "pow")),
            1,
            (0.79246, 1.419519),
            (1.264087,),
            (2.488949,),
            (-0.019343,),
            (1.109253,),
            (-1.625349, 4.393119),
            id="reciprocal-reciprocal_extrema",
        ),
        pytest.param(
            "pow",
            (("exponent", 0.5), ("native", "pow")),
            0,
            (3.062139, 0.663384, -0.741726),
            (-0.366165, 0.272372, -1.302001),
            (1.211281, 1.922382, -0.621789),
            (-0.780587, -0.533515),
            (0.57519, 0.413052),
            (1.659222, 3.55357),
            id="pow-base",
        ),
        pytest.param(
            "pow",
            (("exponent", 0.5), ("native", "pow")),
            1,
            (3.163655, -0.869281, -2.34569),
            (1.103565, 1.074788, -0.877324),
            (1.727869, 2.479457, 0.303716),
            (-0.333887, -0.705447),
            (0.12203, 0.320809),
            (1.473016, 5.579135),
            id="pow-inverse_map",
        ),
        pytest.param(
            "pow",
            (("exponent", 0.5), ("native", "pow")),
            2,
            (1.117946, -2.733138, 2.721024),
            (0.25631, 0.106127, 1.279168),
            (1.926737, 0.93674, 2.663499),
            (-0.224387, -0.762615),
            (1.001548, 0.068281),
            (0.021302, 4.40264),
            id="pow-endpoint_curvature",
        ),
    ),
)
def test_winning_composition_formula(
    dtype, primitive, params, winner, real, lower, upper, left, right, admitted, monkeypatch
):
    from jnp_bounds.jax_enclosures.composition import nodes
    from jnp_bounds.warp_kernels import compose_enclosure
    from tests._helpers import assert_close

    array = lambda value: jnp.asarray(value, dtype)
    inner = MixedIntervalPolynomial(
        array(real), Interval(array(lower), array(upper)), dim=len(left)
    )
    region = Interval(array(left), array(right))
    supplied = Interval(*map(array, admitted))
    plan = warp_plan(inner, degree=2, primitive=primitive, params=params, algorithm="specialized")
    select = nodes.select

    @jax.jit
    def candidates(poly, box, hint):
        scores = []

        def record(*boxes, region):
            for candidate in boxes:
                lo, hi = ia.endpoints(candidate)
                scores.append(
                    jnp.where(
                        jnp.all(nodes.finite(candidate)), jnp.sum((hi - lo) * region), jnp.inf
                    )
                )
            return select(*boxes, region=region)

        with monkeypatch.context() as patch:
            patch.setattr(nodes, "select", record)
            result = plan.composition.jax(poly, box, hint)
        return result, jnp.stack(scores)

    observed, scores = candidates(inner, region, supplied)
    assert int(jnp.argmin(scores)) == winner
    reference = jax.jit(plan.composition.jax)(inner, region, supplied)
    jax.tree.map(np.testing.assert_array_equal, observed, reference)
    actual, _ = jax.jit(lambda p, x, y: compose_enclosure(plan, p, x, supplied_range=y))(
        inner, region, supplied
    )
    jax.tree.map(
        lambda got, want: assert_close(got, want, n_ulp=32, abs_floor=1), actual, reference[0]
    )


@pytest.mark.parametrize("case", ["maximum", "clipped", "singleton-clip"])
def test_sharp_softplus_float32_scalar_stationary(case):
    import mpmath as mp

    real = jnp.array([0, 1], jnp.float32)
    coefficient = -1 if case == "singleton-clip" else 1
    top = jnp.full((1,), coefficient, real.dtype)
    inner = MixedIntervalPolynomial(real, Interval(top, top), dim=1)
    region = Interval(jnp.array([-1.5], real.dtype), jnp.array([4.0], real.dtype))
    supplied = None
    if case == "clipped":
        supplied = Interval(jnp.float32(-0.5), jnp.float32(1.5))
    elif case == "singleton-clip":
        region = Interval(jnp.array([-1.0], real.dtype), jnp.array([1.0], real.dtype))
        supplied = Interval(jnp.float32(-0.3043478), jnp.float32(0.3043478))
    plan = warp_plan(inner, **SOFTPLUS)
    polynomial, _ = jax.jit(plan.launch)(inner, region, supplied)
    actual_lower, actual_upper = map(np.asarray, ia.endpoints(polynomial.interval_coeffs))

    with mp.workdps(55):
        def remainder(t):
            return (mp.log1p(mp.exp(t + coefficient * t * t)) - mp.log(2) - t / 2) / (t * t)

        # Without clipping, the endpoint branches coincide and have two
        # stationary points. The active upper clip removes the maximum.
        if case == "maximum":
            upper_offset = mp.findroot(
                lambda t: mp.diff(remainder, t), (mp.mpf("2.7"), mp.mpf("2.9"))
            )
        elif case == "clipped":
            upper_offset = (mp.sqrt(7) - 1) / 2
        else:
            # At the active lower clip q(t)=yl, the singleton remains
            # feasible. Direct substitution avoids fragile equality tests.
            upper_offset = (1 - mp.sqrt(1 - 4 * mp.mpf(float(supplied.lower)))) / 2
        reference = np.array([0.5 * coefficient, float(remainder(upper_offset))])
    check = ContainmentCheck(dtype=real.dtype, ulp_tolerance=4)
    check.observe(
        np.broadcast_to(actual_lower, (2,)), np.broadcast_to(actual_upper, (2,)), reference
    )
    check.finish()
    # The retained ratio budget is at most 512 eps before geometry padding.
    # This rejects a bound that passes containment by using a coarser transfer.
    assert 0.0 <= actual_upper[0] - reference[1] <= (
        520 * np.finfo(np.float32).eps * abs(reference[1])
    )


def test_sharp_softplus_float32_scalar_stationary_large_scale():
    real = jnp.array([0, 1e12], jnp.float32)
    lower = jnp.array([2e12], real.dtype)
    upper = jnp.array([3e12], real.dtype)
    inner = MixedIntervalPolynomial(real, Interval(lower, upper), dim=1)
    region = Interval(jnp.array([-2.0], real.dtype), jnp.array([2.0], real.dtype))
    plan = warp_plan(inner, **SOFTPLUS)
    polynomial, _ = jax.jit(plan.launch)(inner, region, None)
    actual_lower, actual_upper = map(np.asarray, ia.endpoints(polynomial.interval_coeffs))
    # The upper root is close to the center on this scale. A universal
    # curvature cap bounds its maximum by g**2/8 + upper.
    peak = float(real[1]) ** 2 / 8
    assert 0 <= actual_lower[0] <= float(lower[0]) / 2
    assert peak + float(upper[0]) / 2 <= actual_upper[0] <= (peak + float(upper[0])) * 1.00001
