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
        network, 2, precision_mode="fp32" if dtype == jnp.float32 else "fp64", **options,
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
    eligible = consumer not in (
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
        contraction = args[0].contraction
        sizes.append(contraction.size if contraction is not None else 0)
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
        (2, 1, jnp.float32, "endpoints", jax.nn.softplus),
        (2, 2, jnp.float32, "midpoint_radius", jnp.exp),
        (3, 1, jnp.float32, "midpoint_radius", jax.nn.softplus),
        (3, 2, jnp.float64, "midpoint_radius", jax.nn.softplus),
        (3, 3, jnp.float32, "endpoints", jax.nn.softplus),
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
                plan.contraction.size if plan.contraction is not None else 0,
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
            2,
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
        prepared = prepare_parameters(current, interval_representation=representation)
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
    supplied = ia.from_endpoints(center - dtype(0.11), center + dtype(0.11), like=box)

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
            Value(constant_intermediate_enclosure(w, dim=dim, like=box), point_weights=ia.get_interval_backend(type(box)).prepare_point(w)),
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


@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize("clipped", [False, True])
def test_exp_sharp_quadratic_extrema(reflected, clipped):
    import mpmath as mp

    # q(s)=2s-s²/2 attains the analytic minimum of R at s=4.
    # The upper clip splits the feasible offsets and removes the maximum.
    g = -2 if reflected else 2
    real = jnp.array([0, g], jnp.float32)
    inner = MixedIntervalPolynomial(real, ia.from_point(jnp.array([-0.5], real.dtype)), dim=1)
    lo, hi = (-5, 1) if reflected else (-1, 5)
    box = Interval(jnp.array([lo], real.dtype), jnp.array([hi], real.dtype))
    supplied = Interval(jnp.float32(-3), jnp.float32(0.5)) if clipped else None
    plan = warp_plan(inner, primitive="exp", algorithm="specialized")
    out, _ = jax.jit(plan.launch)(inner, box, supplied)
    low, high = map(float, (ia.lower(out.interval_coeffs)[0], ia.upper(out.interval_coeffs)[0]))
    with mp.workdps(55):
        def quotient(s):
            return (mp.expm1(s * (2 - s / 2)) - 2 * s) / (s * s)

        peak = 2 - mp.sqrt(3) if clipped else mp.findroot(lambda s: mp.diff(quotient, s), (0.4, 0.6))
        reference = quotient(peak)
        assert low == -0.5
        assert abs(high - reference) <= 4 * np.spacing(np.float32(reference))
        check = ContainmentCheck(dtype=real.dtype, ulp_tolerance=4)
        check.observe([low], [high], [reference])
        check.finish()


@pytest.mark.parametrize("name,c,g,a,lo,hi,seed", [
    ("exp", -5.522028, -3.6434722, -1.1691966, -1.0174068, 0.75873184, -0.77),
    ("sigmoid", -3.368826, 3.7883818, -0.9135404, -0.07628169, 0.77819043, 0.66),
    ("tanh", -4.973702, -2.724331, -1.6475239, -0.83123726, 0.9031069, -0.29),
])
def test_sharp_fp32_stationary_tail(name, c, g, a, lo, hi, seed):
    import mpmath as mp

    # These interior maxima exposed inward rounding in the stationary value.
    real = jnp.array([c, g], jnp.float32)
    top = jnp.array([a], real.dtype)
    inner = MixedIntervalPolynomial(real, ia.from_point(top), dim=1)
    box = Interval(jnp.array([lo], real.dtype), jnp.array([hi], real.dtype))
    plan = warp_plan(inner, primitive=name, algorithm="specialized")
    out, _ = jax.jit(plan.launch)(inner, box, None)
    with mp.workdps(65):
        c, g, a = (mp.mpf(float(x)) for x in (*real, top[0]))
        f = {"exp": mp.exp, "sigmoid": mp.sigmoid, "tanh": mp.tanh}[name]
        slope = g * mp.diff(f, c)

        def quotient(t):
            return (f(c + t * (g + a * t)) - f(c) - slope * t) / t**2

        t = mp.findroot(lambda x: mp.diff(quotient, x), seed)
        assert lo < t < hi and mp.diff(quotient, t, 2) < 0
        check = ContainmentCheck(dtype=real.dtype, ulp_tolerance=4)
        check.observe(*ia.endpoints(out.interval_coeffs), [quotient(t)])
        check.finish()


@pytest.mark.parametrize("primitive,scale", [("sigmoid", 1), ("tanh", 2)])
@pytest.mark.parametrize("paired", [False, True])
def test_sharp_sigmoid_family_directed_roots(primitive, scale, paired):
    import mpmath as mp

    # The affine case has a minimum and a maximum on opposite sides
    # of y=-c. The quadratic case exposes the left-arm pair's maximum.
    c, g, a, lo, hi = (1, 3.35, 1, -2.2, 0) if paired else (-1, 1, 0, -12, 16)
    real = jnp.array([c / scale, g / scale], jnp.float32)
    inner = MixedIntervalPolynomial(real, ia.from_point(jnp.array([a / scale], real.dtype)), dim=1)
    box = Interval(jnp.array([lo], real.dtype), jnp.array([hi], real.dtype))
    plan = warp_plan(inner, primitive=primitive, algorithm="specialized")
    out, _ = jax.jit(plan.launch)(inner, box, None)
    low, high = map(float, (ia.lower(out.interval_coeffs)[0], ia.upper(out.interval_coeffs)[0]))
    with mp.workdps(55):
        slope = mp.diff(mp.sigmoid, c)
        g = scale * mp.mpf(float(real[1]))

        def quotient(t):
            return (mp.sigmoid(c + t * (g + a * t)) - mp.sigmoid(c) - slope * g * t) / t**2

        def extremum(bracket):
            return quotient(mp.findroot(lambda s: mp.diff(quotient, s), bracket))

        minimum = slope * a + mp.diff(mp.sigmoid, c, 2) * g**2 / 2 if paired else extremum((7, 8))
        maximum = extremum((-2.1, -2.0) if paired else (-0.7, -0.6))
        minimum, maximum = scale * minimum, scale * maximum
        for got, ref in ((low, minimum), (high, maximum)):
            assert abs(got - ref) <= 4 * abs(np.spacing(np.float32(ref)))
        check = ContainmentCheck(dtype=real.dtype, ulp_tolerance=4)
        check.observe([low, low], [high, high], [minimum, maximum])
        check.finish()


@pytest.mark.parametrize("primitive,scale", [("sigmoid", 1), ("tanh", 2)])
def test_sharp_sigmoid_clipped_even_quadratic(primitive, scale):
    import mpmath as mp

    # In sigmoid coordinates y=-2+t². The maximum secant from -2 is
    # tangent at an interior y. Reflecting the argument makes it a minimum.
    sign = np.array([1, 1, -1, -1], dtype=np.float32)
    g = np.array([0.0, -0.0, 0.0, -0.0], dtype=np.float32)
    real = jnp.asarray(np.stack((-2 * sign / scale, g)))
    a = jnp.asarray(sign[None, :] / scale)
    inner = MixedIntervalPolynomial(real, ia.from_point(a), dim=1)
    box = Interval(jnp.array([-1.0], real.dtype), jnp.array([3.0], real.dtype))
    end = jnp.asarray(3 * sign / scale)
    supplied = Interval(jnp.minimum(real[0], end), jnp.maximum(real[0], end))
    plan = warp_plan(inner, primitive=primitive, algorithm="specialized")
    out, _ = jax.jit(plan.launch)(inner, box, supplied)
    low, high = map(np.asarray, ia.endpoints(out.interval_coeffs))
    with mp.workdps(55):
        def secant(y):
            return (mp.sigmoid(y) - mp.sigmoid(-2)) / (y + 2)

        y = mp.findroot(lambda x: mp.diff(mp.sigmoid, x) - secant(x), (0, 2))
        peak = scale * secant(y)
        got = np.where(sign > 0, high[0], -low[0])
        assert all(abs(float(v) - peak) <= 4 * abs(np.spacing(np.float32(peak))) for v in got)
        check = ContainmentCheck(dtype=real.dtype, ulp_tolerance=4)
        check.observe(low, high, np.asarray([[int(s) * peak for s in sign]], dtype=object))
        check.finish()


@pytest.mark.parametrize("primitive,offset", [("sigmoid", 0.0625), ("tanh", 0.5)])
def test_sharp_sigmoid_clip_at_rounded_vertex(primitive, offset):
    import mpmath as mp

    # The lower level is 5.53e-8 above the exact vertex on the stored
    # FP32 inputs. Its rounded discriminant is negative. The near arm
    # still contains the witness and must contribute to the coefficient.
    real = jnp.array([3.4642243, -4.303601], jnp.float32)
    a = jnp.array([2.5413582], real.dtype)
    inner = MixedIntervalPolynomial(real, ia.from_point(a), dim=1)
    box = Interval(jnp.array([-0.07658819], real.dtype), jnp.array([2.5994759], real.dtype))
    supplied = Interval(jnp.float32(1.6422676), jnp.float32(3.5299191))
    plan = warp_plan(inner, primitive=primitive, algorithm="specialized")
    out, _ = jax.jit(plan.launch)(inner, box, supplied)
    with mp.workdps(55):
        c, g = (mp.mpf(float(x)) for x in real)
        t = mp.mpf(offset)
        y = c + t * (g + t * float(a[0]))
        assert float(supplied.lower) <= y <= float(supplied.upper)
        f = mp.sigmoid if primitive == "sigmoid" else mp.tanh
        witness = (f(y) - f(c) - t * g * mp.diff(f, c)) / t**2
        check = ContainmentCheck(dtype=real.dtype, ulp_tolerance=4)
        check.observe(*ia.endpoints(out.interval_coeffs), [witness])
        check.finish()


@pytest.mark.parametrize("direction", [-1, 1])
def test_log_stationary_point_on_disconnected_clipped_arm(direction):
    # y=1+5t+2t² leaves the positive domain and reenters it on the far arm.
    # log(y) <= y-1 gives R(t) <= 2, attained at t=-5/2 where y=1. Reflection swaps the two arms.
    inner = MixedIntervalPolynomial(
        jnp.array([1.0, direction * 5.0], jnp.float32), ia.from_point(jnp.array([2.0], jnp.float32)), dim=1
    )
    lo, hi = sorted((direction * -3.0, direction * 0.125))
    box = Interval(jnp.array([lo], jnp.float32), jnp.array([hi], jnp.float32))
    supplied = Interval(jnp.float32(0.125), jnp.float32(2))
    plan = warp_plan(inner, primitive="log", algorithm="specialized")
    result, _ = jax.jit(plan.launch)(inner, box, supplied)
    upper = float(ia.upper(result.interval_coeffs)[0])
    assert 2.0 <= upper <= 2.0 + 4 * np.spacing(np.float32(2))


def test_log_derivative_cuts_bracket_fp32_roots():
    from mpmath import mp

    from jnp_bounds.warp_kernels.primitives.log.stationary import _derivative_cuts_f32

    cuts = _derivative_cuts_f32()

    @wp.kernel(enable_backward=False, module="unique")
    def bracket(rows: wp.array(dtype=wp.vec3f), out: wp.array(dtype=wp.vec4f)):
        i = wp.tid()
        c, g, a = rows[i][0], rows[i][1], rows[i][2]
        out[i] = cuts(c, g, a)

    # For c=a=1 the two cuts coalesce at |g|=2. For c=g=3 and a=1
    # one root is at the center, where the direct quadratic formula cancels.
    def near(x, y):
        return np.nextafter(np.float32(x), np.float32(y))

    rows = np.array([
        [1, 2, 1], [1, -2, 1], [1, near(2, 1), 1], [1, near(2, 3), 1],
        [3, 3, 1], [3, near(3, 2), 1], [3, -near(3, 4), 1], [1, -1, -1],
    ], dtype=np.float32)
    out = wp.empty(len(rows), dtype=wp.vec4f, device="cuda:0")
    wp.launch(bracket, len(rows), [wp.array(rows, dtype=wp.vec3f, device="cuda:0"), out], device="cuda:0")

    with mp.workdps(80):
        for row, bounds in zip(rows, out.numpy(), strict=True):
            c, g, a = (mp.mpf(float(x)) for x in row)
            # N'/t² has the sign of g*h² - 4ac*h + acg, h = g + a*t.
            disc = (2 * a * c) ** 2 - a * c * g**2
            if disc < 0:
                assert np.isposinf(bounds).all()
                continue
            roots = sorted(((2 * a * c + sign * mp.sqrt(disc)) / g - g) / a for sign in (-1, 1))
            for root, (lo, hi) in zip(roots, bounds.reshape(2, 2), strict=True):
                assert float(lo) <= root <= float(hi)
                assert np.isfinite(hi) and near(near(lo, np.inf), np.inf) >= hi


def test_log_derivative_cut_brackets():
    from mpmath import mp

    from jnp_bounds.warp_kernels.primitives.log.stationary import _derivative_cuts_f32

    cuts = _derivative_cuts_f32()

    @wp.kernel(enable_backward=False, module="unique")
    def collect(params: wp.array(dtype=wp.vec3f), brackets: wp.array(dtype=wp.vec4f)):
        i = wp.tid()
        p = params[i]
        brackets[i] = cuts(p[0], p[1], p[2])

    # Sweep through the double root, the root at zero, opposite signs of
    # ag, and exponents where products underflow or overflow in binary32.
    params = []
    for c, a in [(1, 1), (3, 1), (1.1, 1.1), (1, -1)]:
        for exponent in (-90, -30, 0, 30, 90):
            for slope in (2, 3):
                g = np.float32(slope * abs(a))
                for v in (np.nextafter(g, -np.inf), g, np.nextafter(g, np.inf)):
                    for sign in (-1, 1):
                        params.append(np.ldexp([c, sign * v, a], exponent))
    # Unequal exponents change both the discriminant scale and the root
    # scale. Include a cancellation case with nonzero FMA product tails.
    params.extend([
        [51.224693, 378.86658, 934.0539],
        [12000002, 12000001, 4000000],  # g² - 3ac = 1
        [4006003, 8008003, 4002001],  # 4ac - g² = 3
        [12000002, 12000001, 3000000],  # 4ac - g² = -1
        [2.0**100, 2.0, 2.0**-100], [2.0**-100, -2.0, 2.0**100],
        [2.0**90, 1.0, 1.0], [1.0, 2.0**60, -1.0], [1.0, 2.0**60, 1.0],
    ])
    params = np.array(params, np.float32)
    result = wp.empty(len(params), dtype=wp.vec4f, device="cuda:0")
    wp.launch(
        collect, len(params), inputs=[wp.array(params, dtype=wp.vec3f, device="cuda:0"), result],
        device="cuda:0",
    )
    with mp.workprec(200):
        for row, bounds in zip(params, result.numpy(), strict=True):
            c, g, a = (mp.mpf(float(x)) for x in row)
            ac, gg = a * c, g * g
            disc = ac * (4 * ac - gg)
            if disc < 0:
                assert np.isposinf(bounds).all(), row
            else:
                b = gg - 2 * ac
                q = -b - (mp.sqrt(disc) if b >= 0 else -mp.sqrt(disc))
                roots = sorted((q / (a * g), (gg - 3 * ac) * g / (a * q)))
                for root, (lo, hi) in zip(roots, bounds.reshape(2, 2), strict=True):
                    assert float(lo) <= root <= float(hi), (row, root, lo, hi)
                    neighbor = np.nextafter(lo, np.float32(np.inf))
                    assert np.nextafter(neighbor, np.float32(np.inf)) >= hi, (row, root, lo, hi)


@pytest.mark.parametrize("at_center", [False, True])
def test_log_stationary_near_degenerate_roots(at_center):
    from mpmath import mp

    # At (c,g,a)=(1,2,1) two roots of N' coalesce at the log singularity.
    # At (3,3,1) one root reaches the center, where R has its minimum.
    c, base = (3, 3) if at_center else (1, 2)
    g = np.array([base], dtype=np.float32)
    g = np.concatenate((np.nextafter(g, -np.inf), g, np.nextafter(g, np.inf)))
    real = jnp.asarray(np.stack((np.full_like(g, c), g)))
    inner = MixedIntervalPolynomial(real, ia.from_point(jnp.ones_like(real[:1])), dim=1)
    lo, hi = (-0.25, 0.25) if at_center else (-2.5, 0.25)
    box = Interval(jnp.array([lo], real.dtype), jnp.array([hi], real.dtype))
    supplied = None if at_center else Interval(jnp.float32(0.125), jnp.float32(4))
    plan = warp_plan(inner, primitive="log", algorithm="specialized")
    out, _ = jax.jit(plan.launch)(inner, box, supplied)
    low, high = map(np.asarray, ia.endpoints(out.interval_coeffs))
    with mp.workdps(65):
        check = ContainmentCheck(dtype=real.dtype, ulp_tolerance=4)
        for slope, lower, upper in zip(g, low[0], high[0], strict=True):
            m = mp.mpf(float(slope))

            def quotient(t):
                if t == 0:
                    return 1 / mp.mpf(c) - (m / c)**2 / 2
                return (mp.log1p(t * (m + t) / c) - t * m / c) / t**2

            if at_center:
                t = 0 if slope == base else mp.findroot(lambda x: mp.diff(quotient, x), (-0.01, 0.01))
                minimum, maximum = quotient(t), max(quotient(lo), quotient(hi))
            else:
                # The near preimage of the lower clip sets the minimum.
                # On the far arm y=c at t=-m, attaining log(y/c) <= y/c-1.
                t = (-m + mp.sqrt(m * m + 4 * (mp.mpf("0.125") - c))) / 2
                minimum, maximum = quotient(t), quotient(-m)
            got, ref = (lower, minimum) if at_center else (upper, maximum)
            assert abs(float(got) - ref) <= 4 * abs(np.spacing(np.float32(ref)))
            check.observe([lower, lower], [upper, upper], [minimum, maximum])
        check.finish()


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


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("case", ["maximum", "small-argument", "clipped", "singleton-clip"])
def test_sharp_softplus_scalar_stationary(case, dtype):
    import mpmath as mp

    real = jnp.array([0, 1], dtype)
    coefficient = -1 if case == "singleton-clip" else 1
    if case == "small-argument":
        coefficient = 2**-12
    top = jnp.full((1,), coefficient, real.dtype)
    inner = MixedIntervalPolynomial(real, Interval(top, top), dim=1)
    region = Interval(jnp.array([-1.5], real.dtype), jnp.array([4.0], real.dtype))
    supplied = None
    if case == "small-argument":
        region = Interval(jnp.array([-0.5], dtype), jnp.array([0.5], dtype))
    elif case == "clipped":
        supplied = Interval(dtype(-0.5), dtype(1.5))
    elif case == "singleton-clip":
        region = Interval(jnp.array([-1.0], real.dtype), jnp.array([1.0], real.dtype))
        supplied = Interval(dtype(-0.3043478), dtype(0.3043478))
    plan = warp_plan(inner, **SOFTPLUS)
    polynomial, _ = jax.jit(plan.launch)(inner, region, supplied)
    actual_lower, actual_upper = map(np.asarray, ia.endpoints(polynomial.interval_coeffs))

    with mp.workdps(55):
        def remainder(t):
            return (mp.log1p(mp.exp(t + coefficient * t * t)) - mp.log(2) - t / 2) / (t * t)

        # Without clipping, the endpoint branches coincide and have two
        # stationary points. The active upper clip removes the maximum.
        lower = 0.5 * coefficient
        if case == "maximum":
            upper_offset = mp.findroot(
                lambda t: mp.diff(remainder, t), (mp.mpf("2.7"), mp.mpf("2.9"))
            )
        elif case == "small-argument":
            # The maximum lies inside the sign series and the minimum
            # over this box is its left endpoint.
            lower = float(remainder(mp.mpf("-0.5")))
            upper_offset = mp.findroot(
                lambda t: mp.diff(remainder, t), (mp.mpf("0.001"), mp.mpf("0.003"))
            )
        elif case == "clipped":
            upper_offset = (mp.sqrt(7) - 1) / 2
        else:
            # At the active lower clip q(t)=yl, the singleton remains
            # feasible. Direct substitution avoids fragile equality tests.
            upper_offset = (1 - mp.sqrt(1 - 4 * mp.mpf(float(supplied.lower)))) / 2
        reference = np.array([lower, float(remainder(upper_offset))])
    check = ContainmentCheck(dtype=real.dtype, ulp_tolerance=4)
    check.observe(
        np.broadcast_to(actual_lower, (2,)), np.broadcast_to(actual_upper, (2,)), reference
    )
    check.finish()
    # Reject a coarser transfer while allowing for the stationary bracket.
    assert actual_upper[0] - reference[1] <= 520 * np.finfo(dtype).eps * abs(reference[1])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_sharp_softplus_scalar_stationary_large_scale(dtype):
    real = jnp.array([0, 1e12], dtype)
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
