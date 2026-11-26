"""Direct shared-math and new-primitive composition tests, with exact dyadic inputs."""

from functools import cache
from itertools import product
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition import nodes
from jnp_bounds.jax_enclosures.composition.parts import parts
from jnp_bounds.primitives import catalog
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.warp_kernels import (
    CompositionHooks,
    WarpEnclosureSpec,
    WarpImplementation,
    compose_enclosure,
    degree_reduction_function,
)
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, enclosure_type
from tests._containment import ContainmentCheck
from tests._helpers import polynomial, warp_plan
from tests._polynomial_references import exact_evaluate
from tests._primitive_references import PRIMITIVES, turning_points

pytestmark = pytest.mark.warp
jax.config.update("jax_enable_x64", True)


@cache
def polynomial_factory(dtype, degree):
    outer_type = enclosure_type(dtype, degree)
    fixed = wp.types.vector(length=degree, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    if degree == 1:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> outer_type:
            return outer_type(fixed(c), interval(dtype(1), dtype(1)))
    elif degree == 2:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> outer_type:
            return outer_type(fixed(c * c, dtype(2) * c), interval(dtype(1), dtype(1)))
    else:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> outer_type:
            return outer_type(
                fixed(c * c * c, dtype(3) * c * c, dtype(3) * c), interval(dtype(1), dtype(1))
            )

    return enclose


def linear_factory(dtype):
    return polynomial_factory(dtype, 1)


def square_factory(dtype):
    return polynomial_factory(dtype, 2)


def cube_factory(dtype):
    return polynomial_factory(dtype, 3)


@cache
def polynomial_fixed(dtype, degree):
    @wp.func
    def fixed(c: dtype):
        if wp.static(degree == 1):
            return c, dtype(1), dtype(0)
        elif wp.static(degree == 2):
            return c * c, dtype(2) * c, dtype(1)
        else:
            return c * c * c, dtype(3) * c * c, dtype(3) * c

    return fixed


@pytest.fixture(scope="module", autouse=True)
def register_test_providers():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(catalog, "_providers", catalog._providers.copy())
        patch.setattr(catalog, "_defaults", catalog._defaults.copy())
        catalog.register(
            catalog.Provider(
                "test_polynomial",
                "test/polynomial",
                warp=lambda: WarpImplementation(
                    enclosures=(
                        WarpEnclosureSpec(1, linear_factory),
                        WarpEnclosureSpec(2, square_factory),
                        WarpEnclosureSpec(3, cube_factory),
                    ),
                    hooks=CompositionHooks(polynomial_fixed),
                ),
            ),
            default=True,
        )
        yield


def evaluate(real, lower, upper, exponents, offset):
    monomials = np.prod(np.asarray(offset)[None] ** np.asarray(exponents), axis=1)
    fixed = len(real)
    base = np.dot(real, monomials[:fixed])
    tail = monomials[fixed:]
    return (
        base + np.sum(np.where(tail >= 0, lower, upper) * tail),
        base + np.sum(np.where(tail >= 0, upper, lower) * tail),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_common_reduction(dtype, dim, degree):
    source_degree = 2 * degree
    source_count = dim_degree_to_coeff_len_cache[dim, source_degree]
    source_fixed = dim_degree_to_coeff_len_cache[dim, source_degree - 1]
    target_fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    target_count = dim_degree_to_coeff_len_cache[dim, degree]
    wd = wp.float32 if dtype == np.float32 else wp.float64
    reduce = degree_reduction_function(wd, dim, source_degree, degree)
    r_t = wp.types.vector(length=source_fixed, dtype=wd)
    a_t = wp.types.vector(length=2 * (source_count - source_fixed), dtype=wd)
    z_t = wp.types.vector(length=dim, dtype=wd)
    out_r = wp.types.vector(length=target_fixed, dtype=wd)
    out_a = wp.types.vector(length=2 * (target_count - target_fixed), dtype=wd)

    @wp.kernel(enable_backward=False, module="unique")
    def embedded(
        rs: wp.array(dtype=r_t),
        tops: wp.array(dtype=a_t),
        lows: wp.array(dtype=z_t),
        highs: wp.array(dtype=z_t),
        result: wp.array(dtype=out_r),
        top_result: wp.array(dtype=out_a),
    ):
        r, a = reduce(rs[0], tops[0], lows[0], highs[0])
        result[0] = r
        top_result[0] = a

    real = ((np.arange(source_fixed) % 5 - 2) / 16).astype(dtype)
    lower = np.full(source_count - source_fixed, -0.125, dtype=dtype)
    upper = np.full_like(lower, 0.25)
    lo, hi = np.full(dim, -0.5, dtype=dtype), np.full(dim, 0.25, dtype=dtype)
    arrays = [
        wp.array(value[None], dtype=kind, device="cuda:0")
        for value, kind in zip(
            (real, np.stack((lower, upper), axis=1).ravel(), lo, hi),
            (r_t, a_t, z_t, z_t),
            strict=True,
        )
    ]
    result, top_result = (
        wp.empty(1, dtype=out_r, device="cuda:0"),
        wp.empty(1, dtype=out_a, device="cuda:0"),
    )
    wp.launch(embedded, dim=1, inputs=arrays, outputs=[result, top_result], device="cuda:0")
    rr, aa = result.numpy()[0], top_result.numpy()[0].reshape(-1, 2)
    np.testing.assert_array_equal(rr, real[:target_fixed])
    assert np.all(aa[:, 0] <= aa[:, 1])
    source_exponents = dim_degree_to_exponents_cache.static[dim, source_degree][0]
    target_exponents = dim_degree_to_exponents_cache.static[dim, degree][0]
    for z in product(*[[-0.5, -0.25, 0.0, 0.125, 0.25]] * dim):
        expected_lo, expected_hi = evaluate(real, lower, upper, source_exponents, z)
        actual_lo, actual_hi = evaluate(rr, aa[:, 0], aa[:, 1], target_exponents, z)
        assert actual_lo <= expected_lo
        assert actual_hi >= expected_hi


def compose_dyadic(primitive, dtype, degree, dim, representation, target=None):
    """Compose a dyadic inner polynomial over [-0.5, 0.25]^dim with the generic algorithm.

    With a target, the inner constant term moves by a multiple of 1/64 so the
    widest inner range at OFFSETS is centered on it; every layout's widest range
    exceeds 1/64, so it contains the target. Returns the inner (real, lower,
    upper), the output (real, lower, upper) and the exponents; asserts the output
    keeps the representation and ordered endpoints.
    """
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    count = dim_degree_to_coeff_len_cache[dim, degree]
    exponents = dim_degree_to_exponents_cache.static[dim, degree][0]
    real = ((np.arange(fixed) % 5 - 2) / 16).astype(dtype)
    lower, upper = (
        np.full(count - fixed, -0.125, dtype=dtype),
        np.full(count - fixed, 0.25, dtype=dtype),
    )
    if target is not None:
        ranges = [evaluate(real, lower, upper, exponents, z) for z in product(*[OFFSETS] * dim)]
        lo, hi = max(ranges, key=lambda r: r[1] - r[0])
        real[0] += dtype(round(64 * (target - (lo + hi) / 2)) / 64)
    inner = MixedIntervalPolynomial(
        jnp.asarray(real[:, None]),
        ia.from_endpoints(
            jnp.asarray(lower[:, None]), jnp.asarray(upper[:, None]), like=representation
        ),
        dim=dim,
    )
    region = ia.from_endpoints(
        jnp.full(dim, -0.5, dtype=dtype), jnp.full(dim, 0.25, dtype=dtype), like=representation
    )
    # Shared-suite references name their catalog primitive and static parameters.
    reference = PRIMITIVES.get(primitive)
    params = () if reference is None else reference.params
    primitive = primitive if reference is None else reference.primitive
    actual = jax.jit(
        lambda p: compose_enclosure(
            warp_plan(
                p,
                degree=degree,
                primitive=primitive,
                algorithm="generic",
                params=params,
            ),
            p,
            region,
        )[0]
    )(inner)
    rr = np.asarray(actual.real_coeffs)[:, 0]
    al, au = (np.asarray(x)[:, 0] for x in ia.endpoints(actual.interval_coeffs))
    assert type(actual.interval_coeffs) is representation
    assert np.all(al <= au)
    return (real, lower, upper), (rr, al, au), exponents


OFFSETS = [-0.5, 0.0, 0.125, 0.25]


@pytest.mark.parametrize(
    "dtype,degree,dim,representation",
    [
        (jnp.float32, 1, 3, Interval),
        (jnp.float64, 2, 2, MidpointRadius),
        (jnp.float32, 3, 2, MidpointRadius),
        (jnp.float64, 3, 3, Interval),
    ],
)
def test_new_primitive_uses_common_composition(dtype, degree, dim, representation):
    inner, output, exponents = compose_dyadic("test_polynomial", dtype, degree, dim, representation)
    for z in product(*[OFFSETS] * dim):
        value_l, value_u = evaluate(*inner, exponents, z)
        output_l, output_u = evaluate(*output, exponents, z)
        # For the polynomial primitive, range of endpoints (and zero for square).
        reference_l, reference_u = value_l**degree, value_u**degree
        if degree == 2:
            reference_l, reference_u = min(reference_l, reference_u), max(reference_l, reference_u)
            if value_l <= 0 <= value_u:
                reference_l = 0.0
        assert output_l <= reference_l
        assert output_u >= reference_u
    assert output[0][0] == inner[0][0] ** degree


@pytest.mark.parametrize(
    "primitive,dtype,degree,dim,representation",
    [
        ("exp", jnp.float32, 1, 1, Interval),
        ("cos", jnp.float64, 2, 2, MidpointRadius),
        ("swish", jnp.float32, 3, 1, Interval),
    ],
)
def test_primitive_uses_generic_composition(primitive, dtype, degree, dim, representation):
    """Every shared-suite primitive with generic composition and known turns of f
    contains its native function on the inner range.

    Inner coefficients are dyadic, so its pointwise range is exact in float64 and
    representable in dtype. Native values at the range endpoints and, for a
    non-monotone f, at its turns inside the range (extrema[0]) bound it; the inner
    polynomial of a non-monotone f is shifted onto its first turn, that of a
    positive-domain reference onto its origin. Output polynomials are evaluated
    exactly in mpmath.
    """
    spec = PRIMITIVES[primitive]
    (real, lower, upper), (rr, al, au), exponents = compose_dyadic(
        primitive,
        dtype,
        degree,
        dim,
        representation,
        float(spec.extrema[0][0]) if not spec.increasing else spec.origin or None,
    )
    native = jax.jit(PRIMITIVES[primitive].native)
    assert rr[0] == np.asarray(native(jnp.asarray(real[0])))
    offsets = list(product(*[OFFSETS] * dim))
    inner_ranges = [evaluate(real, lower, upper, exponents, z) for z in offsets]
    reference = np.asarray(native(jnp.asarray(np.asarray(inner_ranges, dtype=dtype))))
    with mp.workdps(60):
        bounds = [exact_evaluate(rr, al, au, exponents, z) for z in offsets]
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        output_lower, output_upper = (np.array(side, dtype=object) for side in zip(*bounds))
        for end in (0, 1):
            values = np.array([mp.mpf(float(v)) for v in reference[:, end]], dtype=object)
            check.observe(
                output_lower, output_upper, values, msg=f"{primitive} {degree}/{dim}D end {end}"
            )
        if not spec.increasing:
            # Stored turns of f inside each inner range, with that range's offset index.
            turns = [
                (i, stored)
                for i, (lo, hi) in enumerate(inner_ranges)
                for p in turning_points(spec, 0, lo, hi)
                if lo <= (stored := float(np.asarray(float(p), dtype=dtype))) <= hi
            ]
            assert turns, f"{primitive}: no inner range reaches a turn of f"
            index = [i for i, _ in turns]
            values = native(jnp.asarray(np.asarray([p for _, p in turns], dtype=dtype)))
            check.observe(
                output_lower[index],
                output_upper[index],
                np.array([mp.mpf(float(v)) for v in np.asarray(values)], dtype=object),
                msg=f"{primitive} {degree}/{dim}D turns",
            )
        check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_warp_cubic_fixed_matches_jax(dtype, dim):

    from jnp_bounds.warp_kernels.composition import nodes as device

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    wd = wp.dtype_from_jax(dtype)
    real_t = device.layout(wd, dim, 3).real
    native_t = wp.types.vector(length=3, dtype=wd)
    assemble = device.fixed(wd, dim, 3)

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(
        r: wp.array(dtype=real_t), n: wp.array(dtype=native_t), out: wp.array(dtype=real_t)
    ):
        i = wp.tid()
        terms = n[i]
        out[i] = assemble(r[i], terms[0], terms[1], terms[2])

    rng = np.random.default_rng(109)
    real = rng.uniform(-2, 2, (128, real_t._length_)).astype(dtype)
    native = rng.uniform(-2, 2, (128, 3)).astype(dtype)
    with wp.ScopedDevice("cuda:0"):
        output = wp.empty(len(real), dtype=real_t)
        wp.launch(
            evaluate,
            dim=len(real),
            inputs=[wp.array(real, dtype=real_t), wp.array(native, dtype=native_t), output],
        )
        actual = output.numpy()

    @jax.jit
    def fixed(r, n):
        inner = SimpleNamespace(real_coeffs=r, dim=dim)
        return nodes.fixed(n, SimpleNamespace(inner=inner), 3)

    expected = np.asarray(fixed(real.T, native.T)).T
    bits = np.dtype(f"uint{actual.dtype.itemsize * 8}")
    np.testing.assert_array_equal(actual.view(bits), expected.view(bits))


@pytest.mark.parametrize(
    "dtype,dim", [(jnp.float32, 1), pytest.param(jnp.float64, 2, marks=pytest.mark.slow)]
)
def test_gelu_cubic_native_fixed_parity_for_eager_jax(dtype, dim):

    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
    from jnp_bounds.primitives.composition import working_coefficient_layout

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    fixed_count, top_count = working_coefficient_layout(dim, 3)
    rng = np.random.default_rng(20261124)
    centers = [0.75, 1.5, 2.0, 3.0, -0.4, -2.5, 0.2, 6.0]
    real = jnp.asarray(rng.uniform(-1, 1, (fixed_count, len(centers))), dtype)
    real = real.at[0].set(jnp.asarray(centers, dtype))
    top = jnp.full((top_count, len(centers)), 0.02, dtype)
    inner = MixedIntervalPolynomial(real, Interval(-top, top), dim=dim)
    region = Interval(jnp.full(dim, -0.4, dtype), jnp.full(dim, 0.6, dtype))
    results = []
    for backend in ("jax", "warp"):
        arithmetic = TaylorEnclosureArithmetic(
            3, region, composition_algorithm="generic", composition_implementation=backend
        )
        results.append(np.asarray(arithmetic.get_elementwise_fun("gelu")(inner).real_coeffs))
    bits = np.dtype(f"uint{results[0].dtype.itemsize * 8}")
    np.testing.assert_array_equal(results[0].view(bits), results[1].view(bits))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_warp_parts_fixed_and_select_on_dyadic_inputs(dtype, dim):
    from jnp_bounds.warp_kernels.composition import nodes as device

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    wd = wp.dtype_from_jax(dtype)
    types = device.layout(wd, dim, 2)
    real_t, top_t = types.real, types.top
    region_t, interval_t = types.region, types.interval
    prepare = device.parts(wd, dim, 2, supplied_range=True)
    assemble = device.fixed(wd, dim, 2)
    choose = device.select(wd, dim, 2)
    weights = device.extents(wd, dim, 2)

    rng = np.random.default_rng(1024 + dim)
    lanes = 8
    real = rng.integers(-3, 4, size=(lanes, dim + 1)).astype(dtype) / 8
    real[:, 0] = 2
    real[:, 1] = 0.5
    lower = rng.integers(-3, 0, size=(lanes, types.count)).astype(dtype) / 16
    upper = rng.integers(1, 4, size=(lanes, types.count)).astype(dtype) / 16
    zin = np.full((lanes, dim), -0.25, dtype=np.dtype(dtype))
    zout = np.full((lanes, dim), 0.5, dtype=np.dtype(dtype))
    top = np.stack((lower, upper), axis=2).reshape(lanes, 2 * types.count)

    @wp.kernel(module="unique", enable_backward=False)
    def run(
        real: wp.array(dtype=real_t),
        top: wp.array(dtype=top_t),
        lo: wp.array(dtype=region_t),
        hi: wp.array(dtype=region_t),
        v: wp.array(dtype=interval_t),
        u: wp.array(dtype=interval_t),
        fixed: wp.array(dtype=real_t),
        selected: wp.array(dtype=top_t),
    ):
        t = wp.tid()
        p = prepare(real[t], top[t], lo[t], hi[t], interval_t(wd(1), wd(2.125)))
        v[t] = p.V
        u[t] = p.U
        fixed[t] = assemble(p.r, wd(4), wd(2), wd(0))
        candidate = top_t(p.a)
        for k in range(wp.static(types.count)):
            candidate[2 * k] = candidate[2 * k] * wd(0.5)
            candidate[2 * k + 1] = candidate[2 * k + 1] * wd(0.5)
        if t == 0:
            candidate[0] = wd(wp.nan)
        selected[t] = choose(p.a, candidate, weights(p.lo, p.hi))

    inputs = [
        wp.array(value, dtype=kind, device="cuda:0")
        for value, kind in zip(
            (real, top, zin, zout), (real_t, top_t, region_t, region_t), strict=True
        )
    ]
    outputs = [
        wp.empty(lanes, dtype=kind, device="cuda:0")
        for kind in (interval_t, interval_t, real_t, top_t)
    ]
    wp.launch(run, lanes, inputs, outputs, device="cuda:0")
    v, u, fixed, selected = (array.numpy() for array in outputs)
    inner = MixedIntervalPolynomial(
        jnp.asarray(real.T), Interval(jnp.asarray(lower.T), jnp.asarray(upper.T)), dim=dim
    )
    region = Interval(jnp.asarray(zin.T), jnp.asarray(zout.T))
    supplied = Interval(jnp.asarray(1, dtype), jnp.asarray(2.125, dtype))
    jax_parts = parts(inner, region, supplied, degree=2, specialized=True)
    g = real[:, 1:]
    exact_v = np.stack(
        (
            real[:, 0] + np.minimum(g * zin, g * zout).sum(axis=1),
            real[:, 0] + np.maximum(g * zin, g * zout).sum(axis=1),
        )
    )
    for vl, vu in (v.T, ia.endpoints(jax_parts.V)):
        assert np.all(vl <= exact_v[0]) and np.all(exact_v[1] <= vu)
    # Each backend's reduction rounds outward. The dyadic products and
    # additions need at most one endpoint step per elementary operation.
    np.testing.assert_array_max_ulp(v.T, ia.endpoints(jax_parts.V), maxulp=2 * dim)
    np.testing.assert_array_max_ulp(u.T, ia.endpoints(jax_parts.U), maxulp=4 * dim)
    native = jnp.stack((jnp.full(lanes, 4, dtype), jnp.full(lanes, 2, dtype)))
    np.testing.assert_array_equal(fixed.T, nodes.fixed(native, jax_parts, 2))
    candidate = Interval(
        (inner.interval_coeffs.lower / 2).at[0, 0].set(jnp.nan), inner.interval_coeffs.upper / 2
    )
    chosen = nodes.select(inner.interval_coeffs, candidate, region=jax_parts.weights)
    np.testing.assert_array_equal(selected[:, ::2].T, chosen.lower)
    np.testing.assert_array_equal(selected[:, 1::2].T, chosen.upper)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_warp_select_power_of_two_scaling_near_tie(dtype):

    from jnp_bounds.warp_kernels.composition import nodes as device

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    wd = wp.dtype_from_jax(dtype)
    types = device.layout(wd, 2, 2)
    top, region = types.top, types.region
    weights = device.extents(wd, 2, 2)
    select = device.select(wd, 2, 2)
    z = Interval(jnp.zeros(2, dtype), jnp.array([0.75, 0.5], dtype))
    inner = jax.tree.map(lambda a: a.astype(dtype), polynomial([1, 1, 1], [0] * 3, [1] * 3, 2))
    expected_weights = parts(inner, z, None, degree=2, specialized=True).weights
    first = int(jnp.argmin(expected_weights))
    last = int(jnp.argmax(expected_weights))
    base = jnp.zeros(3, dtype).at[last].set(1)
    tied = jnp.zeros(3, dtype).at[first].set(expected_weights[last] / expected_weights[first])
    narrower = tied.at[first].set(jnp.nextafter(tied[first], dtype(0)))

    @wp.kernel(module="unique", enable_backward=False)
    def run(a: top, b: top, c: top, hi: region, out: wp.array(dtype=top)):
        w = weights(region(), hi)
        out[0] = select(a, b, w)
        out[1] = select(a, c, w)

    with wp.ScopedDevice("cuda:0"):
        result = wp.empty(2, dtype=top)
        boxes = [top(*np.stack((np.zeros(3), x), axis=1).ravel()) for x in (base, tied, narrower)]
        wp.launch(run, 1, inputs=[*boxes, region(0.75, 0.5), result])
        actual = result.numpy()[:, 1::2]
    expected = [
        nodes.select(
            Interval(jnp.zeros(3, dtype), base),
            Interval(jnp.zeros(3, dtype), x),
            region=expected_weights,
        ).upper
        for x in (tied, narrower)
    ]
    np.testing.assert_array_equal(expected, (base, narrower))
    np.testing.assert_array_equal(actual, expected)
