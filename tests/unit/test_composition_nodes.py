"""Composition mathematics and backend parity tests."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.jax_enclosures.composition import nodes
from jnp_bounds.jax_enclosures.composition.parts import parts
from jnp_bounds.primitives import catalog, dispatch
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial, ScalarRadius
from tests._containment import ContainmentCheck
from tests._helpers import assert_close


@pytest.fixture(autouse=True)
def enable_x64():
    with jax.enable_x64():
        yield


def polynomial(real, lower, upper, dim):
    return MixedIntervalPolynomial.create(
        jnp.asarray(real, jnp.float64),
        Interval(jnp.asarray(lower, jnp.float64), jnp.asarray(upper, jnp.float64)),
        dim=dim,
    )


def test_parts_applies_supplied_range_once_and_reuses_extents(monkeypatch):
    inner = polynomial([3, 5, 2], [8, 1, -1], [8, 2, 0], 2)
    region = Interval(jnp.array([-1.0, -0.5]), jnp.array([0.75, 0.25]))
    supplied = Interval(jnp.array(2.0), jnp.array(6.0))
    natural = parts(inner, region, None, degree=2, specialized=True)
    intersections = []
    intersect = ia.intersect

    def count(left, right):
        intersections.append((left, right))
        return intersect(left, right)

    monkeypatch.setattr(ia, "intersect", count)
    prepared = parts(inner, region, supplied, degree=2, specialized=True)
    assert len(intersections) == 1
    np.testing.assert_array_equal(ia.endpoints(prepared.V), ia.endpoints(natural.V))
    np.testing.assert_array_equal(ia.endpoints(prepared.a), ia.endpoints(natural.a))
    np.testing.assert_array_equal(
        ia.endpoints(prepared.U), ia.endpoints(intersect(natural.U, supplied))
    )
    np.testing.assert_array_equal(prepared.weights, [0.0625, 0.125, 0.25])


@pytest.mark.parametrize(
    "degree,stored,expected_fixed,expected_top",
    [
        (2, [3], [3, 0], [0]),
        (2, [3, 5], [3, 5], [0]),
        (2, [3, 5, 8], [3, 5], [8]),
        (3, [3, 5], [3, 5, 0], [0]),
        (3, [3, 5, 8, 13], [3, 5, 8], [13]),
    ],
)
def test_parts_normalizes_fixed_rows_without_changing_stored_plan_key(
    degree, stored, expected_fixed, expected_top
):
    inner = polynomial(stored, [], [], 1)
    region = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    plan = dispatch.plan("softplus", inner, dispatch.Selection(degree, 1, "specialized"))
    assert plan.stored == (len(stored), 0)
    prepared = parts(inner, region, None, degree=degree, specialized=True)
    np.testing.assert_array_equal(prepared.inner.real_coeffs, expected_fixed)
    np.testing.assert_array_equal(ia.lower(prepared.a), expected_top)
    np.testing.assert_array_equal(ia.upper(prepared.a), expected_top)


@pytest.mark.parametrize("specialized", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_univariate_quadratic_range_preserves_endpoint_and_vertex_bounds(specialized, dtype):
    inner = polynomial([1, 2], [2], [2.5], 1)
    inner = jax.tree.map(lambda x: x.astype(dtype), inner)
    region = Interval(jnp.array([-1], dtype=dtype), jnp.array([1], dtype=dtype))
    supplied = Interval(jnp.array(0.75, dtype=dtype), jnp.array(3, dtype=dtype))
    prepared = parts(inner, region, supplied, degree=2, specialized=specialized)
    lower, upper = ia.endpoints(prepared.natural_range)
    # Finite-normal division can round the vertex outward.
    assert 0.49 < lower <= 0.5
    assert 5.5 <= upper < 5.51
    np.testing.assert_array_equal(ia.endpoints(prepared.U), [0.75, 3])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_reciprocal_reuses_the_vertex_range_for_top_and_image(dtype):
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

    inner = jax.tree.map(lambda x: x.astype(dtype), polynomial([1, 2], [2], [2], 1))
    region = Interval(jnp.array([-1], dtype=dtype), jnp.array([1], dtype=dtype))
    params = (("exponent", -1.0), ("native", "pow"))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    result = arithmetic.get_elementwise_fun("pow", params=params, return_intermediate=True)(inner)
    lo, hi = ia.endpoints(result.trust_region)
    assert 0 < lo <= 0.2
    assert 2 <= hi < jnp.inf
    assert bool(jnp.all(nodes.finite(result.enclosure.interval_coeffs)))


def test_select_uses_strict_weighted_whole_box_and_rejects_nonfinite():
    # The first finite candidate widens the heavily weighted first coefficient
    # but narrows the combined score. The next candidate ties in lane 0 and is
    # nonfinite in lane 1. Lane 2 has no finite candidate.
    base = Interval(jnp.zeros((2, 3)), jnp.array([[2.0, jnp.nan, 2.0], [8.0, 8.0, 8.0]]))
    candidate = Interval(jnp.zeros((2, 3)), jnp.array([[3.0, 3.0, jnp.nan], [2.0, 2.0, 2.0]]))
    tie = Interval(jnp.ones((2, 3)), jnp.array([[4.0, jnp.inf, jnp.nan], [3.0, 3.0, 3.0]]))
    selected = nodes.select(base, candidate, tie, region=jnp.array([[1.0], [0.5]]))
    np.testing.assert_array_equal(selected.lower, jnp.zeros((2, 3)))
    np.testing.assert_array_equal(selected.upper, [[3, 3, 2], [2, 2, 8]])


def test_static_plan_canonicalizes_parameters_and_layout():
    inner = polynomial([2, 0.05], [0.01], [0.02], 1)
    selection = dispatch.Selection(2, 1, "specialized")
    params = (("native", "pow"), ("exponent", 0.5))
    a = dispatch.plan("pow", inner, selection, params)
    b = dispatch.plan("pow", inner, selection, params[::-1])
    assert a == b and a.composition.jax is b.composition.jax
    assert a.stored == (2, 1)



def test_centered_log_can_enclose_a_positive_input_with_a_crossing_linear_path():
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

    inner = polynomial([0.3, 1], [1], [1], 1)
    region = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    supplied = Interval(jnp.asarray(0.04999), jnp.asarray(2.30001))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    result = arithmetic.get_elementwise_fun("log", return_intermediate=True)(inner, supplied)
    assert np.all(nodes.finite(result.enclosure.interval_coeffs))
    np.testing.assert_array_equal(
        result.enclosure.real_coeffs, jnp.stack((jnp.log(0.3), 1 / jnp.asarray(0.3)))
    )
    grid = jnp.linspace(-1, 1, 33)[:, None]
    output = jax.vmap(lambda z: ipoly.eval(result.enclosure, z))(grid)
    truth = jnp.log(0.3 + grid[:, 0] + grid[:, 0] ** 2)
    check = ContainmentCheck(dtype=np.float64, ulp_tolerance=4)
    check.observe(*ia.endpoints(output), truth, msg="centered log")
    check.finish()


@pytest.mark.parametrize(
    "primitive,degree,dim,algorithm,params,axis",
    [
        ("sin", 2, 1, "specialized", (), -1),
        ("cos", 2, 2, "specialized", (), -1),
        ("tanh", 2, 3, "specialized", (), -1),
        ("sigmoid", 2, 1, "specialized", (), -1),
        ("swish", 2, 2, "specialized", (), -1),
        ("gelu", 2, 3, "specialized", (), -1),
        ("softplus", 2, 1, "specialized", (), -1),
        ("softplus", 2, 2, "specialized", (), -1),
        ("softplus", 2, 1, "generic", (), -1),
        ("exp", 2, 2, "specialized", (), -1),
        ("log", 2, 1, "specialized", (), -1),
        ("ipow", 2, 2, "specialized", (("exponent", 2),), -1),
        ("pow", 2, 1, "specialized", (("exponent", -1.0), ("native", "pow")), -1),
        ("softplus", 3, 1, "specialized", (), -1),
    ],
)
@pytest.mark.parametrize("representation", [MidpointRadius, ScalarRadius])
@pytest.mark.parametrize("with_range", [False, True])
def test_composition_preserves_storage(
    primitive, degree, dim, algorithm, params, axis, representation, with_range
):
    from math import comb

    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

    fixed = comb(dim + degree - 1, dim)
    count = comb(dim + degree - 1, dim - 1)
    features = 3
    scalar = jnp.array([1.0, 1.5, 2.0], dtype=jnp.float64)
    real = jnp.full((fixed, features), 0.15).at[0].set(scalar)
    a = ia.from_endpoints(
        jnp.full((count, features), 0.02),
        jnp.full((count, features), 0.05),
        like=representation,
    )
    region = ia.from_endpoints(jnp.full(dim, -0.25), jnp.full(dim, 0.25), like=MidpointRadius)
    if representation is ScalarRadius:
        region = ia.scalar_radius_compact(region, vector_axis=None)
    inner = MixedIntervalPolynomial.create(real, a, dim=dim)
    arithmetic = TaylorEnclosureArithmetic(degree, region, composition_algorithm=algorithm)
    supplied = Interval(jnp.asarray(0.5), jnp.asarray(2.5)) if with_range else None
    result = arithmetic.get_elementwise_fun(primitive, params=params)(inner, supplied)
    out = result.interval_coeffs
    assert type(out) is representation
    assert out.shape == (count, features)
    if representation is ScalarRadius:
        assert out.vector_axis == axis
        assert out.radius.shape == (count, features if axis is None else 1)
    else:
        assert out.radius.shape == (count, features)


@pytest.mark.parametrize("degree,dim", [(1, 1), (3, 2), (4, 1)])
def test_specialized_parts_rejects_unsupported_degree_and_dimension(degree, dim):
    inner = polynomial([2, *([0.1] * dim)], [], [], dim)
    region = Interval(jnp.full(dim, -0.25), jnp.full(dim, 0.25))
    with pytest.raises(ValueError, match="Specialized parts"):
        parts(inner, region, None, degree=degree, specialized=True)




def test_log_centered_candidate_shares_fixed_coefficient_guard():
    from jnp_bounds.jax_enclosures.primitives.log import _centered_candidate

    inner = polynomial([2, 0.2], [0.01], [0.02], 1)
    region = Interval(jnp.array([-0.25]), jnp.array([0.25]))
    prepared = parts(inner, region, None, degree=2, specialized=True, representation=Interval)
    native = jnp.array([jnp.log(2.0), 0.5])
    real = nodes.fixed(native, prepared, 2)
    assert bool(jnp.all(nodes.finite(_centered_candidate(prepared, native, real))))
    bad_real = real.at[1].set(jnp.inf)
    masked = _centered_candidate(prepared, native, bad_real)
    assert bool(jnp.all(jnp.isnan(ia.lower(masked))))


def test_power_candidates_respect_centered_curvature_guard(monkeypatch):
    from dataclasses import replace

    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

    source = catalog.get("pow")

    def centered(**params):
        hooks = source.jax.hooks.centered(**params)

        def ratios(c, U):
            _, secant = hooks.ratios(c, U)
            return ia.from_point(jnp.full_like(c, jnp.nan)), secant

        return replace(hooks, ratios=ratios)

    def candidate(prepared, *args, **params):
        return ia.from_point(jnp.zeros_like(prepared.a.lower))

    hooks = replace(
        source.jax.hooks,
        centered=centered,
        candidates=tuple((name, candidate) for name, _ in source.jax.hooks.candidates),
    )
    provider = replace(source, id="test/pow-curve", jax=replace(source.jax, hooks=hooks))
    monkeypatch.setattr(catalog, "_providers", dict(catalog._providers))
    catalog.register(provider)
    inner = polynomial([2, 0.2], [0.01], [0.02], 1)
    region = Interval(jnp.array([-0.25]), jnp.array([0.25]))
    arithmetic = TaylorEnclosureArithmetic(
        2,
        region,
        composition_algorithm="specialized",
        providers={"pow": provider.id},
    )
    out = arithmetic.get_elementwise_fun("pow", params=(("exponent", 0.5), ("native", "pow")))(
        inner
    )
    assert bool(jnp.all(jnp.isnan(ia.lower(out.interval_coeffs))))


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_warp_cubic_fixed_matches_jax(dtype, dim):
    import warp as wp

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


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2])
def test_gelu_cubic_native_fixed_parity_for_eager_jax(dtype, dim):
    import warp as wp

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
    inner = MixedIntervalPolynomial.create(real, Interval(-top, top), dim=dim)
    region = Interval(jnp.full(dim, -0.4, dtype), jnp.full(dim, 0.6, dtype))
    results = []
    for backend in ("jax", "warp_fused"):
        arithmetic = TaylorEnclosureArithmetic(
            3, region, composition_algorithm="generic", composition_implementation=backend
        )
        results.append(np.asarray(arithmetic.get_elementwise_fun("gelu")(inner).real_coeffs))
    bits = np.dtype(f"uint{results[0].dtype.itemsize * 8}")
    np.testing.assert_array_equal(results[0].view(bits), results[1].view(bits))


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_warp_parts_fixed_select_and_image_on_dyadic_inputs(dtype, dim):
    import warp as wp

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

    @wp.func
    def doubled(x: interval_t) -> interval_t:
        return interval_t(wd(2) * x[0], wd(2) * x[1])

    propagate = device.image(wd, doubled)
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
        image: wp.array(dtype=interval_t),
        fixed: wp.array(dtype=real_t),
        selected: wp.array(dtype=top_t),
    ):
        t = wp.tid()
        p = prepare(real[t], top[t], lo[t], hi[t], interval_t(wd(1), wd(2.125)))
        v[t] = p.V
        u[t] = p.U
        image[t] = propagate(p.U)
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
        for kind in (interval_t, interval_t, interval_t, real_t, top_t)
    ]
    wp.launch(run, lanes, inputs, outputs, device="cuda:0")
    v, u, image, fixed, selected = (array.numpy() for array in outputs)
    inner = MixedIntervalPolynomial.create(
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
    np.testing.assert_array_equal(image.T, 2 * u.T)
    native = jnp.stack((jnp.full(lanes, 4, dtype), jnp.full(lanes, 2, dtype)))
    np.testing.assert_array_equal(fixed.T, nodes.fixed(native, jax_parts, 2))
    candidate = Interval(
        (inner.interval_coeffs.lower / 2).at[0, 0].set(jnp.nan), inner.interval_coeffs.upper / 2
    )
    chosen = nodes.select(inner.interval_coeffs, candidate, region=jax_parts.weights)
    np.testing.assert_array_equal(selected[:, ::2].T, chosen.lower)
    np.testing.assert_array_equal(selected[:, 1::2].T, chosen.upper)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "primitive,degree,dim,params",
    [
        ("sin", 2, 2, ()),
        ("exp", 2, 2, ()),
        ("log", 2, 1, ()),
        ("softplus", 2, 1, ()),
        ("softplus", 2, 2, ()),
        ("softplus", 3, 1, ()),
        ("pow", 2, 1, (("exponent", -1.0), ("native", "pow"))),
        ("pow", 2, 2, (("exponent", 0.5), ("native", "pow"))),
    ],
)
def test_warp_composition_parity(dtype, primitive, degree, dim, params):
    from jnp_bounds.warp_kernels import compose_enclosure
    from jnp_bounds.primitives.composition import working_coefficient_layout

    fixed, count = working_coefficient_layout(dim, degree)
    real = jnp.asarray([2.0, *([0.125] * (fixed - 1))], dtype)
    poly = MixedIntervalPolynomial.create(
        real, Interval(jnp.full(count, 1/32, dtype), jnp.full(count, 3/64, dtype)), dim=dim
    )
    X = Interval(jnp.full(dim, -0.25, dtype), jnp.full(dim, 0.375, dtype))
    Y = Interval(jnp.asarray(1.75, dtype), jnp.asarray(2.25, dtype))
    plan = dispatch.plan(primitive, poly, dispatch.Selection(degree, dim, "specialized", "warp_fused"), params)
    reference = jax.jit(plan.composition.jax)(poly, X, Y)
    actual = jax.jit(lambda p, x, y: compose_enclosure(
        plan, p, x, supplied_range=y, return_value_range=True
    ))(poly, X, Y)
    jax.tree.map(lambda got, want: np.testing.assert_array_max_ulp(got, want, maxulp=20), actual, reference)




@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "primitive,params,method,alternatives,winner,real,lower,upper,left,right,admitted",
    [
        pytest.param(
            'log', (), 'path', ('centered',), 'base',
            (0.79246, 1.419519),
            (1.264087,),
            (2.488949,),
            (-0.019343,),
            (1.109253,),
            (-1.625349, 4.393119),
            id="log-base",
        ),
        pytest.param(
            'log', (), 'path', ('centered',), 'centered',
            (3.460364, 1.376551),
            (0.388131,),
            (1.730295,),
            (-0.397124,),
            (0.707672,),
            (2.57518, 3.918547),
            id="log-centered",
        ),
        pytest.param(
            'softplus', (), 'path', ('softplus_scalar',), 'base',
            (-5.159137, 1.419519),
            (1.264087,),
            (2.488949,),
            (-0.019343,),
            (1.109253,),
            (-7.576946, -1.558478),
            id="softplus_scalar-base",
        ),
        pytest.param(
            'softplus', (), 'path', ('softplus_scalar',), 'softplus_scalar',
            (-0.464693, 0.924019),
            (-1.593632,),
            (-1.007584,),
            (-0.020786,),
            (0.742149,),
            (-1.950055, 1.858766),
            id="softplus_scalar-softplus_scalar",
        ),
        pytest.param(
            'softplus', (), 'path', ('softplus_convex',), 'base',
            (-5.159137, 1.419519, 2.814776),
            (-0.110779, -2.858932, 0.850747),
            (1.010226, -1.080788, 2.241206),
            (-0.664121, -0.125902),
            (0.687065, 0.158441),
            (-7.765512, -4.159325),
            id="softplus_convex-base",
        ),
        pytest.param(
            'softplus', (), 'path', ('softplus_convex',), 'softplus_convex',
            (5.78611, 1.376551, 1.58882),
            (0.549556, -0.767375, 0.012661),
            (0.819103, -0.735052, 0.488448),
            (-0.852711, -0.836154),
            (0.78787, 0.672103),
            (4.689275, 6.342236),
            id="softplus_convex-softplus_convex",
        ),
        pytest.param(
            'pow', (('exponent', -1.0), ('native', 'pow')), 'reciprocal', ('reciprocal_extrema',), 'base',
            (2.261747, -2.092055),
            (0.091776,),
            (1.06297,),
            (-0.710815,),
            (0.933015,),
            (1.503037, 4.629725),
            id="reciprocal-base",
        ),
        pytest.param(
            'pow', (('exponent', -1.0), ('native', 'pow')), 'reciprocal', ('reciprocal_extrema',), 'reciprocal_extrema',
            (0.79246, 1.419519),
            (1.264087,),
            (2.488949,),
            (-0.019343,),
            (1.109253,),
            (-1.625349, 4.393119),
            id="reciprocal-reciprocal_extrema",
        ),
        pytest.param(
            'pow', (('exponent', 0.5), ('native', 'pow')), 'centered', ('inverse_map', 'endpoint_curvature'), 'base',
            (3.062139, 0.663384, -0.741726),
            (-0.366165, 0.272372, -1.302001),
            (1.211281, 1.922382, -0.621789),
            (-0.780587, -0.533515),
            (0.57519, 0.413052),
            (1.659222, 3.55357),
            id="pow-base",
        ),
        pytest.param(
            'pow', (('exponent', 0.5), ('native', 'pow')), 'centered', ('inverse_map', 'endpoint_curvature'), 'inverse_map',
            (3.163655, -0.869281, -2.34569),
            (1.103565, 1.074788, -0.877324),
            (1.727869, 2.479457, 0.303716),
            (-0.333887, -0.705447),
            (0.12203, 0.320809),
            (1.473016, 5.579135),
            id="pow-inverse_map",
        ),
        pytest.param(
            'pow', (('exponent', 0.5), ('native', 'pow')), 'centered', ('inverse_map', 'endpoint_curvature'), 'endpoint_curvature',
            (1.117946, -2.733138, 2.721024),
            (0.25631, 0.106127, 1.279168),
            (1.926737, 0.93674, 2.663499),
            (-0.224387, -0.762615),
            (1.001548, 0.068281),
            (0.021302, 4.40264),
            id="pow-endpoint_curvature",
        ),
    ],
)
def test_composition_parity_for_each_winning_formula(
    dtype, primitive, params, method, alternatives, winner, real, lower, upper,
    left, right, admitted,
):
    from jnp_bounds.jax_enclosures.composition import _Math, _centered
    from jnp_bounds.warp_kernels import compose_enclosure

    array = lambda value: jnp.asarray(value, dtype)
    dim = len(left)
    P = MixedIntervalPolynomial.create(
        array(real), Interval(array(lower), array(upper)), dim=dim
    )
    X = Interval(array(left), array(right))
    Y = Interval(*map(array, admitted))
    plan = dispatch.plan(
        primitive, P, dispatch.Selection(2, dim, "specialized", "warp_fused"), params
    )

    @jax.jit
    def alternatives_for_fixture(P, X, Y):
        math = _Math(plan.composition)
        hooks = math.hooks
        representation = hooks.path.representation if method == "path" else Interval
        p = parts(P, X, Y, degree=2, specialized=True, representation=representation)
        native = hooks.fixed(p.c, 2, **math.params)
        fixed = nodes.fixed(native, p, 2)
        valid = True
        if method == "path":
            base = nodes.path(hooks.path, math.enclose, p, native, fixed)
        elif method == "reciprocal":
            base = nodes.reciprocal(p, hooks.reciprocal_valid(p, native, fixed, **math.params))
        else:
            _, base, valid = _centered(math, p, native)
        boxes = [base]
        for name in alternatives:
            candidate = math.alternatives[name]
            if name == "centered":
                box = candidate(p, native, fixed)
            elif name == "softplus_scalar":
                box = candidate(p, math.enclose, native)
            elif name == "softplus_convex":
                box = candidate(p, native, base)
            elif name == "reciprocal_extrema":
                box = candidate(p, native)
            else:
                box = candidate(p, **math.params)
            boxes.append(nodes.mask(box, valid))
        return jnp.stack([
            jnp.where(jnp.all(nodes.finite(box)),
                      jnp.sum((ia.upper(box) - ia.lower(box)) * p.weights), jnp.inf)
            for box in boxes
        ])

    scores = alternatives_for_fixture(P, X, Y)
    assert ("base", *alternatives)[int(jnp.argmin(scores))] == winner
    reference = jax.jit(plan.composition.jax)(P, X, Y)
    actual = jax.jit(lambda p, x, y: compose_enclosure(
        plan, p, x, supplied_range=y, return_value_range=True
    ))(P, X, Y)
    # The scaled tolerance covers cancellation of order-one terms in some
    # top endpoints. Selection is checked independently above.
    jax.tree.map(lambda got, want: assert_close(got, want, n_ulp=32, abs_floor=1), actual, reference)


def test_generic_composition_batches_query_regions_and_features():
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

    P = MixedIntervalPolynomial.create(
        jnp.arange(12.0).reshape(3, 2, 2) / 8,
        Interval(jnp.full((3, 2, 2), -0.125), jnp.full((3, 2, 2), 0.25)), dim=2,
    )
    X = Interval(jnp.array([[-0.125, -0.25], [-0.375, -0.5]]), jnp.full((2, 2), 0.25))
    batched = TaylorEnclosureArithmetic(2, X[0], composition_algorithm="generic")
    result = jax.jit(batched.get_elementwise_fun("exp", query_region=X))(P)
    single = jax.jit(
        lambda p, x: TaylorEnclosureArithmetic(
            2, x, composition_algorithm="generic"
        ).get_elementwise_fun("exp")(p)
    )
    expected = jax.vmap(single, in_axes=(1, 0), out_axes=1)(P, X)
    jax.tree.map(np.testing.assert_array_equal, result, expected)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_generic_composition_of_an_affine_square_is_exact_in_degree_two(dtype):
    import warp as wp

    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    # This affine input squares to a quadratic, so neither reduction
    # schedule discards a term. GRLEX orders the variables as z1, z0.
    inner = jax.tree.map(lambda x: x.astype(dtype), polynomial([2, 0.25, -0.5], [], [], 2))
    region = Interval(jnp.full(2, -0.25, dtype), jnp.full(2, 0.5, dtype))
    expected_real = np.array([4, 1, -2], dtype=np.dtype(dtype))
    expected_top = np.array([1 / 16, -1 / 4, 1 / 4], dtype=np.dtype(dtype))
    for backend in ("jax", "warp_fused"):
        arithmetic = TaylorEnclosureArithmetic(
            2, region, composition_algorithm="generic", composition_implementation=backend
        )
        composed = arithmetic.get_elementwise_fun("ipow", params=(("exponent", 2),))(inner)
        np.testing.assert_array_equal(composed.real_coeffs, expected_real)
        lo, hi = ia.endpoints(composed.interval_coeffs)
        assert np.all(lo <= expected_top) and np.all(expected_top <= hi)
        np.testing.assert_array_max_ulp(lo, expected_top, maxulp=2)
        np.testing.assert_array_max_ulp(hi, expected_top, maxulp=2)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_warp_select_power_of_two_scaling_near_tie(dtype):
    import warp as wp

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
