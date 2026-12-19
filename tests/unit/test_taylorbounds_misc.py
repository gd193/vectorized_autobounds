"""Direct unit coverage for small TaylorBounds/enclosure helper surfaces."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic
from jnp_bounds.autobounds import TaylorBounds, taylor_bounds
from jnp_bounds.enclosure_arithmetic import map_over_enclosure
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from tests._helpers import assert_close


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_taylor_bounds_call_evaluates_underlying_polynomial(dtype: Any) -> None:
    """TaylorBounds.__call__ evaluates its enclosure at x - x0."""
    if dtype == jnp.float64:
        jax.config.update("jax_enable_x64", True)
    poly = MixedIntervalPolynomial(
        real_coeffs=jnp.asarray([1.0, 2.0], dtype=dtype),
        interval_coeffs=Interval(
            jnp.asarray([], dtype=dtype),
            jnp.asarray([], dtype=dtype),
        ),
        dim=1,
    )
    bounds = TaylorBounds(x0=jnp.asarray([3.0], dtype=dtype), polynomial_enclosure=poly)

    result = bounds(jnp.asarray([5.0], dtype=dtype))

    assert_close(
        result,
        np.asarray(5.0, dtype=np.float64 if dtype == jnp.float64 else np.float32),
        n_ulp=1,
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_taylor_bounds_call_preserves_interval_output(dtype: Any) -> None:
    """Interval coefficients should produce an Interval result from __call__."""
    if dtype == jnp.float64:
        jax.config.update("jax_enable_x64", True)
    poly = MixedIntervalPolynomial(
        real_coeffs=jnp.asarray([[1.0]], dtype=dtype),
        interval_coeffs=Interval(
            jnp.asarray([[2.0]], dtype=dtype),
            jnp.asarray([[3.0]], dtype=dtype),
        ),
        dim=1,
    )
    bounds = TaylorBounds(x0=jnp.asarray([3.0], dtype=dtype), polynomial_enclosure=poly)

    result = bounds(jnp.asarray([5.0], dtype=dtype))

    assert isinstance(result, Interval)
    # Match the rounded interval operations for 1 + [2, 3] * 2 exactly.
    expected = interval_arithmetic.add(
        jnp.asarray([1.0], dtype=dtype),
        interval_arithmetic.multiply(
            Interval(jnp.asarray([2.0], dtype=dtype), jnp.asarray([3.0], dtype=dtype)),
            jnp.asarray(2.0, dtype=dtype),
        ),
    )
    np.testing.assert_array_equal(result.lower, expected.lower)
    np.testing.assert_array_equal(result.upper, expected.upper)
    assert np.all(np.asarray(result.lower) <= 5.0)
    assert np.all(np.asarray(result.upper) >= 7.0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_taylor_bounds_pytree_roundtrip(dtype: Any) -> None:
    """TaylorBounds is registered as a pytree with x0 and enclosure children."""
    if dtype == jnp.float64:
        jax.config.update("jax_enable_x64", True)
    poly = MixedIntervalPolynomial(
        real_coeffs=jnp.asarray([1.0, 2.0], dtype=dtype),
        interval_coeffs=Interval(jnp.asarray([], dtype=dtype), jnp.asarray([], dtype=dtype)),
        dim=1,
    )
    bounds = TaylorBounds(x0=jnp.asarray(0.25, dtype=dtype), polynomial_enclosure=poly)

    leaves, treedef = jax.tree_util.tree_flatten(bounds)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert isinstance(rebuilt, TaylorBounds)
    assert rebuilt.polynomial_enclosure.dim == poly.dim == 1
    assert_close(rebuilt.x0, bounds.x0, n_ulp=0, abs_floor=np.finfo(np.float32).tiny)
    assert_close(
        rebuilt.polynomial_enclosure.real_coeffs,
        poly.real_coeffs,
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "case", ["identity", "constant_scalar", "constant_vector", "constant_literal", "collapse"]
)
def test_batched_bounds_returns_and_static_pytree(dtype: Any, case: str) -> None:
    """Exact dyadic examples cover empty blocks, shared params and degree collapse."""
    if dtype == jnp.float64:
        jax.config.update("jax_enable_x64", True)
    centers = jnp.asarray([[0.25, -0.5], [1.0, 0.5], [-0.5, 1.5]], dtype=dtype)
    points = centers + jnp.asarray([[0.125, -0.125], [-0.125, 0.0], [0.0, 0.125]], dtype)
    params = jnp.asarray(2.0 if case == "constant_scalar" else [2.0, -1.0, 0.5, 4.0], dtype)

    def forward(params, x):
        if case == "identity":
            return x
        if case == "constant_literal":
            return jnp.asarray(2.0, dtype)
        if case.startswith("constant"):
            return params
        # Degree-zero intermediates still need single-query reduction/reshape axes.
        return jnp.reshape(jnp.sum(x**0), (1,)) + params

    build = taylor_bounds(
        forward,
        2,
        composition_algorithm="generic",
        batched=True,
        interval_representation="endpoints",
    )
    for run in (build, jax.jit(build)):
        bounds = run(params, centers, trust_region_size=jnp.asarray(0.5, dtype))
        assert bounds.batched is True
        leaves, treedef = jax.tree_util.tree_flatten(bounds)
        assert len(leaves) == 4  # x0, real, lower, upper; the flag is static.
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert rebuilt.batched is True
        unbatched = TaylorBounds(bounds.x0, bounds.polynomial_enclosure, batched=False)
        assert jax.tree_util.tree_structure(unbatched) != treedef
        np.testing.assert_array_equal(rebuilt.x0, centers)
        expected = jax.vmap(forward, in_axes=(None, 0))(params, points)
        poly = rebuilt.polynomial_enclosure
        assert poly.dim == centers.shape[-1]
        if case == "collapse":
            # Native composition emits the full working layout for x**0 with exact zero top intervals.
            assert poly.real_coeffs.shape == (3, *expected.shape)
            assert poly.interval_coeffs.lower.shape == (3, *expected.shape)
            assert poly.interval_coeffs.upper.shape == (3, *expected.shape)
            np.testing.assert_array_equal(poly.interval_coeffs.lower, 0)
            np.testing.assert_array_equal(poly.interval_coeffs.upper, 0)
        else:
            assert poly.real_coeffs.shape == (3 if case == "identity" else 1, *expected.shape)
            assert poly.interval_coeffs.lower.shape == (0, *expected.shape)
            assert poly.interval_coeffs.upper.shape == (0, *expected.shape)
        assert all(leaf.dtype == dtype for leaf in leaves)
        for evaluate in (lambda b, x: b(x), jax.jit(lambda b, x: b(x))):
            result = evaluate(rebuilt, points)
            if case == "collapse":
                assert isinstance(result, Interval)
                assert result.lower.shape == expected.shape
                np.testing.assert_array_equal(result.lower, expected)
                np.testing.assert_array_equal(result.upper, expected)
            else:
                assert not isinstance(result, Interval)
                assert result.shape == expected.shape
                np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("case", ["constant_call", "tree", "defaults"])
def test_public_call_structure(batched, case):
    """Nested calls preserve point inputs, output trees, and callable defaults."""
    x = jnp.asarray([[0.25, -0.5], [1.0, 0.5]], jnp.float32)
    x = x if batched else x[0]
    p = jnp.asarray([0.5, 0.25], x.dtype)

    def forward(p, x):
        value = x + jax.jit(lambda v: 2 * v)(p)
        return {"value": value, "shared": (p,)} if case == "tree" else value

    def defaults(x, scale=2):
        return scale * x

    function = defaults if case == "defaults" else jax.jit(forward)
    args = (x,) if case == "defaults" else (p, x)
    build = taylor_bounds(
        function,
        2,
        composition_algorithm="generic",
        batched=batched,
        interval_representation="endpoints",
    )
    for run in (build, jax.jit(build)):
        bounds = run(*args, trust_region_size=jnp.float32(0.125))
        got = jax.tree.map(lambda b: b(x), bounds, is_leaf=lambda b: isinstance(b, TaylorBounds))
        reference = (
            jax.vmap(function, in_axes=(None,) * (len(args) - 1) + (0,)) if batched else function
        )
        expected = reference(*args)
        assert jax.tree.structure(got) == jax.tree.structure(expected)
        jax.tree.map(np.testing.assert_array_equal, got, expected)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("region_kind", ["scalar_width", "query_width", "full_width", "region"])
def test_batched_bounds_regions_match_single_queries(dtype: Any, region_kind: str) -> None:
    """Nonempty remainder blocks use each query's own domain and signed offset."""
    if dtype == jnp.float64:
        jax.config.update("jax_enable_x64", True)
    centers = jnp.asarray([[0.25, -0.5], [1.0, 0.5], [-0.5, 1.5]], dtype)
    if region_kind == "scalar_width":
        width = jnp.asarray(0.5, dtype)
    elif region_kind == "query_width":
        width = jnp.asarray([[0.25], [0.5], [1.0]], dtype)
    else:
        width = jnp.asarray([[0.25, 0.5], [1.0, 0.25], [0.5, 1.0]], dtype)
    lower = centers - width / (4 if region_kind == "region" else 2)
    upper = centers + width / 2
    kwargs = (
        {"x_trust_region": Interval(lower, upper)}
        if region_kind == "region"
        else {"trust_region_size": width}
    )

    def forward(x):
        return x**2

    build = taylor_bounds(
        forward,
        1,
        composition_algorithm="generic",
        batched=True,
        interval_representation="endpoints",
    )
    bounds = jax.jit(build)(centers, **kwargs)
    reference_build = taylor_bounds(
        forward, 1, composition_algorithm="generic", interval_representation="endpoints"
    )
    references = [
        reference_build(centers[i], x_trust_region=Interval(lower[i], upper[i]))
        for i in range(len(centers))
    ]
    for name in ("real_coeffs", "interval_coeffs"):
        actual = getattr(bounds.polynomial_enclosure, name)
        expected = jax.tree.map(
            lambda *xs: jnp.stack(xs, axis=1),
            *(getattr(b.polynomial_enclosure, name) for b in references),
        )
        for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(a, e)
    assert bounds.polynomial_enclosure.num_interval_coeffs > 0
    points = jnp.where(jnp.asarray([[True, False], [False, True], [True, False]]), lower, upper)
    for x in (centers, points):
        result = jax.jit(lambda b, x: b(x))(bounds, x)
        assert isinstance(result, Interval)
        truth = jax.vmap(forward)(x)
        assert result.shape == centers.shape
        assert result.lower.dtype == result.upper.dtype == dtype
        assert np.all(np.asarray(result.lower) <= np.asarray(truth))
        assert np.all(np.asarray(truth) <= np.asarray(result.upper))
        if x is centers:
            np.testing.assert_array_equal(result.lower, truth)
            np.testing.assert_array_equal(result.upper, truth)


@pytest.mark.parametrize(
    "argument,shape",
    [("centers", s) for s in [(), (2,), (0, 2), (3, 0), (3, 1, 2)]]
    + [("width", s) for s in [(3,), (2,), (1, 2), (3, 2, 1)]]
    + [(endpoint, (3, 1)) for endpoint in ("lower", "upper")]
    + [("points", s) for s in [(2,), (1, 2), (3, 1), (3, 2, 2)]],
)
def test_batched_bounds_rejects_invalid_shapes(argument: str, shape: tuple[int, ...]) -> None:
    build = taylor_bounds(
        lambda x: x,
        2,
        composition_algorithm="generic",
        batched=True,
        interval_representation="endpoints",
    )
    centers = jnp.zeros((3, 2), dtype=jnp.float32)
    invalid = jnp.zeros(shape, dtype=jnp.float32)
    width = jnp.asarray(0.5, dtype=jnp.float32)
    with pytest.raises(ValueError):
        if argument == "centers":
            build(invalid, trust_region_size=width)
        elif argument == "width":
            build(centers, trust_region_size=invalid)
        elif argument in ("lower", "upper"):
            region = Interval(
                invalid if argument == "lower" else centers - width,
                invalid if argument == "upper" else centers + width,
            )
            build(centers, x_trust_region=region)
        else:
            bounds = build(centers, trust_region_size=width)
            bounds(invalid)


@pytest.mark.parametrize("batched", [False, True])
def test_bounds_rejects_degree_four_at_factory(batched):
    with pytest.raises(NotImplementedError, match=r"[Dd]egree"):
        taylor_bounds(
            lambda x: 1.0,
            4,
            composition_algorithm="generic",
            batched=batched,
            interval_representation="endpoints",
        )


@pytest.mark.parametrize("batched", [False, True])
def test_bounds_preserves_weak_input_type_when_tracing(batched: bool) -> None:
    """Abstract tracing must preserve the native dtype-dependent constant."""
    with jax.enable_x64(True):
        centers = jnp.full((3, 2) if batched else (2,), 1.0)
        assert centers.dtype == jnp.float64
        assert jax.typeof(centers).weak_type

        def forward(x):
            promoted_dtype = jnp.result_type(x, jnp.float32)
            return jnp.asarray(jnp.finfo(promoted_dtype).eps, dtype=promoted_dtype)

        native = jax.vmap(forward)(centers) if batched else forward(centers)
        np.testing.assert_array_equal(native, jnp.full(native.shape, jnp.finfo(jnp.float32).eps))
        build = taylor_bounds(
            forward,
            2,
            composition_algorithm="generic",
            batched=batched,
            interval_representation="endpoints",
        )
        for run in (build, jax.jit(build)):
            bounds = run(centers, trust_region_size=jnp.asarray(0.5))
            assert bounds.polynomial_enclosure.real_coeffs.dtype == native.dtype
            np.testing.assert_array_equal(bounds.polynomial_enclosure.real_coeffs[0], native)
            np.testing.assert_array_equal(bounds(centers), native)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    "settings",
    [
        {"composition_algorithm": "invalid"},
        {"composition_algorithm": 123},
    ],
)
def test_bounds_rejects_invalid_settings_for_identity(batched, settings) -> None:
    """Validation must not depend on whether a graph has enclosure operations."""
    centers = jnp.ones((3, 2) if batched else (2,))
    with pytest.raises(ValueError, match="composition"):
        build = taylor_bounds(
            lambda x: x,
            2,
            batched=batched,
            **({"composition_algorithm": "generic"} | settings),
            interval_representation="endpoints",
        )
        build(centers, trust_region_size=jnp.asarray(0.5))


def test_map_over_enclosure_maps_real_and_interval_coefficients() -> None:
    """Structural mapping preserves coefficient axis and endpoint ordering."""
    poly = MixedIntervalPolynomial(
        real_coeffs=jnp.asarray([[1.0, -2.0], [3.0, -4.0]], dtype=jnp.float32),
        interval_coeffs=Interval(
            jnp.asarray([[5.0, -6.0]], dtype=jnp.float32),
            jnp.asarray([[7.0, -4.0]], dtype=jnp.float32),
        ),
        dim=1,
    )

    mapped = map_over_enclosure(poly, lambda x: jnp.flip(x, axis=0))

    assert_close(
        mapped.real_coeffs,
        np.asarray(poly.real_coeffs)[:, ::-1],
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        mapped.interval_coeffs.lower,
        np.asarray(poly.interval_coeffs.lower)[:, ::-1],
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )
    assert_close(
        mapped.interval_coeffs.upper,
        np.asarray(poly.interval_coeffs.upper)[:, ::-1],
        n_ulp=0,
        abs_floor=np.finfo(np.float32).tiny,
    )


@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_prepared_parameters(representation, batched, right, wrapped):
    """Reusable parameter snapshots preserve coefficients and outer vmap."""
    from jnp_bounds.autobounds import prepare_parameters

    w = jnp.arange(15, dtype=jnp.float32).reshape(5, 3) / 20 - 0.3
    if right:
        w = w.T
    params = {"weight": w, "bias": jnp.zeros(5)}
    x = jnp.asarray([[0.1, -0.2, 0.3], [-0.1, 0.2, 0.4]])
    if not batched:
        x = x[0]

    def network(p, x):
        z = x * x
        return (z @ p["weight"] if right else p["weight"] @ z) + p["bias"]

    bound = taylor_bounds(
        jax.jit(network) if wrapped else network,
        2,
        composition_algorithm="generic",
        batched=batched,
        interval_representation=representation,
    )
    compiled = jax.jit(bound)
    for scale in (1.0, -2.0):
        current = jax.tree.map(lambda v: v * scale, params)
        prepared = prepare_parameters(current, interval_representation=representation)
        got = compiled(prepared, x, trust_region_size=jnp.float32(0.04))
        want = compiled(current, x, trust_region_size=jnp.float32(0.04))
        jax.tree.map(np.testing.assert_array_equal, got, want)
        if not batched:
            mapped = jax.jit(
                jax.vmap(lambda q: bound(prepared, q, trust_region_size=jnp.float32(0.04)))
            )(jnp.stack((x, -x)))
            direct = jax.jit(
                jax.vmap(lambda q: bound(current, q, trust_region_size=jnp.float32(0.04)))
            )(jnp.stack((x, -x)))
            jax.tree.map(np.testing.assert_array_equal, mapped, direct)
    traced = jax.make_jaxpr(bound)(prepared, x, trust_region_size=jnp.float32(0.04))
    assert sum(v.aval.shape == w.shape for v in traced.jaxpr.invars) == (
        4 if representation == "endpoints" else 2
    )
    assert not any(v.shape == w.shape for v in traced.consts)
    assert not any(
        eq.primitive.name == "abs" and eq.invars[0].aval.shape == w.shape
        for eq in traced.jaxpr.eqns
    )


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_runtime_updates_reuse_compilation_without_leaking_tracers(batched, prepared):
    """Nested plans never retain runtime arrays or tracers in persistent caches."""
    from jnp_bounds.autobounds import prepare_parameters

    @jax.jit
    def forward(parameters, x):
        return jnp.sin(x @ parameters["weight"] + parameters["bias"])

    build = taylor_bounds(
        jax.jit(forward),
        2,
        composition_algorithm="generic",
        batched=batched,
        interval_representation="endpoints",
    )
    traces = []

    def traced(*args, **kwargs):
        traces.append(None)
        return build(*args, **kwargs)

    compiled = jax.jit(traced)
    centers = jnp.asarray([[0.125, -0.25], [0.5, 0.125]], jnp.float32)
    if not batched:
        centers = centers[0]
    parameters = {
        "weight": jnp.asarray([[0.5, -0.25], [0.125, 0.5]], jnp.float32),
        "bias": jnp.asarray([0.125, -0.25], jnp.float32),
    }
    # checking_leaks also inspects closures and caches as each trace completes.
    with jax.checking_leaks():
        for shift in (0.0, 0.125):
            current = jax.tree.map(lambda value: value + jnp.float32(shift), parameters)
            operands = (
                prepare_parameters(current, interval_representation="endpoints")
                if prepared
                else current
            )
            points = centers + jnp.float32(shift)
            actual = compiled(operands, points, trust_region_size=jnp.float32(0.25 + shift))
            reference = (
                jax.vmap(forward, in_axes=(None, 0))(current, points)
                if batched
                else forward(current, points)
            )
            # Center agreement checks that cached code consumes the updated operands.
            for endpoint in interval_arithmetic.endpoints(actual(points)):
                np.testing.assert_array_equal(endpoint, reference)
    assert len(traces) == 1
    assert compiled._cache_size() == 1


@pytest.mark.parametrize("interval_representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("optimize", [False, True])
def test_runtime_weight_contractions_use_full_precision(
    interval_representation: str, optimize: bool
) -> None:
    """With JAX's default precision, lifted weights reach the backend as HIGHEST dots."""
    rng = np.random.default_rng(0)
    params = {
        "w1": jnp.asarray(rng.normal(size=(2, 8)), jnp.float32),
        "w2": jnp.asarray(rng.normal(size=(8, 1)), jnp.float32),
    }

    def f(p, x):
        return jax.nn.softplus(x @ p["w1"]) @ p["w2"]

    bound = taylor_bounds(
        f,
        2,
        composition_algorithm="specialized",
        batched=True,
        interval_representation=interval_representation,
        optimize=optimize,
    )
    centers = jnp.zeros((4, 2), jnp.float32)
    text = (
        jax.jit(lambda p, x: bound(p, x, trust_region_size=jnp.asarray(0.1, jnp.float32)))
        .lower(params, centers)
        .as_text()
    )
    dots = [line for line in text.splitlines() if "stablehlo.dot_general" in line]
    assert dots
    assert all("precision = [HIGHEST, HIGHEST]" in line for line in dots), dots
