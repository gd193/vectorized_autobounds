# Tests

Three tiers, by speed and scope:

```
tests/
├── unit/         — single-function tests, <1s each. Fast iteration loop.
├── property/     — Hypothesis property-based tests on enclosure validity, etc.
├── integration/  — multi-component tests: precision matrix, dispatch routing,
│                   compose-kernel parity vs JAX reference. 1-30s each.
└── e2e/          — end-to-end on real models (bunny). 10+ min total.
```

## Running

```bash
make test-fast   # unit + property
make test        # adds integration
make test-all    # adds e2e
```

Or directly:
```bash
pytest tests/unit -n auto                        # parallel
pytest tests/integration/test_precision_matrix.py -v
```

## Adding tests

- A test that exercises **one function/method**: `tests/unit/`.
- A test of a **mathematical property** (∀x: bound encloses f(x), associativity, etc.): `tests/property/`.
- A test that **glues 2+ subsystems** (bound walk + compose kernels + dispatch):
  `tests/integration/`.
- A test that **runs against a real saved model**: `tests/e2e/`.

Tests must:
1. Use `pytest.fixture` for setup, not module-level globals.
2. Pin dtypes explicitly — never rely on `jnp.array(0.0)` defaulting correctly.
3. Run independently (no inter-test dependencies).
4. Complete within the tier's wall-clock budget.

## Interval protocol coverage

Use the shared `representation` fixture for interval-operation tests. It runs
the same case against `Interval` and `MidpointRadius`. Construct inputs with
`ia.from_endpoints(..., like=representation)` or `ia.from_point`; inspect
results through `ia.endpoints`, metadata and pytree operations, not stored fields.
The arithmetic, matrix and dispatch suites share this fixture; the reflected
test backend additionally checks that endpoint fields are not required.

Keep storage-specific assertions explicit (conversion, minimal directed endpoint
rounding). Exact-reference oracles may inspect storage to avoid masking misses
with rounded endpoint extraction. Algebraic identity checks compare with the
stored input, not its pre-conversion endpoints. Do not loosen existing accuracy
checks or hide newly exposed representation failures to make this matrix green.

## Tier budgets

| tier | budget per file | total wall clock |
|---|---|---|
| unit | <30s | <3 min |
| property | <60s | <5 min |
| integration | <2 min | <10 min |
| e2e | unbounded | <30 min |

If a unit test exceeds 30s, move it to `integration/`. If `integration/` exceeds 2 min/file, move to `e2e/`.

Slow tests (including expensive XLA compilation) are excluded by default from
both direct pytest runs and the Make targets. Opt in explicitly:

```bash
pytest tests --runslow                  # include slow tests
pytest tests --runslow -m slow          # only slow tests
make test-all PYTEST_ARGS="--runslow -n auto"
```

Backend filters such as `-m "not warp and not mlp"` still apply when using
`--runslow`.

## Softplus degrees 1–3

The existing stability, composition, public-chain and MLP tests include JAX
degrees 1 and 3 in both float32 and float64 alongside degree 2:

```bash
pytest tests/integration/test_softplus_enclosure_stability.py \
       tests/unit/test_composition_algorithm.py \
       tests/integration/test_taylor_bounds_jax.py \
       tests/integration/test_taylor_bounds_mlp.py -m "not warp and not slow"
```

Use `--runslow` to include expensive generic composition cases. Cubic
`softplus_cheap` specializes 1D inputs; multidimensional cubic inputs still
use generic composition. Warp includes stable degree-1/3 primitives, degree-1
composition in dimensions 1–3, and specialized 1D cubics in both fused and
unfused modes, with endpoint and midpoint/radius storage and coefficient-major
batching. Higher-dimensional cubics use generic Warp composition; the new
smoke tests cover unbatched inputs, with 3D compilation marked slow. These tests
distinguish mathematical remainder-ratio containment from containment with
stored native coefficients and from native JAX network evaluation. Exact
containment passes; positive misses up to 4 reference-output ULPs xfail;
larger misses fail. The MLP file retains its original strict degree-2 assertion.

Each degree exposes independent per-thread `prepare`, `enclose`, and `compose`
factories. Fused and unfused wrappers use those same stages and select them in
Python; device math does not dispatch on degree. The embedding regression calls
the stages from an external Warp kernel. Generic fused composition accepts a
primitive factory, so the stable Softplus path does not build the legacy
elementwise enclosure collection.

Run the focused Warp additions without the older API tests:

```bash
pytest tests/integration/test_softplus_enclosure_stability.py \
       tests/unit/test_composition_algorithm.py -m warp \
       -k 'odd or cubic_cheap or cubic_warp_generic or modular_thread_embedding'
```
