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

Compact equal-radius storage is covered by the scalar-radius unit regressions
and `integration/test_scalar_radius_bounds.py`. Its midpoint feature axis is
retained while radius storage has length one on that axis. Tests check that
query and polynomial-coefficient axes remain independent, including ordinary
outer `vmap` and coefficient-major `batched=True` execution.

The public integration matrix uses signed affine/Softplus layers, dimensions
2/3 and degrees 1/2, plus supported cubic paths, f32/f64, JIT, and JAX/Warp
fused/unfused composition. Fixed coefficients are compared with the ordinary
midpoint/radius representation and native JAX forward/JVP references; sampled
enclosure checks use the same exact-pass, at-most-4-output-ULP-xfail policy.
Sample checks decode the stored midpoint plus/minus radius at 100 decimal
digits, so rounded endpoint extraction cannot hide a storage-level miss.
The full multilayer matrix compiles both storage types in both batching
layouts for each case; it is marked `slow` because these independent builds
exceed the ordinary integration compilation budget. The default selection
retains the scalar-output grouping, explicit-region and generic-cubic checks.

```bash
pytest tests/integration/test_scalar_radius_bounds.py --runslow
```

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
pytest tests/integration/test_primitive_enclosures.py \
       tests/unit/test_composition_algorithm.py \
       tests/integration/test_taylor_bounds_jax.py \
       tests/integration/test_taylor_bounds_mlp.py -m "not warp and not slow"
```

JAX retains generic composition, including multidimensional cubics. The Warp
bound API routes optimized Softplus: degree 1/2 in dimensions 1–3 and degree 3 in
1D, both fused/unfused, f32/f64, endpoint and midpoint/radius storage. New shared
Warp composition/reduction math is independently tested in
`tests/unit/test_warp_polynomial_math.py`: exact dyadic polynomial primitives,
all three degrees and dimensions, both dtypes, representations and launch modes.
Legacy Warp primitive, generic composition, reduction and hybrid-precision
tests were removed together with their kernels.

The tests distinguish mathematical remainder-ratio containment from enclosure
containment with stored native coefficients and from native JAX network
evaluation. Exact containment passes; positive misses up to 4 reference-output
ULPs xfail; larger misses fail. Numerical failures must be reported.

Each degree exposes register-local `prepare`, `enclose`, and `compose` factories.
The embedding regression calls these from an external Warp kernel. The new
provider/profile suite exercises shared standalone launchers, both dtypes,
algorithm-local capability checks, composition-only checked recovery, backend
storage codecs and unsupported-path errors.

`tests/unit/test_polynomial_roots.py` also compares raw Warp root launchers on
strided input/output buffers with their JAX FFI paths. The composition-to-roots
regression in `tests/integration/test_warp_enclosures.py` covers both existing
composition launch modes and a single embedded kernel, using representative
3D quadratic and 1D cubic layouts, f32/f64 and both interval representations.
Its JAXPR check counts composition
and root FFI calls separately; it does not assume automatic cross-call fusion.
The embedding matrix is marked slow because cold compilation combines generic
composition and root solvers in one kernel; run it with `--runslow`.
Configure primitive inputs in the shared TOML profiles described below. See the
[Warp enclosure architecture](../src/jnp_bounds/warp_kernels/README.md).

```bash
pytest tests/unit/test_warp_protocols.py tests/unit/test_warp_enclosures.py \
       tests/unit/test_composition_algorithm.py \
       tests/integration/test_primitive_enclosures.py \
       tests/integration/test_warp_enclosures.py -m warp
```

## Configuring primitive tests

Edit `tests/data/primitive_cases.toml`: scalar profiles specify the primitive,
dtypes, degrees, backends, interval midpoints/full widths and Taylor-center
fractions. Lists form a Cartesian product within that profile. Zero width is an
explicit point test; a positive width that rounds to zero is rejected. TOML
numbers use ordinary binary64 parsing, then the midpoint, endpoints and center
are cast to the selected dtype. Sampling fractions select points within the
effective stored interval; the expansion center is always tested too.

`tests/integration/test_primitive_enclosures.py` runs the same checks on every
backend (`jax`, `jax_jit`, `warp`):

- containment of the enclosed function, native JAX `f` compiled on the default
  JAX backend (so backend flush-to-zero and rounding are part of the target),
  using exact stored coefficient and interval components, at the sampling
  fractions, the center and each primitive's critical points
  (`critical_points` in `_primitive_references.py`), all rounded to stored inputs;
- fixed coefficients against native JAX forward/JVP;
- top-coefficient width against `top_coefficient_reference` (Streeter & Dillon),
  for the primitives and degrees listed in `[sharpness]`;
- direct remainder-ratio helpers at the `[ratio]` centers and offsets.

Each pytest item is one group: a profile's cases for one dtype, degree, backend
and representation. All groups sharing primitive/degree/dtype/backend/
representation are evaluated in one batched call, padded to a power-of-two size so
eager JAX reuses compilations. Each case is then checked as a pytest subtest, so
pass/xfail/fail is reported per case (`SUBXFAIL[...]`, `SUBFAILED[...]`).
mpmath references are cached per point and shared across backends. JAX providers
resolve through the primitive registry and current enclosure API.

To add a primitive, add its independent mathematical/native references and a TOML
profile. The shared assertions do not change. Unsupported requested providers
fail; they are not silently skipped. Native overflow has its own `native` cases,
so exp(100) is tested as overflow in fp32 and finite enclosure accuracy in fp64.
The file also configures quadratic composition inputs/dimensions. No generated
case inventory or result database is required.

Degree-two exp/log participate in the shared composition quotient and native
fixed-coefficient checks through `[quadratic_composition]`, with finite/positive
geometry overrides in its `primitives` tables. Their independent actual-value
images use the same scalar profiles and containment policy. Restricted-witness,
domain and cancellation regressions stay in the composition suite; direct
register embedding and outer-`vmap` I/O extend the existing kernel harnesses.
Per-step chains extend the shared composition tests; public graph calls extend
the shared chain cases in `test_taylor_bounds_jax.py`.
The short graph runs by default; the eight-stage full-graph JIT case requires
`--runslow` because CPU compilation can be very expensive.

`tests/conftest.py` enables a persistent JAX compilation cache in
`~/.cache/jnp_bounds/jax` and disables GPU preallocation, so xdist workers share
compiled programs and fit on one device.

```bash
pytest tests/integration/test_primitive_enclosures.py -m "not warp"
CUDA_VISIBLE_DEVICES=0 pytest tests/integration/test_primitive_enclosures.py -m warp
pytest tests/integration/test_primitive_enclosures.py -k exp_finite
```
