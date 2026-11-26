# Tests

Run `make test-fast` for unit tests and `make test` to include integration.
`make test-jax`, `make test-warp`, and `make test-mlp` select execution paths.
`make test-all` includes the model tests in `e2e/`. Add
`PYTEST_ARGS=--runslow` to any target to include expensive compilations.

## Adding a primitive

1. Add a named independent reference to `PRIMITIVES` in
   `_primitive_references.py`. Supply the native JAX spelling, mathematical
   function, domain, and derivative or extremum information used by its checks.
   Parameterized spellings can share a reference implementation.
2. Add the name to a matching scalar profile in `data/primitive_cases.toml`, or
   add a profile with midpoints and full widths for its domain. Scalar profiles
   inherit execution modes, dtypes, degrees, and center fractions from
   `[scalar_defaults]`. Override an axis for a precision or boundary witness.
   Include direct ratio, invalid-domain, or sharpness cases when applicable.

The shared scalar suite checks sampled containment against native JAX,
fixed coefficients against native forward-mode AD, and top-coefficient width
against the configured mathematical reference. One pytest item evaluates all
profiles with the same primitive, dtype, degree, backend, and storage. Failure
messages identify the profile and the individual input. The image tests use
the same groups and check each backend's registered range implementation.
The signature test checks each backend's declared degrees and dtypes independently.
Collection checks catalog and reference coverage and the positive scalar degrees. The public
suite traces each native spelling through graph dispatch without compiling an executable.
Representative public graph tests compile and execute the result.

For example, run the compiled float32 cubic scalar checks for exp with

```bash
PYTHONPATH=src python -m pytest 'tests/integration/test_primitive_enclosures.py::test_scalar_enclosure[exp-d3-float32-jax_jit-endpoints]'
```

## Where a new test belongs

| Behavior | Suite |
|---|---|
| Scalar domain, center, remainder ratios, width | Shared scalar profiles and primitive enclosure integration tests |
| Composition coefficients, signed mixed terms, candidate validity | Unit composition mathematics and polynomial tests |
| Uniform composition signature, cache keys, range demand, active FFI buffers | Warp protocol unit tests |
| Public spellings, batching, nested calls, and numerical graph regressions | Public Taylor bounds integration tests |
| Warp launch, embedding, graph fusion, and candidate selection on device | Warp enclosure integration tests |
| Whole saved models | End-to-end tests |

A specialized formula gets a case that exercises its mathematical behavior.
A new graph test should exercise a distinct interaction. The ordinary suite
includes a dyadic affine cube with mixed coefficients and a one-dimensional
compiled generic cubic. The multidimensional nonlinear cubic compiles in
the slow suite and checks compact storage, native JVP coefficients, and signed
sample directions.

```bash
PYTHONPATH=src python -m pytest tests/integration/test_scalar_radius_bounds.py --runslow -k multidimensional_cubic
```

## Numerical policy

Name the reference in each test. Exact arithmetic on stored parameters, a
mathematical primitive, and a rounded native JAX network can give different
answers. Scalar tests sample the effective stored interval, its endpoints,
the center, and relevant critical points. A requested nonzero width that
collapses in the selected dtype is an input error.

For sampled containment, exact containment passes, positive misses up to
four reference-output ULPs xfail, and larger misses fail. Width and exact
coefficient checks have separate assertions. Keep regression inputs and their
diagnostics when they expose a numerical limitation.

Use the representation fixture for shared interval operations. For compact
storage, check the query and coefficient axes and decode midpoint plus/minus
radius at sufficient precision to see storage-level misses. For network
coefficients use native JAX forward evaluation and forward-mode AD.

The test process honors `CUDA_VISIBLE_DEVICES` and `JAX_COMPILATION_CACHE_DIR`.
Use an empty machine-local cache to measure cold compilation, then repeat with
the same cache to measure a warm process. Use `--durations` to locate slow tests.
