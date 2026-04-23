# Notes — fully fused auto-bounded neural field in Warp

Goal: replace the chain of JAX-orchestrated primitive calls inside
`ab.taylor_bounds(neural_network, max_degree=2, use_warp=True)` with a
single (or small set of) Warp kernel(s) that computes the entire
degree-2 Taylor enclosure end-to-end.

Reference: `testing_notebooks/neural_field_test.ipynb` — 3→256→256→256→1
MLP with swish activations, degree-2 enclosure over trust region
`[-2, 2]^3`.

## Forward pass trace (per batch element)

### Data layout at each stage

For `dim = 3`, `max_degree = 2`:

- `num_real = 4`   (degree 0..1 coefficients: 1 constant + 3 linear)
- `num_intv = 6`   (degree 2 coefficients)
- `num_total = 10` per feature per batch sample

A `MixedIntervalPolynomial` carries:
- `real_coeffs[num_real, *data_shape]`  (fp32)
- `interval_coeffs.lower[num_intv, *data_shape]`  (fp32)
- `interval_coeffs.upper[num_intv, *data_shape]`  (fp32)

### Stage 0 — identity enclosure

- `x_enc.real_coeffs`  shape `(4, 3)` = `[[x0_0, x0_1, x0_2], I_3x3]`
- `x_enc.interval_coeffs` empty — enclosure is exactly degree 1

### Stage 1 — `affine(x_enc, W1, b1)`

- `W1 : (3, 256)`, `b1 : (256,)` constants
- Operation: **bilinear(enclosure, constant)** + **add(enclosure, constant)**
- Implementation: `enclosure_arithmetic.arbitrary_bilinear` → `ipoly.arbitrary_bilinear`
- Output: degree-1 enclosure. `real (4, 256)`, `intv (0, 256)`.
- Work (per batch): `4 × 3 × 256 = 3,072 mul-adds` + `256 adds`
- **Currently: pure JAX** — memory-bound loop over coefficients

### Stage 2 — `swish` (Group A: inner_deg=1, outer_deg=2)

Per feature j = 0..255:

1. `x0_j = y_enc.real_coeffs[0, j]`  (constant term)
2. **arg_range_j** — interval enclosure of `y_enc[j] - x0_j` over trust region,
   reducing degree-1 poly to a single `Interval`. Currently JAX
   (`ipoly.enclose_in_trust_region(poly, tr, max_degree=0)`).
3. **primitive swish enclosure** at `x0_j`, `arg_range_j`:
   - `real_coeffs (2,)`: `[swish(x0), swish'(x0)]`
   - `interval_coeffs (1,)`: bound on degree-2 residual
   - Currently JAX, vmapped over the 256 features
4. **compose** outer with inner (Group A): `compose_inner_deg1` Warp kernel ✓
5. **truncate** to max_degree via JAX `enclose_in_trust_region(.., max_degree=2)`
   (no-op in this case since result is already degree 2)

- Output: `real (4, 256)`, `intv (6, 256)` — first degree-2 enclosure

### Stages 3, 5, 7 — `affine` on a degree-2 enclosure

- `W2, W3 : (256, 256)`, `W4 : (256, 1)` constants
- Bilinear: both real and interval coeffs get multiplied by the weight
  matrix.
  - Real: straightforward mul-add
  - Interval: scalar-by-interval means if `w > 0`: scale both bounds;
    if `w < 0`: scale and swap lower/upper
- Bias add: constant added to `real_coeffs[0]` slot only
- Work per hidden-to-hidden layer, per batch: `10 × 256 × 256 = 655,360 mul-adds`
- **Currently: pure JAX** — dominant bandwidth-bound step (explains the 95 GB
  traffic at batch=10000 in `benchmark_neural_field.py`)

### Stages 4, 6 — `swish` (Group B: inner_deg=2, outer_deg=2)

Same structure as Stage 2 but:
- Inner poly is now degree 2 (has interval coeffs too)
- arg_range reduction requires summing over both real and interval coeffs
- Compose uses the **Group B `degree2` Warp kernel** ✓
- Output must be truncated back to degree 2 (trust-region re-enclosure
  absorbs degree-3+ terms into interval part)

### Stage 8 — output

- Stage 7 affine produces final `real (4, 1)`, `intv (6, 1)` enclosure
- No activation, returned directly

## Per-layer op summary

| Layer | Op | Shape in → out (real, intv) | Kernel today | Work |
|---|---|---|---|---|
| 1 | affine | `(4, 3), (0, 3)` → `(4, 256), (0, 256)` | JAX | 3K mul-adds |
| 2 | swish  | → `(4, 256), (6, 256)` | JAX arg_range + JAX primitive + Warp compose_inner_deg1 + JAX truncate | — |
| 3 | affine | `(4, 256), (6, 256)` → `(4, 256), (6, 256)` | JAX | 655K mul-adds |
| 4 | swish  | Group B (deg2→deg2) | JAX arg_range + JAX primitive + Warp degree2 + JAX truncate | — |
| 5 | affine | same as 3 | JAX | 655K |
| 6 | swish  | Group B | same as 4 | — |
| 7 | affine | `(*, 256) → (*, 1)` | JAX | 2.5K |

**Bandwidth hotspot**: stages 3 + 5 — roughly 2× 655K mul-adds over 10
polynomial slots = ~6.5M coefficient reads per batch per hidden-to-hidden
affine, plus the same again for writes. At b=10000 with 2 such layers this
is ~52 GB traffic in JAX — matches the bytes-accessed measurement.

## What's already in Warp

In `src/jnp_bounds/warp_kernels/compose_polynomials/`:

| File | Purpose | Wired into `taylor_bounds(use_warp=True)`? |
|---|---|---|
| `compose_inner_deg1.py` | Group A: deg1 × deg2 compose | **yes** |
| `degree2.py` | Group B: deg2 × deg2 compose | **yes** |
| `degree1.py` | deg1 compose | no (deg1 path uses JAX) |
| `degree3.py` | deg3 compose | no (out of scope for deg=2) |
| `fused_compose_inner_deg1.py` | Group A **+ primitive enclosure** fused | **no — this is a wiring gap** |
| `fused_elementwise_compose_degree2.py` | Group B **+ primitive enclosure** fused | **no — same gap** |
| `fused_elementwise_compose_degree{1,3}.py` | fused variants for other degrees | no |

## Gap list — what we need for full fusion

### Gap 1 (easy, high impact) — wire up fused compose kernels

`enclosure_arithmetic.compose_enclosures` currently calls
`build_compose_kernel(..., function_index=None)` which returns the
standalone kernel. The primitive-enclosure step runs in JAX first.

**Change**: thread the activation function identifier through
`get_elementwise_fun` → `compose_enclosures` and call
`build_compose_kernel(..., function_index=FUNCTION_NAME_MAP[func])`.
Skip the JAX primitive enclosure and arg_range computations when a
fused kernel is selected.

Expected benefit: removes 2 JAX kernels per swish (arg_range and
primitive_enclosure) — both bandwidth-bound. Based on
`benchmark_neural_field.py` (65% of end-to-end time is JAX outside
compose), this alone is plausibly a 2–3× overall speedup.

### Gap 2 (medium) — Warp **affine kernel** for enclosures

No Warp kernel exists for `enclosure @ constant_matrix + constant_vector`.
This is the bandwidth hotspot (~52 GB traffic at b=10000).

**What it needs to be**:
- Inputs: `(real_in[num_real, B, d_in], intv_lo_in[num_intv, B, d_in],
  intv_hi_in[num_intv, B, d_in]), W[d_in, d_out], b[d_out]`
- Output: same-shape enclosure at `d_out`
- Per `(b, j)` pair, compute for each coefficient slot `k`:
  `real_out[k, b, j] = sum_i W[i, j] * real_in[k, b, i]`
  `intv_out.{lo,hi}[k, b, j] = Σ signed-mul(W[i, j], intv_in.{lo,hi}[k, b, i])`
  (interval × scalar: if `w < 0`, swap lo/hi)
- Add `b[j]` to `real_out[0, b, j]`
- Tile: reuse weights in shared memory (like the fused MLP); one
  warp/block per output feature group; loop over input features.

This is essentially the SIMT-fused MLP pattern from
`fused_mlp_native.py` generalized to 10 coefficients per feature.

### Gap 3 (medium) — fuse affine + swish into one per-layer kernel

Natural boundary: one kernel per hidden layer transition. Per `(b, j)`:
1. Read input enclosure columns for all `i ∈ [0, d_in)`
2. Do the affine accumulation (Gap 2) in registers
3. Reduce to `x0_j` and `arg_range_j` (feature-local, no cross-thread)
4. Compute primitive swish enclosure in registers
5. Compose into the output enclosure
6. Write output

This avoids writing the intermediate post-affine enclosure to HBM
between the matmul and the compose — savings ≈ `num_total × d_hidden ×
batch × 4 bytes = 10 MB at b=1000, 100 MB at b=10000` per layer.

Resource estimate for one thread processing one output feature:
- Input read: `10 × 256 = 2560 halves` sequentially (can be fp32
  directly). Per-thread registers only hold one `i` at a time in the
  inner loop.
- Output fragment: `10 fp32 = 40 bytes` in registers
- Weight column `W[:, j]`: shared with other threads; load to shared
  memory once per block.

Shared memory per block (block_dim=128, 128 output features):
`W slice (d_in × 128) × 4 bytes = 128KB for d_in=256` → needs tiling
over `d_in`. Manageable with the same tiling strategy as before.

### Gap 4 (big, stretch) — stack all 4 layers into one kernel

Between-layer intermediates live in registers or shared memory instead
of HBM. For `d_hidden = 256` this is harder than the tcnn-style MLP
because each hidden feature carries 10 polynomial slots, not 1 activation.

- Register residency: impossible at `d_hidden=256, num_total=10` — need
  2560 fp32 per batch element.
- Shared-memory residency: `10 KB per batch element × block_dim / 32
  warps = 320 KB/block` for 8 batches — exceeds the 100 KB/SM cap.
- **Feasible only if**: we reduce `d_hidden` (e.g. 32 or 64), or split
  the enclosure across warps, or compute each coefficient slot in a
  separate pass.

Recommendation: defer Gap 4 until Gaps 1–3 are measured. End-to-end
numbers above show Amdahl ceiling at ~6×; Gaps 1–3 alone likely push
this to ~15–20× and may obviate Gap 4.

### Gap 5 (small, nice-to-have) — Warp **truncation** kernel

Currently `_truncate_if_necessary` (reduce a degree-k enclosure to
degree-≤max_degree by moving overflow terms into the interval part) is
JAX-based. Small relative cost but can be folded into Gap 3's output
write — the fused compose kernel already handles this internally when
`function_index` is provided.

## Supporting infrastructure we need

All of these exist already in the current Warp code — noting them for
completeness so the new kernels inherit consistently:

- Grlex monomial ordering tables (`dim_degree_to_exponents`) — indexed
  at kernel-build time, baked as constants in the generated CUDA.
- `dim_degree_to_coeff_len_cache` — compile-time coefficient counts.
- `FUNCTION_NAME_MAP` (`elementwise_functions.py`) → integer
  `function_index` per activation.
- `build_compose_kernel` dispatch — already supports `function_index`
  for fused variants.

Missing:
- Per-activation derivative formulas inside Warp (already in the fused
  kernel code paths — should reuse from `fused_elementwise_compose_*.py`).
- An **affine kernel** builder keyed by `(data_shape, d_in, d_out, num_real,
  num_intv, dtype)`.

## Staged plan

1. **Gap 1**: wire fused compose kernels. Measure. Expected 2–3×.
2. **Gap 3**: Warp affine kernel fused with compose (one kernel per
   layer). Measure. Expected additional 2–3×.
3. **Gap 4**: consider only after 1+2 ship. Probably not worth the
   register-pressure risk at `d_hidden=256`.

Gaps 2 and 3 collapse into the same kernel if we write Gap 3 directly.

## Update (after attempting Gap 3 first)

We shipped the per-layer K_A/K_B/K_C SIMT kernels in
`src/jnp_bounds/warp_kernels/fused_neural_field/` — correctness verified
(matches JAX reference at fp32; validated on 4000 function samples —
zero bound violations). But at `d_hidden=256` the kernel is **~2×
slower** than the existing `ab.taylor_bounds(use_warp=True)` baseline
(`warp-ab`). Root cause from the generated PTX/CUDA:

- Per-thread serial `d_in=256` loop with uncoalesced `W[i, j]` loads
  across warps of threads that each target a different output feature.
- Making the loop runtime (`for i in range(d_in_runtime)`) did not help —
  even with a proper `wp::range(var_d_in_r)` loop, the downstream compose
  multinomial expansion is fully unrolled (NUM_TASKS ≈ 22), so total
  fp32 register pressure stays at ~1600 virtual registers, killing
  occupancy.
- The `warp-ab` baseline routes the affine through XLA → cuBLAS SGEMM
  which uses tiled shared-memory loads and tensor cores. The SIMT inner
  loop cannot match that throughput.

**Conclusion**: full per-layer fusion is the wrong first step at
`d_hidden=256`. The SIMT kernels remain in-tree as a correctness-
validated baseline for future work (they'd win again at small
`d_hidden` like the tcnn MLP experiment, or if the affine is moved to
`wp.tile_matmul` for tensor cores).

**Pivot to Option A**: wire up the already-written fused compose
kernels into the autobound pipeline. Affine stays in cuBLAS; the
JAX-side `arg_range + primitive + truncate` around each compose
collapses into one Warp kernel. Low-risk, immediate.

---

# Option A: wire fused compose kernels into `taylor_bounds`

## Context

Inside `TaylorEnclosureArithmetic.get_elementwise_fun` (i.e. every swish /
sigmoid / softplus compose the autobound pipeline does), the current code
path is:

1. `arg_range = ipoly.enclose_in_trust_region(poly, tr, 0)`   — JAX
2. `primitive = jax.vmap(get_elementwise_taylor_enclosure)(x0, arg_range, max_degree)`  — JAX
3. `compose = compose_kernel(...)` — **Warp** (non-fused)
4. `_truncate_if_necessary(compose)` → `ipoly.enclose_in_trust_region(compose, tr, max_degree)` — JAX

Steps 1, 2, 4 are bandwidth-bound JAX kernels. The `bytes accessed`
measurements in `benchmark_neural_field.py` attribute ~65% of the end-to-
end work on the `warp-ab` path to these JAX steps. The **fused**
compose kernels already in
`src/jnp_bounds/warp_kernels/compose_polynomials/` do all four steps in
one launch, but are only reachable via direct `build_compose_kernel(…,
function_index=…, fused=True)` construction in tests — the main autobound
pipeline uses `function_index=None` and never triggers the fused path.

Target: eliminate steps 1, 2, 4 by dispatching to the fused kernel
whenever:

- `self.use_warp_enclosure` is True
- the activation's `FunctionId.name` is in `FUNCTION_NAME_MAP` (i.e. we
  have a Warp enclosure implementation for it)
- `arg_enclosure.degree ∈ {1, max_degree}` (Group A or Group B)

Fall back to the existing path in every other case (log, abs, pow,
cbrt, rsqrt, sqrt, etc. — those don't currently have fused kernels).

## Design

### Fast-path dispatcher in `get_elementwise_fun`

```
def func(arg_enclosure, arg_trust_region=None):
    function_index = _try_get_function_index(get_enclosure)  # extracted from functools.partial
    if (self.use_warp_enclosure and function_index is not None
            and _can_fuse(arg_enclosure.degree, self.max_degree, function_index)):
        return _fused_elementwise_compose(
            function_index, arg_enclosure)
    # ... existing non-fused path (steps 1-4) ...
```

### `_fused_elementwise_compose`

Dispatches on inner / outer degrees:

- **Group A** (`inner_deg == 1 < outer_deg`):
  `build_compose_kernel(data_shape, dtype, dim, inner_degree=1,
    outer_degree=outer_deg, function_index=idx)` — returns a JAX FFI that
  takes `(tr_lo, tr_hi, inner_real_flat)` + 3 pre-allocated output
  buffers `(out_real, out_lo, out_hi)` and writes the composed result.
  Inner-real packing: `concatenate([arg_enclosure.real_coeffs,
    flip(arg_enclosure.interval_coeffs.lower)])` — same as the
  existing non-fused Group A code path at
  `enclosure_arithmetic.py:186-190`.

- **Group B** (`inner_deg == outer_deg == max_degree`):
  `build_compose_kernel(... inner_degree=N, outer_degree=N,
    function_index=idx)` — returns a JAX FFI that takes `(tr_lo,
    tr_hi, poly_real, poly_intv_lo, poly_intv_hi)` + 3 in-out buffers
  and writes in-place.

### Output-shape computation

For a Group A call at `(dim, outer_degree)`:
- `num_real_out = dim_degree_to_coeff_len_cache[(dim, outer_degree - 1)]`
- `num_intv_out = dim_degree_to_coeff_len_cache[(dim, outer_degree)] - num_real_out`
- `data_shape = arg_enclosure.data_shape`

For a Group B call at `(dim, max_degree)`:
- Output shape matches input: `num_real` and `num_intv` unchanged.

### lru-cached kernel builder

```python
@lru_cache(maxsize=None)
def _get_fused_compose_kernel(
    data_shape, jnp_dtype, dim, inner_degree, outer_degree, function_index
):
    return build_compose_kernel(
        data_shape=data_shape, jnp_dtype=jnp_dtype, dim=dim,
        inner_degree=inner_degree, outer_degree=outer_degree,
        function_index=function_index,  # triggers fused dispatch in builder.py
    )
```

### `function_index` extraction

Activations register as `functools.partial(get_elementwise_taylor_enclosure, FUNCTION_ID)` in
`primitive_enclosures.py:121-139`. Extract at call site:

```python
def _try_get_function_index(get_enclosure):
    if isinstance(get_enclosure, functools.partial) and get_enclosure.args:
        fid = get_enclosure.args[0]
        if hasattr(fid, 'name'):
            return FUNCTION_NAME_MAP.get(fid.name)
    return None
```

If this returns `None`, we fall through to the current JAX-based path
unchanged.

### Skip-truncate behaviour

The fused kernels already bundle the final `enclose_in_trust_region`
step (via the multinomial expansion metadata). So the fast path does
NOT apply the existing `jax.vmap(self._truncate_if_necessary, ...)` at
the end — it returns the FFI output directly wrapped in a
`MixedIntervalPolynomial`.

## Files to modify

| File | Change |
|:-----|:-------|
| `src/jnp_bounds/enclosure_arithmetic.py` | (1) Add `_try_get_function_index`. (2) Add `_get_fused_compose_kernel` (lru_cache). (3) Insert fast-path branch in `get_elementwise_fun`. No changes to `compose_enclosures`. |

## Reused code (unchanged)

- `src/jnp_bounds/warp_kernels/compose_polynomials/fused_elementwise_compose_degree2.py` (Group B, N=2)
- `src/jnp_bounds/warp_kernels/compose_polynomials/fused_elementwise_compose_degree3.py` (Group B, N=3)
- `src/jnp_bounds/warp_kernels/compose_polynomials/fused_compose_inner_deg1.py` (Group A)
- `src/jnp_bounds/warp_kernels/compose_polynomials/builder.py` — `build_compose_kernel(..., function_index=idx)` already dispatches to the fused path when `function_index is not None`
- `src/jnp_bounds/elementwise_functions.py:FUNCTION_NAME_MAP`

## Kept-for-reuse artifacts (unchanged)

- `src/jnp_bounds/warp_kernels/fused_neural_field/` — K_A, K_B, K_C SIMT per-layer kernels + orchestration
- `testing_notebooks/test_fused_neural_field.py` — per-kernel + full-pipeline + validity tests
- `benchmark_neural_field.py --fused-layer` flag

Leave these intact. Add a docstring note in `fused_neural_field/__init__.py`
explaining they're a correctness-validated proof-of-concept for full
per-layer fusion; not on the current autobound hot path. They remain
useful if we later revisit:

- Small-`d_hidden` networks where SIMT beats cuBLAS-tiled matmul.
- A future `wp.tile_matmul` rewrite of K_B (swaps the SIMT affine for
  tensor-core GEMM while keeping the fused arg_range + primitive +
  compose downstream).

## Verification

1. **Existing correctness tests** — all tests in
   `src/jnp_bounds/warp_kernels/compose_polynomials/test_compose_unified.py`
   must still pass. Fast path covers sigmoid/swish/softplus/exp; others
   fall through unchanged.

2. **Per-activation check** — run the neural-field test notebook's
   `wrapp_new_ab` path (`use_warp=True`) with swish. Output bounds must
   match (within fp32 noise) what `use_warp=False` produces.

3. **Validity sampling** — extend the existing 4000-sample sampling test
   in `test_fused_neural_field.py` to cover the Option A path. Zero
   violations required.

4. **Benchmark** — `benchmark_neural_field.py` without `--fused-layer`.
   Expected: `warp-ab` ms drops by 1.5–2× vs the pre-wire-in baseline
   because steps 1, 2, 4 are eliminated. Output size unchanged.

5. **Cost-analysis delta** — XLA `bytes accessed` for the `use_warp=True`
   path should drop proportionally (fewer JAX kernels per compose).

## Risks

1. **`functools.partial` introspection is fragile** — if a future
   registration uses a closure rather than `partial`, extraction returns
   `None` and we silently fall back. Mitigation: log a one-time warning
   when the fast path is unavailable for a primitive we expected to
   match; keep the fallback path intact.

2. **dtype mismatch** — fused kernels are built per-`jnp_dtype`. If the
   enclosure comes in at fp64 but only fp32 kernels are cached, caching
   correctly handles the rebuild. Already tested via the lru_cache key.

3. **Re-entry under `jax.vmap`** — `build_compose_kernel` uses
   `vmap_method='broadcast_all'` in `builder.py`, same pattern the
   non-fused path already uses. Should transfer unchanged.

4. **`_truncate_if_necessary` skip is load-bearing** — for the non-fused
   path, truncation runs separately. For the fused path, the kernel
   absorbs it. If we accidentally leave the outer `jax.vmap
   (_truncate_if_necessary)` wrapper around the fast-path result,
   correctness is unaffected (truncation of a max-degree enclosure is a
   no-op) but memory traffic increases. Should be easy to verify in the
   `bytes accessed` column.

## Expected outcome

Extrapolating from the `benchmark_compose_kernel.py` results — pure
compose-kernel speedup is 20× at batch 10000 — and the current end-to-
end speedup of 6×, Amdahl suggests JAX steps 1, 2, 4 take ~70% of the
end-to-end time. Eliminating them lifts `warp-ab` from ~10 ms (b=10000)
toward ~3 ms. Final end-to-end speedup vs pure-JAX should land around
**12–18×** at large batch.

## Implementation order

1. Minimum viable wire-in: fast path in `get_elementwise_fun` for
   Group B only (swish/sigmoid/softplus at max_degree=2), plus lru-
   cached kernel builder. Keep Group A falling through.
2. Run the benchmark. If Group B alone gets 1.5×+, confirm Group A is
   worth the extra work before plumbing it.
3. Group A wire-in: pack `inner_real` as in the existing non-fused
   Group A path. Test against the full neural-field pipeline.
4. Clean up: move the SIMT fused-neural-field imports behind a
   one-line deprecation notice in that package's `__init__.py`.

---

## What actually shipped (Option A)

- **Group B fast path: shipped.** `enclosure_arithmetic.get_elementwise_fun`
  now dispatches to the fused `fused_elementwise_compose_degree{2,3}`
  kernel whenever the activation is in `FUNCTION_NAME_MAP` and the
  inner polynomial's degree equals `max_degree`. Correct (matches
  `ipoly.compose_polynomials` at 1e-4). ~1.25× speedup over the
  pre-Option-A `use_warp=True` path.
- **Group A fast path: NOT shipped.** Investigation during
  implementation surfaced a **pre-existing** monomial-ordering
  inconsistency in *both* the fused `fused_compose_inner_deg1` and the
  non-fused `compose_inner_deg1` kernels: their outputs permute the
  linear/interval coefficient slots relative to the grlex convention
  used by `ipoly.compose_polynomials` (and by every other consumer in
  this repo). Direct comparison:
  `ipoly ref: real=[0.31, 0.74, 1.48, 2.22]`
  `non-fused Group A kernel: real=[0.31, 2.22, 1.48, 0.74]` — positions 1,3 swapped.
  Rather than swap one convention bug for another, Group A is left on
  the existing (buggy-but-consistent) non-fused path. Option A
  preserves the pre-Option-A `use_warp=True` output within fp32 drift.
- **Correctness of the canonical (grlex) inner-deg-1 compose** is
  demonstrated by `fused_neural_field/fused_affine_compose_inner_deg1.py`
  (the K_A kernel) which uses `inner_real[dim - jj]` indexing. This
  is a concrete template if/when we decide to fix the production Group
  A kernels.

## Open follow-up tracked but out of scope for Option A

- Fix the monomial-ordering convention in
  `src/jnp_bounds/warp_kernels/compose_polynomials/compose_inner_deg1.py`
  and `fused_compose_inner_deg1.py` to match grlex. Would unlock a
  second Group A fast-path wire-in — expected another 1.2× on top.

## Open questions

- **Double-buffering between layers**: if Gap 3 runs per-layer, can we
  reuse the same pre-allocated enclosure buffer across all 3 hidden
  transitions, or does JAX jit's live-range analysis already do this?
- **Mixed dtypes**: the fused MLP ran at fp16 weights / fp32 acc; does
  the enclosure arithmetic need fp32 throughout for numerical
  correctness (interval arithmetic sometimes does)? Worth testing at
  fp16 weights / fp32 coeffs.
- **Autodiff**: the enclosure pipeline is used for gradient-based
  training too. Gap 3's fused forward kernel will need a matching
  backward. The SIMT MLP didn't — that's new territory.
