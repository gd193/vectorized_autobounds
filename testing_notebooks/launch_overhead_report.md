# Launch-overhead measurement: autobound MLP pipeline

Measures how much wall-clock time the JIT'd `ab.taylor_bounds(composition_implementation="warp_fused")`
pipeline spends in host-side dispatch vs actual GPU compute, and
whether the cuBLAS↔Warp-FFI boundary specifically is expensive.

Setup: depth-9 MLP (layer sizes `[3, 32×8, 1]`), swish, `max_degree=2`,
JAX 0.9 on A40 (sm_86).

## Layer 1 — static HLO counts (measure_hlo_boundaries.py)

Post-compile HLO, entry computation only (= actual kernel dispatches):

| depth | Warp FFI | XLA fusion | total launches |
|------:|---------:|-----------:|---------------:|
|     2 |        1 |         31 |             32 |
|     3 |        2 |         39 |             41 |
|     5 |        4 |         55 |             59 |
|     9 |        8 |         87 |             95 |

Every `dot`/`dot_general` is wrapped inside an XLA `fusion` node (the
cuBLAS call is emitted INSIDE the fusion body, still one launch per
fusion). ~8 fusion launches added per hidden layer for the interval
arithmetic bookkeeping (real matmul + center/halfwidth matmuls + bias
broadcasts).

## Layer 2 — wall-clock with linear batch fit (profile_bound_trace.py)

Depth-9 pipeline, fit `time(batch) = a + b × batch`:

|  batch  | wall-clock median | host floor | compute | host % |
|--------:|------------------:|-----------:|--------:|-------:|
|   1,024 |           0.91 ms |    0.46 ms | 0.45 ms |  50.6% |
|   4,096 |           1.90 ms |    0.46 ms | 1.44 ms |  24.3% |
|  16,384 |           5.63 ms |    0.46 ms | 5.16 ms |   8.2% |
|  65,536 |          20.40 ms |    0.46 ms | 19.93 ms|   2.3% |
| 262,144 |          82.20 ms |    0.46 ms | 81.74 ms|   0.6% |

**Host floor = 462 µs per forward** (constant, independent of batch).

462 µs spread over 95 launches = **~4.9 µs per launch** — consistent
with typical CUDA kernel-launch overhead without graph amortization.

**Crossover batch = ~4k** (host floor equals compute).

**First-call wall time** was 6.2 s at batch=1024 (compile +
autotune + graph capture). Steady-state is 6900× faster, confirming
JAX's compiled cache is doing its job.

`XLA_FLAGS=--xla_gpu_enable_command_buffer=` (disabling command
buffers) had no measurable effect on steady-state timing — either
command buffers weren't enabled in the default config, or their
amortization is small enough to be within noise at this depth.

## Layer 3 — controlled chain microbenchmarks (bench_chain_overhead.py)

Chains of N identical ops, jit'd. Slope of linear fit = cost per op
(compute + dispatch combined):

| Chain | slope (µs/op) | notes |
|:------|--------------:|:------|
| cuBLAS only       |  5.6 | just `jnp.einsum(x, W)` at 1024×32 |
| Warp only         | 72.2 | fused Group B swish compose at 1024×32 |
| alternating CWCW  | 36.8 | half cuBLAS, half Warp → midway |
| grouped CCCCC WWWWW | 34.0 | fewer transitions, slightly cheaper |

**Implied per-transition cuBLAS↔Warp cost: 3.5 µs.** Negligible
compared to per-op cost of the Warp kernel itself (72 µs).

With `--no-jit` the picture is totally different (every op through
Python dispatch, no XLA fusion):
- cuBLAS: 47 µs/op
- Warp FFI: **19 ms/op** (!!)
- per-transition: 1.47 ms

So JIT is essential; it compresses per-op overhead by 250×+ on the
Warp side.

## Conclusion

1. **The cuBLAS/Warp-FFI boundary is NOT the bottleneck.**
   Per-transition cost is 3.5 µs inside JIT — saving 8×3.5=28 µs at
   depth=9 even if we eliminated every transition. That's 6% of the
   462 µs host floor.
2. **The floor is the sum of many small launches, not the sum of a
   few expensive boundary crossings.** At depth=9 we have ~95
   kernel launches; each costs ~5 µs of host-side dispatch whether
   it's a cuBLAS fusion or a Warp FFI. Reducing FFI count alone
   won't move the needle.
3. **Crossover batch is ~4k.** Above that, compute dominates and
   any multi-layer fusion effort has diminishing returns. Below it,
   host overhead can be up to 50%.
4. **Real optimisation targets** (in order of likely payoff):
   * Fuse XLA-side elementwise kernels (the 87 fusions at depth=9
     are mostly interval-arithmetic bookkeeping: broadcasts, adds,
     center/halfwidth splits). Smaller HLO = fewer launches.
   * Enable CUDA graph capture globally (command buffers are
     currently not effective in this config — investigate why).
   * Batch-level `jax.pmap` or batch-across-depth approaches if
     very-small-batch latency is the goal.
5. **What's NOT worth doing** (based on this measurement):
   * Collapsing multiple Warp FFI calls into one multi-layer Warp
     kernel — saves at most ~30 µs at depth=9 regardless of batch.
   * Switching from `jax_kernel` to `jax_callable` with
     `GraphMode.WARP_STAGED` — won't help if the XLA-side launches
     are the dominant count (they are).

## Files produced

- `diagnostics/measure_hlo_boundaries.py` — Layer 1 static
  analysis. Counts entry-level launches per depth.
- `diagnostics/profile_bound_trace.py` — Layer 2 runner with
  batch-sweep linear fit separating host floor from compute.
- The Layer 3 controlled-chain harness used for the historical measurements
  is no longer shipped; its results are retained above.
- HLO dumps under `/tmp/bound_hlo_D{2,3,5,9}_{stable,post}.txt` if
  `--dump` is passed to Layer 1.
- Perfetto trace proto under `/tmp/bound_trace/D{depth}_H{hidden}_B{batch}/`
  if Layer 2 is run without `--skip-trace` (open in
  `https://ui.perfetto.dev/`).

## Historical update (2026-04-25): TinyNN stage-2a vs Warp on Blackwell

After Fix-B + switching to Blackwell Pro 6000 (sm_120) + CUDA 13
driver, the host-floor story has shifted:

- Warp pure-jit path at D=9, d_hidden=32, B=1024:
  **453 µs** (71 compile-time HLO launches, but all inside one
  `jax.jit` envelope so XLA dispatches them efficiently at ~6 µs each).
- Post-N2 TinyNN stage-2a pipeline (18 Warp-FFI launches via
  Python-level `wp.launch` + DLPack conversions at the input/output):
  **2019 µs** at the same shape — 4.5× slower.

**Revised diagnosis**: at our MLP shape on Blackwell, the dispatch
floor bound is no longer about HLO launch count; it's about
JAX↔Warp boundary crossings. Each cross-runtime Python `wp.launch`
call with a DLPack handoff costs ~50-100 µs vs ~6 µs for a kernel
staying inside XLA's execution graph. Fix-B-era thinking (reducing
HLO op count) was already optimal enough to saturate the real
bottleneck.

**Implications for planned stages**:

- **Stage-2a (glue existing compose)**: ruled out. Each compose +
  TinyNN Dense pair crosses the boundary, so 18 × ~100 µs dominates.
- **Stage-2b (inline compose in PTX)**: would collapse to 1-3 Warp
  launches. Could recover or beat the Warp path, but compose body is
  ~207 lines of Warp Python depending on cached polynomial metadata —
  porting to raw PTX is substantial (~300-400 lines).
- **Alternative: JAX-FFI-wrap TinyNN Dense**: expose the TinyNN Dense
  as a JAX primitive so XLA can dispatch it inside the same `jax.jit`
  as the existing compose. Would preserve XLA's cheap in-envelope
  dispatch. Effort: comparable to stage-2b.

**Where TinyNN does win**: the benchmark vs. fp32 SGEMM at
comparable shapes (bench_tinynn_stage1.py) shows 3.7-5.4× speedup at
B ≥ 65k on the raw-PTX Dense kernel. That compute-side advantage is
real — it just isn't exposed by stage-2a because boundary crossings
dominate. The path to exposing it is stage-2b or JAX-FFI wrapping.
