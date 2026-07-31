# Layout routing slice 1 benchmark comparison

Compared after-change results against step-1 GPU 6 baselines.

- Device selection: `CUDA_VISIBLE_DEVICES=6`
- Backend: JAX GPU
- Dtype: `float32`
- Precision mode: default
- Compile metric: compile + first run wall time
- Warm metric: median steady-state runtime after warmups

## Source artifacts

| suite | baseline | after |
|---|---|---|
| small | `benchmark_results/layout_routing_baseline_gpu6_small.json` | `benchmark_results/layout_routing_after_slice1_gpu6_small.json` |
| heavy d3/deg3/b1024 | `benchmark_results/layout_routing_baseline_gpu6_heavy_d3deg3_b1024.json` | `benchmark_results/layout_routing_after_slice1_gpu6_heavy_d3deg3_b1024.json` |

## Aggregate comparison

| suite | rows | warm median geomean ratio | compile geomean ratio | warm ratio range |
|---|---:|---:|---:|---:|
| small | 54 | 0.961x | 0.984x | 0.283x–1.112x |
| heavy d3/deg3/b1024 | 2 | 1.035x | 0.862x | 1.010x–1.062x |

## By operation

| operation | rows | warm median geomean ratio | compile geomean ratio | max warm ratio |
|---|---:|---:|---:|---:|
| metadata_create_degree_exponents_py | 18 | 0.995x | n/a | 1.034x |
| eval_jit | 18 | 0.989x | 0.953x | 1.112x |
| add_jit | 18 | 0.902x | 1.016x | 1.010x |
| integer_power2_jit | 1 | 1.010x | 1.005x | 1.010x |
| enclose_to_degree_minus1_jit | 1 | 1.062x | 0.740x | 1.062x |

## Largest warm-runtime increases

| suite | operation | dim | degree | batch | baseline warm median | after warm median | ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| small | eval_jit | 3 | 2 | 1 | 61.00 us | 67.82 us | 1.11x |
| heavy | enclose_to_degree_minus1_jit | 3 | 3 | 1024 | 84.85 us | 90.07 us | 1.06x |
| small | eval_jit | 1 | 1 | 1024 | 50.11 us | 52.37 us | 1.05x |
| small | eval_jit | 2 | 1 | 1024 | 53.43 us | 55.47 us | 1.04x |
| small | metadata_create_degree_exponents_py | 3 | 2 | 1024 | 1.49 us | 1.54 us | 1.03x |
| small | eval_jit | 3 | 2 | 1024 | 52.16 us | 53.82 us | 1.03x |

## Largest compile-time increases

| suite | operation | dim | degree | batch | baseline compile+first | after compile+first | ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| small | add_jit | 2 | 3 | 1024 | 26.7 ms | 31.6 ms | 1.19x |
| small | add_jit | 3 | 1 | 1024 | 25.9 ms | 30.5 ms | 1.18x |
| small | add_jit | 1 | 2 | 1 | 27.6 ms | 32.3 ms | 1.17x |
| small | eval_jit | 1 | 2 | 1 | 39.5 ms | 44.2 ms | 1.12x |
| small | add_jit | 3 | 2 | 1024 | 27.0 ms | 30.0 ms | 1.11x |
| small | add_jit | 2 | 1 | 1 | 30.7 ms | 33.5 ms | 1.09x |

## Check result

Focused GPU 6 check:

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src /system/apps/userenv/volkmann/jax_env/bin/python -m pytest \
  tests/unit/test_polynomial_layout.py \
  tests/unit/test_taylorbounds_misc.py \
  tests/unit/test_combinatorial_helpers.py -q
# 69 passed, 1 xfailed, 1 warning in 4.58s
```

## Interpretation

No material warm-runtime regression was observed for the first layout-routing slice. The main changed metadata path is essentially flat (`0.995x` warm geomean). JIT hot-path warm medians are flat to slightly faster overall for small cases (`0.961x` geomean), with the largest single warm increase at about `1.11x` on a ~60 us microbenchmark. Compile+first-run is also flat overall (`0.984x` small-suite geomean), with a few noisy per-case increases in `add_jit` up to `1.19x`.
