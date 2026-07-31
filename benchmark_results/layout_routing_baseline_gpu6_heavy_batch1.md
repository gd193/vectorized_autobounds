# Polynomial layout routing baseline

## Metadata

- **cuda_visible_devices**: `6`
- **default_backend**: `gpu`
- **devices**: `['cuda:0']`
- **jax_version**: `0.9.2`
- **jaxlib_version**: `0.9.2`
- **warp_version**: `1.12.0`
- **jax_enable_x64**: `False`

## Results

| op | dim | deg | dtype | batch | coeffs | compile+first ms | warm median us | warm mean us |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| integer_power2_jit | 1 | 1 | float32 | 1 | 2 | 23240.961 | 57.323 | 58.183 |
| enclose_to_degree_minus1_jit | 1 | 1 | float32 | 1 | 2 | 89.451 | 53.583 | 54.360 |
| integer_power2_jit | 1 | 2 | float32 | 1 | 3 | 193.518 | 53.969 | 54.628 |
| enclose_to_degree_minus1_jit | 1 | 2 | float32 | 1 | 3 | 198.213 | 58.100 | 59.000 |
| integer_power2_jit | 1 | 3 | float32 | 1 | 4 | 286.259 | 62.465 | 66.734 |
| enclose_to_degree_minus1_jit | 1 | 3 | float32 | 1 | 4 | 102.127 | 54.826 | 55.747 |
| integer_power2_jit | 2 | 1 | float32 | 1 | 3 | 197.658 | 66.171 | 64.542 |
| enclose_to_degree_minus1_jit | 2 | 1 | float32 | 1 | 3 | 127.021 | 58.886 | 58.934 |
| integer_power2_jit | 2 | 2 | float32 | 1 | 6 | 720.499 | 95.306 | 95.529 |
| enclose_to_degree_minus1_jit | 2 | 2 | float32 | 1 | 6 | 345.900 | 66.291 | 66.740 |
| integer_power2_jit | 2 | 3 | float32 | 1 | 10 | 2446.332 | 167.309 | 167.998 |
| enclose_to_degree_minus1_jit | 2 | 3 | float32 | 1 | 10 | 257.529 | 66.556 | 67.426 |
| integer_power2_jit | 3 | 1 | float32 | 1 | 4 | 293.689 | 61.640 | 66.951 |
| enclose_to_degree_minus1_jit | 3 | 1 | float32 | 1 | 4 | 168.766 | 55.436 | 55.302 |
| integer_power2_jit | 3 | 2 | float32 | 1 | 10 | 2546.370 | 163.128 | 164.276 |
| enclose_to_degree_minus1_jit | 3 | 2 | float32 | 1 | 10 | 381.944 | 1254.590 | 1255.275 |
| integer_power2_jit | 3 | 3 | float32 | 1 | 20 | 17621.278 | 483.578 | 482.942 |
| enclose_to_degree_minus1_jit | 3 | 3 | float32 | 1 | 20 | 513.943 | 82.403 | 84.459 |
