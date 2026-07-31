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
| metadata_create_degree_exponents_py | 1 | 1 | float32 | 1 | 2 |  | 1.577 | 49.059 |
| eval_jit | 1 | 1 | float32 | 1 | 2 | 46.362 | 52.452 | 53.434 |
| add_jit | 1 | 1 | float32 | 1 | 2 | 25.316 | 55.576 | 55.725 |
| metadata_create_degree_exponents_py | 1 | 2 | float32 | 1 | 3 |  | 1.567 | 7.084 |
| eval_jit | 1 | 2 | float32 | 1 | 3 | 44.207 | 50.054 | 50.867 |
| add_jit | 1 | 2 | float32 | 1 | 3 | 32.309 | 55.041 | 55.435 |
| metadata_create_degree_exponents_py | 1 | 3 | float32 | 1 | 4 |  | 1.622 | 5.457 |
| eval_jit | 1 | 3 | float32 | 1 | 4 | 42.052 | 48.581 | 49.071 |
| add_jit | 1 | 3 | float32 | 1 | 4 | 25.623 | 53.028 | 53.638 |
| metadata_create_degree_exponents_py | 2 | 1 | float32 | 1 | 3 |  | 1.523 | 5.812 |
| eval_jit | 2 | 1 | float32 | 1 | 3 | 115.889 | 53.083 | 53.743 |
| add_jit | 2 | 1 | float32 | 1 | 3 | 33.536 | 54.900 | 54.935 |
| metadata_create_degree_exponents_py | 2 | 2 | float32 | 1 | 6 |  | 1.602 | 6.296 |
| eval_jit | 2 | 2 | float32 | 1 | 6 | 116.289 | 52.196 | 52.870 |
| add_jit | 2 | 2 | float32 | 1 | 6 | 27.313 | 52.592 | 53.505 |
| metadata_create_degree_exponents_py | 2 | 3 | float32 | 1 | 10 |  | 1.642 | 7.072 |
| eval_jit | 2 | 3 | float32 | 1 | 10 | 181.700 | 55.141 | 55.980 |
| add_jit | 2 | 3 | float32 | 1 | 10 | 26.396 | 54.565 | 54.311 |
| metadata_create_degree_exponents_py | 3 | 1 | float32 | 1 | 4 |  | 1.532 | 5.722 |
| eval_jit | 3 | 1 | float32 | 1 | 4 | 92.137 | 57.980 | 58.618 |
| add_jit | 3 | 1 | float32 | 1 | 4 | 25.531 | 54.530 | 55.318 |
| metadata_create_degree_exponents_py | 3 | 2 | float32 | 1 | 10 |  | 1.537 | 5.834 |
| eval_jit | 3 | 2 | float32 | 1 | 10 | 122.985 | 67.823 | 67.270 |
| add_jit | 3 | 2 | float32 | 1 | 10 | 25.864 | 55.486 | 55.812 |
| metadata_create_degree_exponents_py | 3 | 3 | float32 | 1 | 20 |  | 1.647 | 6.667 |
| eval_jit | 3 | 3 | float32 | 1 | 20 | 251.538 | 54.229 | 58.353 |
| add_jit | 3 | 3 | float32 | 1 | 20 | 28.157 | 52.853 | 53.688 |
| metadata_create_degree_exponents_py | 1 | 1 | float32 | 1024 | 2 |  | 1.597 | 1.859 |
| eval_jit | 1 | 1 | float32 | 1024 | 2 | 38.375 | 52.372 | 53.188 |
| add_jit | 1 | 1 | float32 | 1024 | 2 | 28.993 | 55.371 | 56.193 |
| metadata_create_degree_exponents_py | 1 | 2 | float32 | 1024 | 3 |  | 1.612 | 1.977 |
| eval_jit | 1 | 2 | float32 | 1024 | 3 | 42.319 | 50.550 | 51.253 |
| add_jit | 1 | 2 | float32 | 1024 | 3 | 30.085 | 52.367 | 53.603 |
| metadata_create_degree_exponents_py | 1 | 3 | float32 | 1024 | 4 |  | 1.612 | 2.026 |
| eval_jit | 1 | 3 | float32 | 1024 | 4 | 44.198 | 50.089 | 51.017 |
| add_jit | 1 | 3 | float32 | 1024 | 4 | 24.323 | 54.570 | 54.618 |
| metadata_create_degree_exponents_py | 2 | 1 | float32 | 1024 | 3 |  | 1.532 | 1.741 |
| eval_jit | 2 | 1 | float32 | 1024 | 3 | 59.705 | 55.466 | 55.662 |
| add_jit | 2 | 1 | float32 | 1024 | 3 | 30.703 | 55.677 | 55.661 |
| metadata_create_degree_exponents_py | 2 | 2 | float32 | 1024 | 6 |  | 1.593 | 1.901 |
| eval_jit | 2 | 2 | float32 | 1024 | 6 | 78.588 | 54.269 | 55.866 |
| add_jit | 2 | 2 | float32 | 1024 | 6 | 25.696 | 56.427 | 56.767 |
| metadata_create_degree_exponents_py | 2 | 3 | float32 | 1024 | 10 |  | 1.608 | 1.948 |
| eval_jit | 2 | 3 | float32 | 1024 | 10 | 117.471 | 57.139 | 57.619 |
| add_jit | 2 | 3 | float32 | 1024 | 10 | 31.621 | 54.359 | 55.033 |
| metadata_create_degree_exponents_py | 3 | 1 | float32 | 1024 | 4 |  | 1.522 | 1.733 |
| eval_jit | 3 | 1 | float32 | 1024 | 4 | 118.716 | 56.498 | 57.161 |
| add_jit | 3 | 1 | float32 | 1024 | 4 | 30.476 | 55.866 | 56.188 |
| metadata_create_degree_exponents_py | 3 | 2 | float32 | 1024 | 10 |  | 1.542 | 1.762 |
| eval_jit | 3 | 2 | float32 | 1024 | 10 | 213.011 | 53.824 | 57.218 |
| add_jit | 3 | 2 | float32 | 1024 | 10 | 29.969 | 54.089 | 54.576 |
| metadata_create_degree_exponents_py | 3 | 3 | float32 | 1024 | 20 |  | 1.593 | 1.953 |
| eval_jit | 3 | 3 | float32 | 1024 | 20 | 378.778 | 55.856 | 58.945 |
| add_jit | 3 | 3 | float32 | 1024 | 20 | 28.333 | 55.772 | 55.946 |
