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
| metadata_create_degree_exponents_py | 1 | 1 | float32 | 1 | 2 |  | 1.683 | 53.804 |
| eval_jit | 1 | 1 | float32 | 1 | 2 | 48.268 | 56.223 | 57.024 |
| add_jit | 1 | 1 | float32 | 1 | 2 | 28.281 | 57.479 | 58.375 |
| metadata_create_degree_exponents_py | 1 | 2 | float32 | 1 | 3 |  | 1.672 | 7.854 |
| eval_jit | 1 | 2 | float32 | 1 | 3 | 39.499 | 52.412 | 53.296 |
| add_jit | 1 | 2 | float32 | 1 | 3 | 27.633 | 58.170 | 59.305 |
| metadata_create_degree_exponents_py | 1 | 3 | float32 | 1 | 4 |  | 1.682 | 5.995 |
| eval_jit | 1 | 3 | float32 | 1 | 4 | 47.227 | 52.878 | 53.599 |
| add_jit | 1 | 3 | float32 | 1 | 4 | 26.221 | 58.550 | 58.778 |
| metadata_create_degree_exponents_py | 2 | 1 | float32 | 1 | 3 |  | 1.637 | 6.120 |
| eval_jit | 2 | 1 | float32 | 1 | 3 | 119.306 | 54.926 | 55.785 |
| add_jit | 2 | 1 | float32 | 1 | 3 | 30.699 | 56.998 | 57.673 |
| metadata_create_degree_exponents_py | 2 | 2 | float32 | 1 | 6 |  | 1.622 | 7.821 |
| eval_jit | 2 | 2 | float32 | 1 | 6 | 135.677 | 55.136 | 75.412 |
| add_jit | 2 | 2 | float32 | 1 | 6 | 31.497 | 56.573 | 56.785 |
| metadata_create_degree_exponents_py | 2 | 3 | float32 | 1 | 10 |  | 1.597 | 7.445 |
| eval_jit | 2 | 3 | float32 | 1 | 10 | 174.299 | 57.284 | 58.615 |
| add_jit | 2 | 3 | float32 | 1 | 10 | 25.508 | 57.133 | 58.076 |
| metadata_create_degree_exponents_py | 3 | 1 | float32 | 1 | 4 |  | 1.512 | 6.327 |
| eval_jit | 3 | 1 | float32 | 1 | 4 | 89.991 | 58.340 | 59.376 |
| add_jit | 3 | 1 | float32 | 1 | 4 | 24.058 | 56.643 | 57.372 |
| metadata_create_degree_exponents_py | 3 | 2 | float32 | 1 | 10 |  | 1.542 | 5.933 |
| eval_jit | 3 | 2 | float32 | 1 | 10 | 128.434 | 60.998 | 62.118 |
| add_jit | 3 | 2 | float32 | 1 | 10 | 25.650 | 56.432 | 56.791 |
| metadata_create_degree_exponents_py | 3 | 3 | float32 | 1 | 20 |  | 1.637 | 7.504 |
| eval_jit | 3 | 3 | float32 | 1 | 20 | 254.618 | 56.047 | 56.580 |
| add_jit | 3 | 3 | float32 | 1 | 20 | 26.828 | 55.987 | 56.157 |
| metadata_create_degree_exponents_py | 1 | 1 | float32 | 1024 | 2 |  | 1.582 | 1.999 |
| eval_jit | 1 | 1 | float32 | 1024 | 2 | 42.219 | 50.113 | 51.146 |
| add_jit | 1 | 1 | float32 | 1024 | 2 | 28.417 | 56.437 | 56.567 |
| metadata_create_degree_exponents_py | 1 | 2 | float32 | 1024 | 3 |  | 1.577 | 2.053 |
| eval_jit | 1 | 2 | float32 | 1024 | 3 | 49.438 | 51.110 | 52.013 |
| add_jit | 1 | 2 | float32 | 1024 | 3 | 37.415 | 185.159 | 220.880 |
| metadata_create_degree_exponents_py | 1 | 3 | float32 | 1024 | 4 |  | 1.587 | 1.971 |
| eval_jit | 1 | 3 | float32 | 1024 | 4 | 48.138 | 50.374 | 51.213 |
| add_jit | 1 | 3 | float32 | 1024 | 4 | 26.984 | 55.506 | 56.196 |
| metadata_create_degree_exponents_py | 2 | 1 | float32 | 1024 | 3 |  | 1.508 | 1.719 |
| eval_jit | 2 | 1 | float32 | 1024 | 3 | 63.196 | 53.428 | 54.017 |
| add_jit | 2 | 1 | float32 | 1024 | 3 | 29.971 | 55.391 | 56.147 |
| metadata_create_degree_exponents_py | 2 | 2 | float32 | 1024 | 6 |  | 1.582 | 1.940 |
| eval_jit | 2 | 2 | float32 | 1024 | 6 | 79.891 | 54.059 | 55.332 |
| add_jit | 2 | 2 | float32 | 1024 | 6 | 26.207 | 55.892 | 57.012 |
| metadata_create_degree_exponents_py | 2 | 3 | float32 | 1024 | 10 |  | 1.587 | 1.964 |
| eval_jit | 2 | 3 | float32 | 1024 | 10 | 130.008 | 57.634 | 58.520 |
| add_jit | 2 | 3 | float32 | 1024 | 10 | 26.681 | 56.543 | 57.098 |
| metadata_create_degree_exponents_py | 3 | 1 | float32 | 1024 | 4 |  | 1.487 | 1.710 |
| eval_jit | 3 | 1 | float32 | 1024 | 4 | 133.330 | 56.677 | 58.050 |
| add_jit | 3 | 1 | float32 | 1024 | 4 | 25.870 | 57.033 | 57.618 |
| metadata_create_degree_exponents_py | 3 | 2 | float32 | 1024 | 10 |  | 1.492 | 1.691 |
| eval_jit | 3 | 2 | float32 | 1024 | 10 | 223.345 | 52.161 | 52.900 |
| add_jit | 3 | 2 | float32 | 1024 | 10 | 27.010 | 56.983 | 57.369 |
| metadata_create_degree_exponents_py | 3 | 3 | float32 | 1024 | 20 |  | 1.632 | 1.910 |
| eval_jit | 3 | 3 | float32 | 1024 | 20 | 368.087 | 56.928 | 58.331 |
| add_jit | 3 | 3 | float32 | 1024 | 20 | 27.526 | 56.207 | 56.668 |
