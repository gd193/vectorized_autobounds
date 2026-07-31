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
| add_jit | 1 | 1 | float32 | 1 | 2 | 25.180 | 53.313 | 53.803 |
| add_jit | 1 | 2 | float32 | 1 | 3 | 32.901 | 52.838 | 53.148 |
| add_jit | 1 | 3 | float32 | 1 | 4 | 26.683 | 53.142 | 53.433 |
| add_jit | 2 | 1 | float32 | 1 | 3 | 29.300 | 52.712 | 53.542 |
| add_jit | 2 | 2 | float32 | 1 | 6 | 23.957 | 52.788 | 53.429 |
| add_jit | 2 | 3 | float32 | 1 | 10 | 26.188 | 52.908 | 53.203 |
| add_jit | 3 | 1 | float32 | 1 | 4 | 26.927 | 52.522 | 53.141 |
| add_jit | 3 | 2 | float32 | 1 | 10 | 25.608 | 51.831 | 52.332 |
| add_jit | 3 | 3 | float32 | 1 | 20 | 25.806 | 52.698 | 53.157 |
| add_jit | 1 | 1 | float32 | 1024 | 2 | 26.453 | 53.002 | 53.576 |
| add_jit | 1 | 2 | float32 | 1024 | 3 | 32.262 | 52.882 | 53.960 |
| add_jit | 1 | 3 | float32 | 1024 | 4 | 26.592 | 52.758 | 53.084 |
| add_jit | 2 | 1 | float32 | 1024 | 3 | 31.220 | 51.741 | 52.641 |
| add_jit | 2 | 2 | float32 | 1024 | 6 | 24.412 | 52.857 | 53.504 |
| add_jit | 2 | 3 | float32 | 1024 | 10 | 25.335 | 52.497 | 53.216 |
| add_jit | 3 | 1 | float32 | 1024 | 4 | 23.848 | 52.156 | 53.072 |
| add_jit | 3 | 2 | float32 | 1024 | 10 | 24.233 | 52.307 | 53.153 |
| add_jit | 3 | 3 | float32 | 1024 | 20 | 26.824 | 52.317 | 53.138 |
