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
| integer_power2_jit | 3 | 3 | float32 | 1024 | 20 | 20184.826 | 471.462 | 471.288 |
| enclose_to_degree_minus1_jit | 3 | 3 | float32 | 1024 | 20 | 664.045 | 90.068 | 90.832 |
