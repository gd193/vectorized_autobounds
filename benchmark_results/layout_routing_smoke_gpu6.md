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
| metadata_create_degree_exponents_py | 1 | 1 | float32 | 1 | 2 |  | 1328.532 | 5439245.473 |
