"""Fully-fused Taylor-bound forward kernels for a swish MLP (POC).

**Status: kept-for-reuse proof-of-concept, not on the main autobound
path.** The SIMT K_A/K_B/K_C kernels here fuse affine + arg_range +
primitive swish enclosure + compose + truncate into one Warp kernel per
MLP layer.  Verified correct (bit-exact against ``ipoly.compose_polynomials``
at fp32 + validated on 4000 sample points).

At ``d_hidden=256`` the SIMT per-thread 256-iteration affine loop can't
match the throughput of ``use_warp=True`` + cuBLAS affine, so these
kernels are **not** wired into ``ab.taylor_bounds``.  The production
speedup path uses the existing fused compose kernels (Group B):
``src/jnp_bounds/warp_kernels/compose_polynomials/fused_elementwise_compose_degree2.py``
triggered through ``TaylorEnclosureArithmetic.get_elementwise_fun``
(see Option A in ``testing_notebooks/notes_fused_autobounds.md``).

These kernels remain in-tree because they're likely to win again for:
  * small ``d_hidden`` (e.g. the ``fused_mlp_native.py`` tcnn setup);
  * a future ``wp.tile_matmul`` rewrite of K_B that replaces the SIMT
    affine with tensor-core GEMM while keeping the fused downstream;
  * correctness regression-testing of the compose-kernel convention
    (K_A uses the ``inner_real[dim - jj]`` indexing that matches
    ``ipoly.compose_polynomials``; the production
    ``fused_compose_inner_deg1`` kernel does NOT — pre-existing
    monomial-ordering inconsistency tracked separately).

See ``testing_notebooks/notes_fused_autobounds.md`` for design rationale,
benchmark numbers, and the Option A implementation plan.
"""

from jnp_bounds.warp_kernels.fused_neural_field.neural_field_forward import (
    fused_taylor_bounds_neural_field,
)

__all__ = ["fused_taylor_bounds_neural_field"]
