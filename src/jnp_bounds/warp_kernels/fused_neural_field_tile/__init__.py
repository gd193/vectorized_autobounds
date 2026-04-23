"""Tile-matmul fused per-layer Taylor-bound kernels for swish MLP.

Successor to ``fused_neural_field``: replaces the per-thread SIMT affine
loop with ``wp.tile_matmul`` (tensor cores + coalesced shared-mem tiles)
while keeping the arg_range + primitive swish + compose pipeline
register-resident after ``wp.untile``.

See ``/system/user/volkmann/.claude/plans/abstract-crafting-ritchie.md``
for the full design + dataflow comparison.
"""
