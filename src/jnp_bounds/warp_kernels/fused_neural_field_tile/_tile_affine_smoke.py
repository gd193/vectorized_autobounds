"""Smoke-test kernel: pure tile_matmul affine, no compose.

Validates the Warp tile API end-to-end in our build setup before
committing to the full K_B' structure.

Block-level pattern mirrors ``mlp_example/tiled_images_mlp.py``:
    dim       = batch_size   (each thread = one batch element)
    block_dim = BLOCK_N       (= 32; tile N axis must equal block_dim)

Inside the kernel, ``wp.tile_load`` is called with block-level offsets
(all threads in a block use the same offset, so the read is cooperative
and coalesced).  The computed ``W @ x`` tile has shape ``(BLOCK_M,
BLOCK_N)`` after each matmul; ``wp.untile`` hands each thread a
``vec<BLOCK_M>`` containing its batch element's BLOCK_M output features.
"""

import warp as wp
import jax.numpy as jnp


def build_tile_affine_smoke(
    batch_size: int,
    d_in: int,
    d_out: int,
    block_n: int,
    block_m: int,
    jnp_dtype=jnp.float32,
    return_jax_ffi_flag: bool = True,
):
    """Returns a kernel computing ``out = W @ x`` (one slot).

    W : (d_out, d_in)
    x : (d_in, batch_size)
    out : (d_out, batch_size)   in-place

    Constraints:
        - d_out % block_m == 0
        - batch_size % block_n == 0
    """
    wp_dtype = wp.dtype_from_jax(jnp_dtype)
    assert d_out % block_m == 0, f"d_out={d_out} not divisible by block_m={block_m}"
    assert batch_size % block_n == 0, f"batch_size={batch_size} not divisible by block_n={block_n}"

    D_IN = d_in
    BLOCK_N = block_n
    BLOCK_M = block_m
    NUM_M_CHUNKS = d_out // block_m

    @wp.kernel(enable_backward=False, module="unique")
    def affine_kernel(
        W:   wp.array2d(dtype=wp_dtype),   # (d_out, d_in)
        x:   wp.array2d(dtype=wp_dtype),   # (d_in, batch)
        out: wp.array2d(dtype=wp_dtype),   # (d_out, batch)
    ):
        # tid == global batch index (one thread per batch element)
        b_idx = wp.tid()
        # Block-level batch offset (constant across threads within a block)
        b_base = (b_idx / wp.static(BLOCK_N)) * wp.static(BLOCK_N)

        for m_chunk in range(wp.static(NUM_M_CHUNKS)):
            m_base = m_chunk * wp.static(BLOCK_M)

            # Cooperative loads — every thread in the block calls these with
            # the same offset, so they pull shared tiles from HBM.
            w_tile = wp.tile_load(
                W, shape=(wp.static(BLOCK_M), wp.static(D_IN)),
                offset=(m_base, 0),
            )
            x_tile = wp.tile_load(
                x, shape=(wp.static(D_IN), wp.static(BLOCK_N)),
                offset=(0, b_base),
            )

            y_tile = wp.tile_matmul(w_tile, x_tile)          # (BLOCK_M, BLOCK_N)
            y_vec = wp.untile(y_tile)                         # per-thread vec<BLOCK_M>

            # Each thread writes its column's BLOCK_M outputs back to HBM.
            for i in range(wp.static(BLOCK_M)):
                out[m_base + i, b_idx] = y_vec[i]

    # Tile ops require block_dim = tile_N.  jax_kernel hard-codes
    # block_dim=256 in its internal wp.launch call (ffi.py line 1280),
    # which breaks tile kernels that need a smaller block_dim.  Work
    # around by going through jax_callable with a hand-written wrapper
    # that launches with the correct block_dim.
    affine_kernel.module.options["block_dim"] = block_n
    wp_dtype = wp.dtype_from_jax(jnp_dtype)

    if return_jax_ffi_flag:
        from warp.jax_experimental.ffi import jax_callable

        def _wrapper(
            W:   wp.array2d(dtype=wp_dtype),
            x:   wp.array2d(dtype=wp_dtype),
            out: wp.array2d(dtype=wp_dtype),
        ):
            wp.launch(
                affine_kernel,
                dim=batch_size,
                inputs=[W, x],
                outputs=[out],
                block_dim=block_n,
            )

        return jax_callable(
            _wrapper,
            num_outputs=1,
            vmap_method='broadcast_all',
            in_out_argnames=['out'],
        )
    return affine_kernel
