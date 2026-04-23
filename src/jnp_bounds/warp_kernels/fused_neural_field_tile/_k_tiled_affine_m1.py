"""Milestone 1: K-tiled affine (no compose). Validates the tile_matmul
K-tiling pattern end-to-end.

One kernel launch computes ``out = W @ x + b`` on a 2D grid of
``(d_out / BLOCK_M, batch / BLOCK_N)`` blocks. Inside each block, the
``acc`` tile is allocated ONCE and accumulated across a K-loop of
``d_in / BLOCK_K`` iterations — keeping shared memory bounded.

This is the shape/pattern we'll use as the backbone of K_A', K_B', K_C'.
"""

import warp as wp
import jax.numpy as jnp


def build_affine_k_tiled(
    batch_size: int,
    d_in: int,
    d_out: int,
    block_m: int = 32,
    block_n: int = 32,
    block_k: int = 32,
    jnp_dtype=jnp.float32,
    return_jax_ffi_flag: bool = True,
):
    """Returns a jax_callable that computes ``out = W @ x + b``.

    W   : (d_out, d_in)
    x   : (d_in,  batch_size)
    b   : (d_out,)
    out : (d_out, batch_size)  — in-place
    """
    wp_dtype = wp.dtype_from_jax(jnp_dtype)
    assert d_out % block_m == 0, f"d_out={d_out} not divisible by block_m={block_m}"
    assert batch_size % block_n == 0, f"batch={batch_size} not divisible by block_n={block_n}"
    assert d_in % block_k == 0, f"d_in={d_in} not divisible by block_k={block_k}"

    BLOCK_M = block_m
    BLOCK_N = block_n
    BLOCK_K = block_k
    NUM_K_CHUNKS = d_in // block_k

    NUM_M_CHUNKS = d_out // block_m
    NUM_B_CHUNKS = batch_size // block_n

    @wp.kernel(enable_backward=False, module="unique")
    def affine_kernel(
        W:   wp.array2d(dtype=wp_dtype),   # (d_out, d_in)
        x:   wp.array2d(dtype=wp_dtype),   # (d_in,  batch)
        b:   wp.array1d(dtype=wp_dtype),   # (d_out,)
        out: wp.array2d(dtype=wp_dtype),   # (d_out, batch)
    ):
        # 1D launch, launch_dim = NUM_M_CHUNKS * batch_size, block_dim = BLOCK_N.
        # Each block covers one (m_chunk, b_chunk) tile.
        tid = wp.tid()                          # global thread idx
        lane = tid % wp.static(BLOCK_N)         # 0..BLOCK_N-1
        b_idx = tid / wp.static(BLOCK_N) * wp.static(BLOCK_N) + lane  # restore
        # Block index = tid / BLOCK_N.  Decompose into (m_chunk, b_chunk):
        #   block_idx = m_chunk * NUM_B_CHUNKS + b_chunk
        block_idx = tid / wp.static(BLOCK_N)
        m_blk = block_idx / wp.static(NUM_B_CHUNKS)
        b_blk = block_idx % wp.static(NUM_B_CHUNKS)
        m_base = m_blk * wp.static(BLOCK_M)
        b_base = b_blk * wp.static(BLOCK_N)

        # K-tiled accumulator.  Start with a tile_zeros, then add each
        # K-chunk's product via tile_map(add).  (Warp's in-place
        # accumulator-mode tile_matmul had codegen problems; the
        # functional tile_map version compiles cleanly and the compiler
        # reuses shared memory across iterations since `acc` is a
        # single SSA variable we rebind.)
        acc = wp.tile_zeros(
            shape=(wp.static(BLOCK_M), wp.static(BLOCK_N)),
            dtype=wp_dtype,
        )
        for k_chunk in range(wp.static(NUM_K_CHUNKS)):
            k_base = k_chunk * wp.static(BLOCK_K)
            w_tile = wp.tile_load(
                W, shape=(wp.static(BLOCK_M), wp.static(BLOCK_K)),
                offset=(m_base, k_base),
            )
            x_tile = wp.tile_load(
                x, shape=(wp.static(BLOCK_K), wp.static(BLOCK_N)),
                offset=(k_base, b_base),
            )
            partial = wp.tile_matmul(w_tile, x_tile)
            acc = wp.tile_map(wp.add, acc, partial)

        y_vec = wp.untile(acc)

        # lane + b_base already computed above.
        b_out_col = b_base + lane

        for i in range(wp.static(BLOCK_M)):
            out[m_base + i, b_out_col] = y_vec[i] + b[m_base + i]

    affine_kernel.module.options["block_dim"] = block_n

    if return_jax_ffi_flag:
        from warp.jax_experimental.ffi import jax_callable

        # jax_callable expects a Python function with Warp-style annotations.
        def _launcher(
            W:   wp.array2d(dtype=wp_dtype),
            x:   wp.array2d(dtype=wp_dtype),
            b:   wp.array1d(dtype=wp_dtype),
            out: wp.array2d(dtype=wp_dtype),
        ):
            wp.launch(
                affine_kernel,
                dim=(d_out // block_m) * batch_size,  # 1D launch
                inputs=[W, x, b],
                outputs=[out],
                block_dim=block_n,
            )

        return jax_callable(
            _launcher,
            num_outputs=1,
            vmap_method='broadcast_all',
            in_out_argnames=['out'],
        )
    return affine_kernel
