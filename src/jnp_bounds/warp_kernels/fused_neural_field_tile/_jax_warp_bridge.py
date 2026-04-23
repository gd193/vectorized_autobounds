"""Thin JAX ↔ Warp bridge for kernels that need a custom ``block_dim``.

The stock ``warp.jax_experimental.ffi.jax_kernel`` path hard-codes
``block_dim=256`` when it invokes ``wp.launch``, which is incompatible
with ``wp.tile_matmul`` kernels that need ``block_dim`` matched to the
tile N dimension.  This bridge wraps a Warp kernel as a JAX
``pure_callback`` so we control ``block_dim`` explicitly.

The cost: we skip the JAX FFI's input/output aliasing (outputs are
allocated fresh each call).  For small launches this is the right
trade-off; for large batched workloads the launch overhead is dwarfed
by the matmul time.
"""

from typing import Callable, Sequence, Tuple

import jax
import jax.numpy as jnp
import warp as wp


def make_jax_callback(
    kernel,
    launch_dim: int,
    block_dim: int,
    output_shapes: Sequence[Tuple[int, ...]],
    output_dtypes: Sequence,
) -> Callable:
    """Wrap a Warp kernel as a ``jax.pure_callback`` that launches with
    an explicit ``block_dim``.

    Args:
        kernel: A ``@wp.kernel``-decorated function.
        launch_dim: Number of threads in the 1D grid (passed as ``dim`` to wp.launch).
        block_dim: Threads per block (must match the kernel's tile N dim).
        output_shapes: Shapes of the output arrays.
        output_dtypes: JAX dtypes of the output arrays.

    Returns:
        A callable ``fn(*inputs) -> tuple_of_outputs`` suitable for use
        inside a jitted JAX function.  Inputs and outputs are JAX arrays.
    """
    result_shapes = tuple(
        jax.ShapeDtypeStruct(shape=s, dtype=d)
        for s, d in zip(output_shapes, output_dtypes)
    )

    def _host_fn(*jax_inputs):
        # Materialise JAX inputs to numpy, then build Warp arrays on the
        # active device.
        import numpy as np
        wp_inputs = [
            wp.from_numpy(
                np.asarray(jnp.asarray(inp)),
                dtype=wp.dtype_from_jax(inp.dtype),
            )
            for inp in jax_inputs
        ]
        wp_outputs = [
            wp.zeros(shape, dtype=wp.dtype_from_jax(dtype))
            for shape, dtype in zip(output_shapes, output_dtypes)
        ]
        wp.launch(
            kernel, dim=launch_dim,
            inputs=wp_inputs, outputs=wp_outputs,
            block_dim=block_dim,
        )
        wp.synchronize()
        return tuple(jnp.asarray(o.numpy()) for o in wp_outputs)

    def _jax_fn(*inputs):
        return jax.pure_callback(_host_fn, result_shapes, *inputs)

    return _jax_fn
