"""M1 smoke test: hand-written mma.sync affine vs numpy reference.

Run with:
    python testing_notebooks/test_matmul_tc_d64.py
"""

import math
import numpy as np
import warp as wp

from jnp_bounds.warp_kernels.fused_neural_field_tc._matmul_tc_d64 import (
    launch_matmul_tc_d64,
    D_IN,
    D_OUT,
)


def _run(batch_size: int, rng):
    W_np = rng.standard_normal((D_OUT, D_IN)).astype(np.float16) * 0.1
    x_np = rng.standard_normal((D_IN, batch_size)).astype(np.float32) * 0.1
    b_np = rng.standard_normal((D_OUT,)).astype(np.float32) * 0.01

    W = wp.array(W_np, dtype=wp.float16)
    x = wp.array(x_np, dtype=wp.float32)
    b = wp.array(b_np, dtype=wp.float32)
    out = wp.zeros((D_OUT, batch_size), dtype=wp.float32)

    launch_matmul_tc_d64(W, x, b, out, batch_size)
    wp.synchronize()

    # reference: do the matmul in fp16×fp32 mixed to match the kernel's
    # fp16-in/fp32-accumulator path (keeps the comparison honest).
    W_f16_f32 = W_np.astype(np.float32)
    x_f16_cast = x_np.astype(np.float16).astype(np.float32)  # cast matches kernel
    ref = W_f16_f32 @ x_f16_cast + b_np[:, None]

    a = out.numpy()
    max_abs = float(np.max(np.abs(a - ref)))
    max_rel = float(np.max(np.abs(a - ref) / (np.abs(ref) + 1e-8)))
    print(
        f"batch={batch_size:>7}  max_abs={max_abs:.3e}  "
        f"max_rel={max_rel:.3e}  ref_norm={np.linalg.norm(ref):.3f}"
    )
    return max_abs


import pytest


def _current_gpu_arch():
    try:
        wp.init()
        dev = wp.get_device()
        return int(dev.arch) if dev.is_cuda else None
    except Exception:
        return None


pytestmark = pytest.mark.skipif(
    _current_gpu_arch() != 86,
    reason="matmul_tc_d64 kernel hardcoded to sm_86 (Ampere GA102); current "
           f"arch=sm_{_current_gpu_arch()}",
)


@pytest.mark.parametrize("batch_size", [32, 64, 256, 1024, 4096])
def test_matmul_tc_d64_against_fp16_reference(batch_size):
    """fp16 mma with fp32 accumulator vs fp16-cast numpy reference at d=64.

    The reference reproduces the kernel's fp16-on-load cast for `x` and
    fp16 storage for `W`, so this is a pure logic-bug check, not an
    fp16-quantization test. Tolerance 1e-2 is the fp32-accumulator floor
    for K=64; a wider error indicates a fragment/index bug, not noise.
    """
    wp.init()
    # Keep the seed inside the test for determinism (don't share rng
    # across parametrize cases — that couples them).
    rng = np.random.default_rng(0xD64 + batch_size)
    max_abs = _run(batch_size, rng)
    assert max_abs < 1e-2, f"batch={batch_size} failed: max_abs={max_abs}"


if __name__ == "__main__":
    wp.init()
    rng = np.random.default_rng(0)
    for bs in [32, 64, 256, 1024, 4096]:
        max_abs = _run(bs, rng)
        # fp16 mma with fp32 accumulator over K=64: expect ~8×eps_f16 ~= 8×1e-3
        # per product, but partial cancellation means empirical error
        # typically ~1e-3 range for |x|,|W| ~ 0.1.
        assert max_abs < 1e-2, f"batch={bs} failed: max_abs={max_abs}"
    print("OK")
