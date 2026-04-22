"""Fused MLP forward kernel using @wp.func_native.

Single-kernel, single-launch forward pass for the coordinate-MLP from
``tiled_images_mlp.py``.  Weights live in shared memory (loaded once per
block); activations live in per-thread registers between layers.  There is
zero shared-memory traffic for activations and a single kernel launch for
the full pipeline.

Approach: pure SIMT (no tensor cores).  One CUDA thread per batch element,
128 threads per block (4 warps).  For the small 32×32 matrices in use, the
SIMT approach delivers high occupancy without the PTX-fragment-layout risk
of an mma-based implementation.
"""

import math

import numpy as np
import warp as wp

# ── architecture constants (must match tiled_images_mlp.py) ─────────
NUM_FREQ = 8
DIM_IN = 4 * NUM_FREQ          # 32
DIM_HID = 32
DIM_OUT = 3
IMG_WIDTH = 512
IMG_HEIGHT = 512

BLOCK_DIM = 128                # 4 warps per block
WEIGHTS_PER_LAYER = DIM_HID * DIM_IN  # 32*32 = 1024

dtype = wp.float16

# ── native CUDA snippet ────────────────────────────────────────────
# Each thread computes one batch element through all 4 layers.
# Weights are loaded cooperatively by the 128 threads of a block.
#
# Note: Warp wraps every kernel body in a grid-stride loop; when the
# launch dim equals total_threads exactly, each thread executes the
# body once (which is what we want for correctness of the cooperative
# __syncthreads() pattern).

_FUSED_MLP_SNIPPET = r"""
    // Use wp::half throughout; NVRTC has no __half without cuda_fp16.h and
    // Warp's NVRTC build defines WP_NO_CRT, so we stick to wp:: types.
    // wp::half_to_float / wp::float_to_half lower to cvt.f32.f16 / cvt.rn.f16.f32,
    // i.e. the same hardware path as __half2float / __float2half.
    const wp::half* w0_ptr = w0.data;
    const wp::half* w1_ptr = w1.data;
    const wp::half* w2_ptr = w2.data;
    const wp::half* w3_ptr = w3.data;
    const wp::half* b0_ptr = b0.data;
    const wp::half* b1_ptr = b1.data;
    const wp::half* b2_ptr = b2.data;
    const wp::half* b3_ptr = b3.data;

    // Shared-memory staging for weights.  8.2 KB total.
    __shared__ wp::half smem_w0[32 * 32];
    __shared__ wp::half smem_w1[32 * 32];
    __shared__ wp::half smem_w2[32 * 32];
    __shared__ wp::half smem_w3[3 * 32];
    __shared__ wp::half smem_b0[32];
    __shared__ wp::half smem_b1[32];
    __shared__ wp::half smem_b2[32];
    __shared__ wp::half smem_b3[3];

    const int t = threadIdx.x;   // 0..127

    // Cooperative weight load: 1024 elements per matrix / 128 threads = 8 elems/thread.
    // Stride-block pattern gives fully coalesced 128-thread loads.
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int idx = i * 128 + t;
        smem_w0[idx] = w0_ptr[idx];
        smem_w1[idx] = w1_ptr[idx];
        smem_w2[idx] = w2_ptr[idx];
    }
    // w3: 96 elements.
    if (t < 96) {
        smem_w3[t] = w3_ptr[t];
    }
    // Biases: 32 + 32 + 32 + 3 = 99 elements.
    if (t < 32) {
        smem_b0[t] = b0_ptr[t];
        smem_b1[t] = b1_ptr[t];
        smem_b2[t] = b2_ptr[t];
    }
    if (t < 3) {
        smem_b3[t] = b3_ptr[t];
    }
    __syncthreads();

    // Out-of-range threads: still participated in the cooperative load and
    // syncthreads above, but must not read encoding / write output.
    if (tid >= batch_size) {
        return;
    }

    // Load this thread's encoding column into registers (as float, since
    // the inner math is done in fp32 anyway).
    // encoding layout: (DIM_IN, batch) row-major → strides[0] is bytes per row.
    const int enc_row_stride = encoding.strides[0] / (int)sizeof(wp::half);
    const wp::half* enc_ptr = encoding.data;

    float z[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        z[i] = wp::half_to_float(enc_ptr[i * enc_row_stride + tid]);
    }

    // Three hidden layers: z' = relu(W @ z + b), DIM_HID = DIM_IN = 32.
    float z_next[32];

    #pragma unroll
    for (int layer = 0; layer < 3; layer++) {
        const wp::half* w_smem = (layer == 0) ? smem_w0
                               : (layer == 1) ? smem_w1 : smem_w2;
        const wp::half* b_smem = (layer == 0) ? smem_b0
                               : (layer == 1) ? smem_b1 : smem_b2;

        #pragma unroll
        for (int n = 0; n < 32; n++) {
            float acc = wp::half_to_float(b_smem[n]);
            #pragma unroll
            for (int k = 0; k < 32; k++) {
                acc += wp::half_to_float(w_smem[n * 32 + k]) * z[k];
            }
            z_next[n] = fmaxf(acc, 0.0f);
        }
        #pragma unroll
        for (int n = 0; n < 32; n++) {
            z[n] = z_next[n];
        }
    }

    // Output layer: 3 neurons, DIM_HID inputs, relu, fp32 output.
    float out_vals[3];
    #pragma unroll
    for (int n = 0; n < 3; n++) {
        float acc = wp::half_to_float(smem_b3[n]);
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            acc += wp::half_to_float(smem_w3[n * 32 + k]) * z[k];
        }
        out_vals[n] = fmaxf(acc, 0.0f);
    }

    // Write output: out layout (DIM_OUT, batch) row-major.
    const int out_row_stride = out.strides[0] / (int)sizeof(float);
    float* out_ptr = out.data;
    #pragma unroll
    for (int n = 0; n < 3; n++) {
        out_ptr[n * out_row_stride + tid] = out_vals[n];
    }
"""


@wp.func_native(_FUSED_MLP_SNIPPET)
def _fused_mlp_native(
    w0: wp.array2d(dtype=dtype), b0: wp.array2d(dtype=dtype),
    w1: wp.array2d(dtype=dtype), b1: wp.array2d(dtype=dtype),
    w2: wp.array2d(dtype=dtype), b2: wp.array2d(dtype=dtype),
    w3: wp.array2d(dtype=dtype), b3: wp.array2d(dtype=dtype),
    encoding: wp.array2d(dtype=dtype),
    out: wp.array2d(dtype=float),
    batch_size: int,
    tid: int,
):  # fmt: skip
    ...


# ── Warp kernel: positional encoding + fused MLP call ──────────────

@wp.kernel
def fused_mlp_kernel(
    indices: wp.array(dtype=int),
    w0: wp.array2d(dtype=dtype), b0: wp.array2d(dtype=dtype),
    w1: wp.array2d(dtype=dtype), b1: wp.array2d(dtype=dtype),
    w2: wp.array2d(dtype=dtype), b2: wp.array2d(dtype=dtype),
    w3: wp.array2d(dtype=dtype), b3: wp.array2d(dtype=dtype),
    encoding_scratch: wp.array2d(dtype=dtype),
    out: wp.array2d(dtype=float),
    batch_size: int,
):
    tid = wp.tid()
    if tid < batch_size:
        linear = indices[tid]
        row = linear / IMG_WIDTH
        col = linear % IMG_WIDTH
        x = (float(row) / float(IMG_WIDTH) - 0.5) * 2.0
        y = (float(col) / float(IMG_HEIGHT) - 0.5) * 2.0

        for s in range(NUM_FREQ):
            scale = wp.pow(2.0, float(s)) * wp.pi
            encoding_scratch[s * 4 + 0, tid] = dtype(wp.sin(x * scale))
            encoding_scratch[s * 4 + 1, tid] = dtype(wp.cos(x * scale))
            encoding_scratch[s * 4 + 2, tid] = dtype(wp.sin(y * scale))
            encoding_scratch[s * 4 + 3, tid] = dtype(wp.cos(y * scale))

    # Syncs across the block, then all threads cooperatively run the MLP.
    _fused_mlp_native(
        w0, b0, w1, b1, w2, b2, w3, b3,
        encoding_scratch, out, batch_size, tid,
    )


# ── Python launch wrapper ──────────────────────────────────────────

def launch_fused_mlp(
    indices: wp.array,
    weights: list,          # [w0, b0, w1, b1, w2, b2, w3, b3]
    encoding_scratch: wp.array,
    out: wp.array,
    batch_size: int,
):
    """Launch the fused MLP forward kernel.

    batch_size must be a multiple of BLOCK_DIM (128) for correctness
    of the cooperative shared-memory pattern — if rounding is needed
    use the ``padded_launch_size`` helper below.
    """
    launch_dim = padded_launch_size(batch_size)
    wp.launch(
        fused_mlp_kernel,
        dim=[launch_dim],
        inputs=[indices, *weights, encoding_scratch, out, batch_size],
        block_dim=BLOCK_DIM,
    )


def padded_launch_size(batch_size: int) -> int:
    """Round batch_size up to the next multiple of BLOCK_DIM."""
    return ((batch_size + BLOCK_DIM - 1) // BLOCK_DIM) * BLOCK_DIM


# ── standalone correctness check ───────────────────────────────────

def _numpy_reference(
    indices_np: np.ndarray, weights_np: list, encoding_np: np.ndarray
) -> np.ndarray:
    """NumPy reference MLP forward for cross-checking the fused kernel."""
    w0, b0, w1, b1, w2, b2, w3, b3 = weights_np
    z = encoding_np.astype(np.float32)          # (DIM_IN, B)
    for w, b in [(w0, b0), (w1, b1), (w2, b2)]:
        z = np.maximum(w.astype(np.float32) @ z + b.astype(np.float32), 0.0)
    out = np.maximum(w3.astype(np.float32) @ z + b3.astype(np.float32), 0.0)
    return out


def _numpy_positional_encoding(indices_np: np.ndarray) -> np.ndarray:
    row = (indices_np // IMG_WIDTH).astype(np.float32)
    col = (indices_np % IMG_WIDTH).astype(np.float32)
    x = (row / IMG_WIDTH - 0.5) * 2.0
    y = (col / IMG_HEIGHT - 0.5) * 2.0
    enc = np.zeros((DIM_IN, indices_np.size), dtype=np.float16)
    for s in range(NUM_FREQ):
        scale = (2.0 ** s) * math.pi
        enc[s * 4 + 0] = np.sin(x * scale)
        enc[s * 4 + 1] = np.cos(x * scale)
        enc[s * 4 + 2] = np.sin(y * scale)
        enc[s * 4 + 3] = np.cos(y * scale)
    return enc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    wp.init()
    rng = np.random.default_rng(45)

    def _layer(dim_in, dim_out):
        bound = 1.0 / math.sqrt(dim_in)
        w = rng.uniform(-bound, bound, (dim_out, dim_in)).astype(np.float16)
        b = rng.uniform(-bound, bound, (dim_out, 1)).astype(np.float16)
        return wp.array(w, dtype=dtype), wp.array(b, dtype=dtype), w, b

    w0_wp, b0_wp, w0_np, b0_np = _layer(DIM_IN, DIM_HID)
    w1_wp, b1_wp, w1_np, b1_np = _layer(DIM_HID, DIM_HID)
    w2_wp, b2_wp, w2_np, b2_np = _layer(DIM_HID, DIM_HID)
    w3_wp, b3_wp, w3_np, b3_np = _layer(DIM_HID, DIM_OUT)

    indices_np = np.arange(args.batch_size, dtype=np.int32)
    indices = wp.array(indices_np)
    encoding_scratch = wp.zeros((DIM_IN, args.batch_size), dtype=dtype)
    out_fused = wp.zeros((DIM_OUT, args.batch_size), dtype=float)

    launch_fused_mlp(
        indices, [w0_wp, b0_wp, w1_wp, b1_wp, w2_wp, b2_wp, w3_wp, b3_wp],
        encoding_scratch, out_fused, args.batch_size,
    )
    wp.synchronize()

    # NumPy reference.  Uses fp32 math throughout except for the initial fp16
    # encoding & weight tensors — matches the kernel's numerical path.
    enc_np = _numpy_positional_encoding(indices_np)
    ref = _numpy_reference(
        indices_np, [w0_np, b0_np, w1_np, b1_np, w2_np, b2_np, w3_np, b3_np],
        enc_np,
    )

    a = out_fused.numpy()
    max_abs = float(np.max(np.abs(a - ref)))
    print(f"batch_size={args.batch_size}")
    print(f"max abs diff (vs numpy fp32 ref): {max_abs:.3e}")
    print(f"numpy out[:, 0] = {ref[:, 0]}")
    print(f"fused out[:, 0] = {a[:, 0]}")
    assert max_abs < 5e-3, "Fused kernel output differs from numpy reference"
    print("OK")
