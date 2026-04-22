"""Image MLP in pure JAX — mirrors tiled_images_mlp.py for comparison.

Trains a coordinate-based MLP (with positional encoding) to predict RGB
values from pixel coordinates.  Architecture and hyperparameters match
the Warp version so throughput numbers are directly comparable.

Usage:
    python tiled_images_mlp_jax.py [--train-iters N] [--headless]
"""

import math
import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image

# ── constants (match Warp version) ──────────────────────────────────
NUM_FREQ = 8
DIM_IN = 4 * NUM_FREQ
DIM_HID = 32
DIM_OUT = 3
IMG_WIDTH = 512
IMG_HEIGHT = 512
BATCH_SIZE = min(1024, (IMG_WIDTH * IMG_HEIGHT) // 8)

# Warp version uses float16 weights
DTYPE = jnp.float16


# ── model ───────────────────────────────────────────────────────────

def init_params(rng: jax.Array) -> dict:
    """Kaiming-uniform initialization matching the Warp version."""
    def _layer(rng, fan_in, fan_out):
        k1, k2 = jax.random.split(rng)
        bound = 1.0 / math.sqrt(fan_in)
        w = jax.random.uniform(k1, (fan_out, fan_in), dtype=DTYPE,
                               minval=-bound, maxval=bound)
        b = jax.random.uniform(k2, (fan_out, 1), dtype=DTYPE,
                               minval=-bound, maxval=bound)
        return {"w": w, "b": b}

    keys = jax.random.split(rng, 4)
    return {
        "layer0": _layer(keys[0], DIM_IN, DIM_HID),
        "layer1": _layer(keys[1], DIM_HID, DIM_HID),
        "layer2": _layer(keys[2], DIM_HID, DIM_HID),
        "layer3": _layer(keys[3], DIM_HID, DIM_OUT),
    }


def positional_encoding(indices: jax.Array) -> jax.Array:
    """Fourier feature encoding of pixel coordinates.

    Args:
        indices: int32 array of linear pixel indices, shape (B,).

    Returns:
        Encoding matrix, shape (DIM_IN, B), dtype DTYPE.
    """
    row = (indices // IMG_WIDTH).astype(jnp.float32)
    col = (indices % IMG_WIDTH).astype(jnp.float32)
    x = (row / IMG_WIDTH - 0.5) * 2.0
    y = (col / IMG_HEIGHT - 0.5) * 2.0

    freqs = jnp.pow(2.0, jnp.arange(NUM_FREQ, dtype=jnp.float32)) * jnp.pi
    # (NUM_FREQ, B)
    sx = jnp.sin(freqs[:, None] * x[None, :])
    cx = jnp.cos(freqs[:, None] * x[None, :])
    sy = jnp.sin(freqs[:, None] * y[None, :])
    cy = jnp.cos(freqs[:, None] * y[None, :])
    # interleave: [sin_x, cos_x, sin_y, cos_y] per frequency → (4*NUM_FREQ, B)
    enc = jnp.stack([sx, cx, sy, cy], axis=1).reshape(DIM_IN, -1)
    return enc.astype(DTYPE)


def forward(params: dict, encoding: jax.Array) -> jax.Array:
    """MLP forward pass.

    Args:
        params: dict of layer params {w, b}.
        encoding: (DIM_IN, B) input features.

    Returns:
        (DIM_OUT, B) predictions.
    """
    z = encoding
    for name in ("layer0", "layer1", "layer2"):
        p = params[name]
        z = jax.nn.relu(p["w"] @ z + p["b"])
    p = params["layer3"]
    z = jax.nn.relu(p["w"] @ z + p["b"])
    return z


def loss_fn(params: dict, encoding: jax.Array, target: jax.Array) -> jax.Array:
    """MSE loss, matching the Warp version's normalization."""
    pred = forward(params, encoding)
    diff = pred.astype(jnp.float32) - target
    return jnp.mean(diff ** 2)


# ── training ────────────────────────────────────────────────────────

class Example:
    def __init__(self, train_iters: int):
        self.rng = jax.random.PRNGKey(45)
        self.params = init_params(self.rng)

        # reference image
        reference_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "..", "assets", "pixel.jpg"
        )
        if not os.path.exists(reference_path):
            # fall back to warp's asset directory
            import warp.examples
            reference_path = os.path.join(
                warp.examples.get_asset_directory(), "pixel.jpg"
            )
        with Image.open(reference_path) as im:
            ref = np.asarray(
                im.resize((IMG_WIDTH, IMG_HEIGHT)).convert("RGB")
            ) / 255.0
        # (3, H*W) float32
        self.reference = jnp.array(
            ref.reshape(IMG_WIDTH * IMG_HEIGHT, 3).T, dtype=jnp.float32
        )

        # shuffled indices (same seed as Warp version)
        rng_np = np.random.default_rng(45)
        indices = np.arange(IMG_WIDTH * IMG_HEIGHT, dtype=np.int32)
        rng_np.shuffle(indices)
        self.indices = jnp.array(indices)

        self.num_batches = (IMG_WIDTH * IMG_HEIGHT) // BATCH_SIZE
        self.max_iters = train_iters
        self.max_epochs = max(1, self.max_iters // self.num_batches)
        self.output_images: dict[str, np.ndarray] = {}

    def train(self):
        optimizer = optax.adam(learning_rate=0.01)
        opt_state = optimizer.init(self.params)

        @jax.jit
        def train_epoch(params, opt_state, indices, reference):
            def step(carry, batch_start):
                params, opt_state = carry
                batch_idx = jax.lax.dynamic_slice(
                    indices, (batch_start,), (BATCH_SIZE,)
                )
                enc = positional_encoding(batch_idx)
                target = reference[:, batch_idx]
                grads = jax.grad(loss_fn)(params, enc, target)
                updates, opt_state_new = optimizer.update(grads, opt_state, params)
                params_new = optax.apply_updates(params, updates)
                return (params_new, opt_state_new), None

            batch_starts = jnp.arange(self.num_batches) * BATCH_SIZE
            (params, opt_state), _ = jax.lax.scan(step, (params, opt_state), batch_starts)
            return params, opt_state

        # warm-up / compile
        params, opt_state = train_epoch(
            self.params, opt_state, self.indices, self.reference
        )
        jax.block_until_ready(params)

        import time
        t0 = time.perf_counter()
        for epoch in range(self.max_epochs):
            params, opt_state = train_epoch(
                params, opt_state, self.indices, self.reference
            )
            jax.block_until_ready(params)
            if epoch % max(1, self.max_epochs // 10) == 0:
                loss = loss_fn(
                    params,
                    positional_encoding(self.indices),
                    self.reference,
                )
                print(f"Epoch: {epoch} Loss: {float(loss):.6f}")
        elapsed = time.perf_counter() - t0
        print(f"Training: {self.max_epochs} epochs in {elapsed:.3f}s "
              f"({elapsed / self.max_epochs * 1000:.2f} ms/epoch)")

        self.params = params

        # evaluate full image
        enc_all = positional_encoding(self.indices)
        output = forward(self.params, enc_all).astype(jnp.float32)
        self.output_images["example_tile_mlp_jax.jpg"] = np.asarray(output)

    def save_images(self):
        for name, output in self.output_images.items():
            predicted = output.T.reshape(IMG_WIDTH, IMG_HEIGHT, 3)
            predicted = (np.clip(predicted, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(predicted).save(name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--train-iters", type=int, default=20000,
        help="Total number of training iterations."
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Suppress saving output images."
    )
    args = parser.parse_known_args()[0]

    example = Example(args.train_iters)
    example.train()
    if not args.headless:
        example.save_images()
