"""Integration tests for the (storage, compute) dtype matrix on every
``compose_polynomials`` kernel + the ``enclosure_arithmetic`` cache-key
distinctness invariant.

Production surface — 8 kernels under
``src/jnp_bounds/warp_kernels/compose_polynomials/``:

  Standalone (caller supplies outer enclosure):
    * ``compose_inner_deg1.py``         (Group A: inner=1, outer ∈ {2, 3})
    * ``degree1.py``                     (Group B: inner=outer=1)
    * ``degree2.py``                     (Group B: inner=outer=2)
    * ``degree3.py``                     (Group B: inner=outer=3)
  Fused (kernel computes outer enclosure internally):
    * ``fused_compose_inner_deg1.py``    (Group A fused, outer ∈ {2, 3})
    * ``fused_elementwise_compose_degree1.py``
    * ``fused_elementwise_compose_degree2.py``
    * ``fused_elementwise_compose_degree3.py``

Each builder accepts ``(jnp_dtype, ..., compute_dtype=None)`` per the
mixed-precision plan
(``/system/user/volkmann/.claude/plans/abstract-crafting-ritchie.md``).

This file gates three plan invariants:

  1. **Bit-identical-at-default (Pattern D).** Building with
     ``compute_dtype=None`` must produce byte-equal outputs to building
     with ``compute_dtype=jnp_dtype``. Verified for fp32 and fp64
     storage on each kernel.
  2. **Mixed precision matches fp64-quality at fp32 storage.** Building
     with ``(storage=fp32, compute=fp64)`` must agree with
     ``(storage=fp64, compute=fp64)`` within a small fp32-storage ulp
     budget — mixed mode delivers fp64 arithmetic on fp32 storage, so
     the only error source is the storage-boundary cast.
  3. **Cache-key distinctness.** ``get_compose_kernel``,
     ``_get_fused_compose_kernel_cached``, and ``get_group_a_kernel``
     must return distinct kernel objects for distinct ``compute_dtype``
     (with all other args equal). Without this, the lru_cache silently
     returns a kernel built for the wrong precision.

The existing ``test_warp_enclosures.py`` covers Pattern D for one
representative fused-deg2 kernel; this file widens to all 8 kernels.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest


# Enable x64 BEFORE any jax compute paths run, so fp64 storage and
# compute_dtype=fp64 mixed-mode tests survive end-to-end.
jax.config.update("jax_enable_x64", True)

import warp as wp  # noqa: E402

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP  # noqa: E402
from jnp_bounds.utils.dim_degree_coefficients import (  # noqa: E402
    dim_degree_to_coeff_len_cache,
)
from jnp_bounds.warp_kernels.compose_polynomials.builder import (  # noqa: E402
    build_compose_kernel,
)
from jnp_bounds.enclosure_arithmetic import (  # noqa: E402
    _get_fused_compose_kernel_cached,
    get_compose_kernel,
    get_group_a_kernel,
)

from tests._helpers import assert_close  # noqa: E402


wp.init()


# ---------------------------------------------------------------------------
# Per-kernel input + invocation specs
# ---------------------------------------------------------------------------
# Each entry maps a kernel-id string to:
#   build_kwargs(dim) -> dict passed to ``build_compose_kernel``
#   make_inputs(dim, batch, np_dt, seed) -> tuple of jnp arrays in the
#     order the FFI expects.  For "in/out" kernels (degree1, degree2,
#     degree3, fused_elementwise_compose_degree*) the trailing arrays
#     start at zero; the FFI returns updated copies.

_SIGMOID_FIDX = FUNCTION_NAME_MAP["sigmoid"]


def _rand_real(num_real, batch, np_dt, rng, scale=0.1):
    """Random real coefficient block with the leading (constant) row
    zeroed — composing requires inner_real[0] = 0 in the project's
    convention."""
    arr = (rng.normal(size=(num_real, batch)) * scale).astype(np_dt)
    arr[0] = 0.0
    return arr


def _rand_intv(num_intv, batch, np_dt, rng, mid_scale=0.1, hw_scale=0.01):
    """Random interval block (lower, upper) with positive width."""
    mid = (rng.normal(size=(num_intv, batch)) * mid_scale).astype(np_dt)
    hw = (rng.uniform(size=(num_intv, batch)) * hw_scale).astype(np_dt)
    return (mid - hw).astype(np_dt), (mid + hw).astype(np_dt)


def _zeros(*shape, np_dt):
    return np.zeros(shape, dtype=np_dt)


# Shared trust region: tight box [-0.5, 0.5]^dim — keeps inputs in the
# smooth core of every elementwise function used in fused kernels.
def _trust_region(dim, np_dt):
    return (np.full((dim,), -0.5, dtype=np_dt),
            np.full((dim,),  0.5, dtype=np_dt))


def _make_inputs_compose_inner_deg1(dim, batch, np_dt, seed, outer_degree):
    """Inputs for ``compose_inner_deg1`` (standalone Group A).

    FFI signature: outer_real_in, outer_intv_l_in, outer_intv_u_in,
                   inner_real_in,
                   result_real_io, result_intv_l_io, result_intv_u_io.
    """
    rng = np.random.default_rng(seed=seed)
    num_inner = 1 + dim
    num_real_out  = dim_degree_to_coeff_len_cache[(dim, outer_degree - 1)]
    num_intv_out  = dim_degree_to_coeff_len_cache[(dim, outer_degree)] - num_real_out

    outer_real = (rng.uniform(0.5, 3.0, size=(outer_degree, batch))).astype(np_dt)
    outer_il, outer_iu = _rand_intv(1, batch, np_dt, rng,
                                    mid_scale=1.0, hw_scale=0.5)
    inner_real = _rand_real(num_inner, batch, np_dt, rng, scale=0.5)
    return (outer_real, outer_il, outer_iu, inner_real,
            _zeros(num_real_out, batch, np_dt=np_dt),
            _zeros(num_intv_out, batch, np_dt=np_dt),
            _zeros(num_intv_out, batch, np_dt=np_dt))


def _make_inputs_fused_compose_inner_deg1(dim, batch, np_dt, seed, outer_degree):
    """Inputs for ``fused_compose_inner_deg1`` (fused Group A).

    FFI: tr_lower, tr_upper, inner_real_in,
         result_real_io, result_intv_l_io, result_intv_u_io.
    """
    rng = np.random.default_rng(seed=seed)
    num_inner = 1 + dim
    num_real_out  = dim_degree_to_coeff_len_cache[(dim, outer_degree - 1)]
    num_intv_out  = dim_degree_to_coeff_len_cache[(dim, outer_degree)] - num_real_out
    tr_l, tr_u = _trust_region(dim, np_dt)
    inner_real = _rand_real(num_inner, batch, np_dt, rng, scale=0.1)
    return (tr_l, tr_u, inner_real,
            _zeros(num_real_out, batch, np_dt=np_dt),
            _zeros(num_intv_out, batch, np_dt=np_dt),
            _zeros(num_intv_out, batch, np_dt=np_dt))


def _make_inputs_degreeN(dim, batch, np_dt, seed, N):
    """Inputs for ``degree{N}`` standalone Group B (N=1,2,3).

    FFI: tr_lower, tr_upper,
         outer_real_in, outer_intv_l_in, outer_intv_u_in,
         inner_real_io, inner_intv_l_io, inner_intv_u_io.
    Inner real/intv start populated; the FFI updates them in-place.
    """
    rng = np.random.default_rng(seed=seed)
    num_real = dim_degree_to_coeff_len_cache[(dim, N - 1)] if N >= 1 else 1
    num_total = dim_degree_to_coeff_len_cache[(dim, N)]
    num_intv = num_total - num_real

    tr_l, tr_u = _trust_region(dim, np_dt)
    outer_real = (rng.uniform(0.5, 3.0, size=(N, batch))).astype(np_dt)
    outer_il, outer_iu = _rand_intv(1, batch, np_dt, rng,
                                    mid_scale=1.0, hw_scale=0.5)
    inner_real = _rand_real(num_real, batch, np_dt, rng, scale=0.1)
    inner_il, inner_iu = _rand_intv(num_intv, batch, np_dt, rng)
    return (tr_l, tr_u,
            outer_real, outer_il, outer_iu,
            inner_real, inner_il, inner_iu)


def _make_inputs_fused_degreeN(dim, batch, np_dt, seed, N):
    """Inputs for ``fused_elementwise_compose_degree{N}`` (fused Group B).

    FFI: tr_lower, tr_upper,
         inner_real_io, inner_intv_l_io, inner_intv_u_io.
    """
    rng = np.random.default_rng(seed=seed)
    num_real = dim_degree_to_coeff_len_cache[(dim, N - 1)] if N >= 1 else 1
    num_total = dim_degree_to_coeff_len_cache[(dim, N)]
    num_intv = num_total - num_real

    tr_l, tr_u = _trust_region(dim, np_dt)
    inner_real = _rand_real(num_real, batch, np_dt, rng, scale=0.1)
    inner_il, inner_iu = _rand_intv(num_intv, batch, np_dt, rng)
    return (tr_l, tr_u, inner_real, inner_il, inner_iu)


# Spec table.  Each entry: (kernel_id, build_kwargs_fn, make_inputs_fn,
# n_outputs).  ``n_outputs`` is the number of trailing in/out arrays
# returned by the FFI wrapper.
_KERNEL_SPECS = {
    "compose_inner_deg1_outer2": (
        lambda dim: dict(inner_degree=1, outer_degree=2),
        lambda dim, batch, np_dt, seed: _make_inputs_compose_inner_deg1(
            dim, batch, np_dt, seed, outer_degree=2),
        3,
    ),
    "compose_inner_deg1_outer3": (
        lambda dim: dict(inner_degree=1, outer_degree=3),
        lambda dim, batch, np_dt, seed: _make_inputs_compose_inner_deg1(
            dim, batch, np_dt, seed, outer_degree=3),
        3,
    ),
    "degree1": (
        lambda dim: dict(inner_degree=1, outer_degree=1),
        lambda dim, batch, np_dt, seed: _make_inputs_degreeN(
            dim, batch, np_dt, seed, N=1),
        3,
    ),
    "degree2": (
        lambda dim: dict(inner_degree=2, outer_degree=2),
        lambda dim, batch, np_dt, seed: _make_inputs_degreeN(
            dim, batch, np_dt, seed, N=2),
        3,
    ),
    "degree3": (
        lambda dim: dict(inner_degree=3, outer_degree=3),
        lambda dim, batch, np_dt, seed: _make_inputs_degreeN(
            dim, batch, np_dt, seed, N=3),
        3,
    ),
    "fused_compose_inner_deg1_outer2": (
        lambda dim: dict(inner_degree=1, outer_degree=2,
                         function_index=_SIGMOID_FIDX),
        lambda dim, batch, np_dt, seed: _make_inputs_fused_compose_inner_deg1(
            dim, batch, np_dt, seed, outer_degree=2),
        3,
    ),
    "fused_compose_inner_deg1_outer3": (
        lambda dim: dict(inner_degree=1, outer_degree=3,
                         function_index=_SIGMOID_FIDX),
        lambda dim, batch, np_dt, seed: _make_inputs_fused_compose_inner_deg1(
            dim, batch, np_dt, seed, outer_degree=3),
        3,
    ),
    "fused_elementwise_compose_degree1": (
        lambda dim: dict(inner_degree=1, outer_degree=1,
                         function_index=_SIGMOID_FIDX),
        lambda dim, batch, np_dt, seed: _make_inputs_fused_degreeN(
            dim, batch, np_dt, seed, N=1),
        3,
    ),
    "fused_elementwise_compose_degree2": (
        lambda dim: dict(inner_degree=2, outer_degree=2,
                         function_index=_SIGMOID_FIDX),
        lambda dim, batch, np_dt, seed: _make_inputs_fused_degreeN(
            dim, batch, np_dt, seed, N=2),
        3,
    ),
    "fused_elementwise_compose_degree3": (
        lambda dim: dict(inner_degree=3, outer_degree=3,
                         function_index=_SIGMOID_FIDX),
        lambda dim, batch, np_dt, seed: _make_inputs_fused_degreeN(
            dim, batch, np_dt, seed, N=3),
        3,
    ),
}


def _build_and_run(kernel_id, dim, batch, jnp_dt, compute_dtype, np_dt, seed):
    """Build the kernel with the requested (storage=jnp_dt,
    compute_dtype) pair and run it on inputs generated from ``seed``.
    Returns a tuple of numpy arrays (each cast to fp64 for cross-storage
    comparison)."""
    build_fn, make_inputs_fn, n_outputs = _KERNEL_SPECS[kernel_id]
    kw = build_fn(dim)
    fused_ffi = build_compose_kernel(
        (batch,), jnp_dt, dim,
        compute_dtype=compute_dtype,
        return_jax_ffi_flag=True,
        **kw,
    )
    inputs_np = make_inputs_fn(dim, batch, np_dt, seed)
    inputs_jnp = tuple(jnp.asarray(arr, dtype=jnp_dt) for arr in inputs_np)
    outs = fused_ffi(*inputs_jnp)
    if isinstance(outs, (tuple, list)):
        out_list = list(outs)
    else:
        out_list = [outs]
    # block + cast (the FFI may return a list, tuple, or single array).
    out_arrays = []
    for o in out_list:
        # Only jax arrays carry async work; numpy / plain ndarray have no
        # block_until_ready method.
        if hasattr(o, "block_until_ready"):
            o.block_until_ready()
        out_arrays.append(np.asarray(o).astype(np.float64))
    return tuple(out_arrays)


# ---------------------------------------------------------------------------
# 1. Bit-identical-at-default — Pattern D, every kernel × {fp32, fp64}.
# ---------------------------------------------------------------------------
pytestmark = pytest.mark.warp

@pytest.mark.parametrize("kernel_id", list(_KERNEL_SPECS.keys()))
@pytest.mark.parametrize("storage_jnp,storage_np", [
    (jnp.float32, np.float32),
    (jnp.float64, np.float64),
])
def test_compose_kernel_default_compute_matches_explicit_storage(
        kernel_id, storage_jnp, storage_np):
    """Building with ``compute_dtype=None`` must produce byte-equal
    output to building with ``compute_dtype=storage_dtype``. Locks the
    no-op-refactor invariant from the mixed-precision plan."""
    dim, batch = 3, 64
    seed = 20240509

    out_default = _build_and_run(
        kernel_id, dim, batch, storage_jnp, None, storage_np, seed)
    out_explicit = _build_and_run(
        kernel_id, dim, batch, storage_jnp, storage_jnp, storage_np, seed)

    assert len(out_default) == len(out_explicit)
    for i, (d, e) in enumerate(zip(out_default, out_explicit)):
        # Cast back to storage dtype before comparing — the fp64 cast in
        # ``_build_and_run`` is lossless for fp32 inputs but
        # ``array_equal`` should still succeed bit-exactly.
        np.testing.assert_array_equal(
            d.astype(storage_np), e.astype(storage_np),
            err_msg=(
                f"{kernel_id} (storage={storage_np.__name__}) output {i} "
                "differs between compute_dtype=None and "
                "compute_dtype=storage; bit-identical-at-default invariant "
                "broken."
            ),
        )


# ---------------------------------------------------------------------------
# 2. Mixed precision matches fp64-quality at fp32 storage.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kernel_id", list(_KERNEL_SPECS.keys()))
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_compose_kernel_mixed_precision_matches_fp64_within_fp32_ulp(
        kernel_id, dim):
    """The 'mixed' regime (fp32 storage + fp64 compute) must agree with
    pure fp64 within fp32 storage ulp.  Mixed mode delivers fp64
    *arithmetic* on fp32 *storage*, so the only error source is the
    storage-boundary cast (≤ 1 fp32 ulp on the inputs, accumulating to
    a few ulp on the outputs).

    Tolerance model: ulp-scaled with an output-magnitude floor of 1e-2
    (kernels operate on inputs at scale 0.1, so quadratic outputs sit at
    ~1e-2; cubic at ~1e-3 — we use the larger as the tolerance floor so
    near-zero outputs do not collapse the per-element tolerance to zero).
    ``n_ulp=128`` bounds the chain-depth accumulation (~80 mul-add
    operations through the 4-corner enclosure logic) in fp32 ulp.
    """
    batch = 64
    seed = 20240510

    out_fp64 = _build_and_run(
        kernel_id, dim, batch, jnp.float64, jnp.float64, np.float64, seed)
    out_mixed = _build_and_run(
        kernel_id, dim, batch, jnp.float32, jnp.float64, np.float32, seed)

    assert len(out_fp64) == len(out_mixed)
    for i, (m, f) in enumerate(zip(out_mixed, out_fp64)):
        # Pin tolerance to fp32 storage eps (regardless of `f`'s fp64
        # dtype) — the storage cast is the error source.
        assert_close(
            m, f,
            n_ulp=128,
            dtype=np.float32,
            abs_floor=1e-2,
            msg=(f"{kernel_id} (dim={dim}) output {i}: "
                 "mixed (fp32 storage / fp64 compute) vs fp64 — "),
        )


# ---------------------------------------------------------------------------
# 3. Cache-key distinctness — distinct ``compute_dtype`` must not alias.
# ---------------------------------------------------------------------------
def test_get_compose_kernel_cache_key_includes_compute_dtype():
    """``get_compose_kernel`` keys its lru_cache on ``compute_dtype``.
    Calling with the same (data_shape, dtype, dim, max_degree) but
    different compute_dtype must return distinct kernel objects.
    Without this, mixed-precision dispatch silently returns the wrong
    kernel."""
    args = ((64,), jnp.float32, 2, 2)
    k_default_compute = get_compose_kernel(*args, compute_dtype=jnp.float32)
    k_mixed_compute   = get_compose_kernel(*args, compute_dtype=jnp.float64)
    assert k_default_compute is not k_mixed_compute, (
        "get_compose_kernel returned the same kernel for "
        "compute_dtype=fp32 and compute_dtype=fp64; cache key is "
        "missing compute_dtype."
    )


def test_get_group_a_kernel_cache_key_includes_compute_dtype():
    """Same invariant for ``get_group_a_kernel`` (Group A dispatch:
    inner=1, outer>1)."""
    args = ((64,), jnp.float32, 2, 2)  # data_shape, dtype, dim, outer_degree
    k1 = get_group_a_kernel(*args, compute_dtype=jnp.float32)
    k2 = get_group_a_kernel(*args, compute_dtype=jnp.float64)
    assert k1 is not k2, (
        "get_group_a_kernel returned the same kernel for "
        "compute_dtype=fp32 and compute_dtype=fp64; cache key is "
        "missing compute_dtype."
    )


def test_get_fused_compose_kernel_cached_cache_key_includes_compute_dtype():
    """Same invariant for ``_get_fused_compose_kernel_cached`` (the
    JAX-FFI fused fast path)."""
    # signature: data_shape, dtype, dim, inner_degree, outer_degree,
    # function_index, compute_dtype
    args = ((64,), jnp.float32, 2, 2, 2, _SIGMOID_FIDX)
    k1 = _get_fused_compose_kernel_cached(*args, compute_dtype=jnp.float32)
    k2 = _get_fused_compose_kernel_cached(*args, compute_dtype=jnp.float64)
    assert k1 is not k2, (
        "_get_fused_compose_kernel_cached returned the same kernel for "
        "compute_dtype=fp32 and compute_dtype=fp64; cache key is "
        "missing compute_dtype."
    )
