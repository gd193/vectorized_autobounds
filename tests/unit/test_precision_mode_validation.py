"""Pattern E — ``_resolve_compute_dtype`` rejects mismatched precision_mode/storage.

The mixed-precision plan in ``enclosure_arithmetic._resolve_compute_dtype``
defines four invalid combinations that must raise ``ValueError`` rather
than silently demote/promote:

  * precision_mode='fp32' with fp64 storage  → "requires fp32 input"
  * precision_mode='mixed' with fp64 storage → "requires fp32 storage"
  * precision_mode='fp64' with fp32 storage  → "requires fp64 input"
  * precision_mode='something_else'          → "unknown precision_mode"

These four error paths had **no** unit coverage prior to this file —
their integration coverage only fired indirectly via the ``TaylorEnclosure
Arithmetic`` constructor's pass-through call. Locking them at the unit
tier makes a future silent-demotion regression noisy at the cheapest
test tier.

The match strings below are anchored on the substring the production
code emits, not the full sentence — so a future copy-edit of the error
message that preserves intent will not break the test.
"""
from __future__ import annotations

import jax.numpy as jnp
import pytest

from jnp_bounds.enclosure_arithmetic import _resolve_compute_dtype


def test_precision_mode_fp32_rejects_fp64_storage():
    """fp32 mode demands fp32 storage — fp64 input must raise, not silently
    demote (the silent-demotion path is the bug guard from the
    mixed-precision plan)."""
    with pytest.raises(ValueError, match="requires fp32 input"):
        _resolve_compute_dtype("fp32", jnp.float64)


def test_precision_mode_fp64_rejects_fp32_storage():
    """fp64 mode demands fp64 storage — fp32 input must raise, not silently
    promote (silent promotion would defeat the storage-dtype contract)."""
    with pytest.raises(ValueError, match="requires fp64 input"):
        _resolve_compute_dtype("fp64", jnp.float32)


def test_precision_mode_mixed_rejects_fp64_storage():
    """mixed mode is fp32-storage / fp64-compute by definition — fp64
    storage must raise (the user wanted plain fp64, not 'mixed')."""
    with pytest.raises(ValueError, match="requires fp32 storage"):
        _resolve_compute_dtype("mixed", jnp.float64)


def test_precision_mode_unknown_string_rejected():
    """Unknown precision_mode strings must raise — silent fallback to a
    default would mask user typos like 'fp16' or 'bf16'."""
    with pytest.raises(ValueError, match="unknown precision_mode"):
        _resolve_compute_dtype("fp16", jnp.float32)
