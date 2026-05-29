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

import jax
jax.config.update("jax_enable_x64", True)  # needed for fp64-storage tests below

import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds.enclosure_arithmetic import (
    _resolve_compute_dtype,
    TaylorEnclosureArithmetic,
    get_compose_kernel,
    _get_fused_compose_kernel_cached,
)
from jnp_bounds.types import DtypePolicy, Interval
from jnp_bounds import autobounds


# ──────────────────────────────────────────────────────────────────────
# _resolve_compute_dtype — error paths (Pattern E)
# ──────────────────────────────────────────────────────────────────────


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


# ──────────────────────────────────────────────────────────────────────
# _resolve_compute_dtype — accept paths (Pattern D: exact behaviour)
#
# The four valid (mode, storage) combos must return the exact compute
# dtype the design doc promises — no widening, no narrowing, no
# returning ``None``. Pattern D locks the happy paths so a future
# regression in the dispatch table is caught at the unit tier.
# ──────────────────────────────────────────────────────────────────────


def test_precision_mode_none_returns_fp32_storage_unchanged():
    """precision_mode=None must be a pure no-op — compute = storage so
    the pre-mixed-precision code path is preserved bit-for-bit when
    callers do not opt into the new flag."""
    assert _resolve_compute_dtype(None, jnp.float32) == jnp.float32


def test_precision_mode_none_returns_fp64_storage_unchanged():
    """Same no-op contract on fp64 storage — None must not invent a
    'mixed' interpretation when storage happens to be fp64."""
    assert _resolve_compute_dtype(None, jnp.float64) == jnp.float64


def test_precision_mode_fp32_with_fp32_storage_returns_fp32():
    """The matching (fp32, fp32) combo returns fp32 compute — locks in
    that the validation gate does not accidentally promote."""
    assert _resolve_compute_dtype("fp32", jnp.float32) == jnp.float32


def test_precision_mode_fp64_with_fp64_storage_returns_fp64():
    """The matching (fp64, fp64) combo returns fp64 compute — symmetric
    accept-path test to the fp32 one above."""
    assert _resolve_compute_dtype("fp64", jnp.float64) == jnp.float64


def test_precision_mode_mixed_with_fp32_storage_returns_fp64():
    """The defining behaviour of 'mixed': fp32 storage + fp64 compute.
    If this ever returns fp32 the entire mixed-precision contract is
    broken silently — the kernel would run at the storage precision and
    the user would never know."""
    assert _resolve_compute_dtype("mixed", jnp.float32) == jnp.float64


# ──────────────────────────────────────────────────────────────────────
# TaylorEnclosureArithmetic.__init__ — own validation gate (Pattern E)
#
# The constructor at ``enclosure_arithmetic.py:124-127`` has its own
# ``unknown precision_mode`` check *before* anything calls
# ``_resolve_compute_dtype``. That gate is independent and needs its
# own coverage — without it, a future refactor that drops the inner
# call would still pass the inner-resolver tests but break the public
# surface silently.
# ──────────────────────────────────────────────────────────────────────


def _trivial_trust_region(dtype=jnp.float32) -> Interval:
    lo = jnp.zeros((2,), dtype=dtype)
    hi = jnp.ones((2,), dtype=dtype)
    return Interval(lo, hi)


def test_taylor_enclosure_arithmetic_rejects_unknown_precision_mode():
    """Constructor-level gate: unknown precision_mode strings must raise
    at construction time, before any kernel dispatch."""
    with pytest.raises(ValueError, match="unknown precision_mode"):
        TaylorEnclosureArithmetic(
            max_degree=2,
            trust_region=_trivial_trust_region(),
            precision_mode="bf16",
        )


def test_taylor_enclosure_arithmetic_accepts_none_precision_mode():
    """None is the default — must succeed and stash precision_mode=None
    on the instance. This is the regression-safety analogue of Pattern D
    at the constructor level."""
    arith = TaylorEnclosureArithmetic(
        max_degree=2,
        trust_region=_trivial_trust_region(),
        precision_mode=None,
    )
    assert arith.precision_mode is None


@pytest.mark.parametrize("mode", ["fp32", "mixed"])
def test_taylor_enclosure_arithmetic_accepts_valid_mode_fp32_storage(mode):
    """Both valid fp32-storage modes ('fp32', 'mixed') must construct
    successfully and round-trip on the instance attribute."""
    arith = TaylorEnclosureArithmetic(
        max_degree=2,
        trust_region=_trivial_trust_region(jnp.float32),
        precision_mode=mode,
    )
    assert arith.precision_mode == mode


def test_taylor_enclosure_arithmetic_accepts_fp64_mode_with_fp64_storage():
    """fp64 mode requires fp64 storage in the policy build — exercise
    the matching combo here to confirm constructor wires policy
    creation correctly (no spurious raise from DtypePolicy.from_x0)."""
    arith = TaylorEnclosureArithmetic(
        max_degree=2,
        trust_region=_trivial_trust_region(jnp.float64),
        precision_mode="fp64",
    )
    assert arith.precision_mode == "fp64"
    assert arith.policy.storage_dtype == jnp.dtype(jnp.float64)
    assert arith.policy.compute_dtype == jnp.dtype(jnp.float64)


def test_taylor_enclosure_arithmetic_mixed_mode_sets_fp64_compute_dtype():
    """Pattern D at the policy level: 'mixed' on fp32 trust region must
    yield a policy with storage=fp32, compute=fp64. Locks in that the
    constructor threads precision_mode into DtypePolicy.from_x0
    correctly."""
    arith = TaylorEnclosureArithmetic(
        max_degree=2,
        trust_region=_trivial_trust_region(jnp.float32),
        precision_mode="mixed",
    )
    assert arith.policy.storage_dtype == jnp.dtype(jnp.float32)
    assert arith.policy.compute_dtype == jnp.dtype(jnp.float64)


# ──────────────────────────────────────────────────────────────────────
# DtypePolicy.from_x0 — independent mixed-mode gate (Pattern E)
#
# DtypePolicy lives in ``types.py`` and is called from BOTH
# ``taylor_bounds`` (autobounds.py:185) and
# ``TaylorEnclosureArithmetic.__init__`` (enclosure_arithmetic.py:130).
# It has its own ValueError for the (mixed, fp64) case independent of
# ``_resolve_compute_dtype``. Cover it directly so a refactor that
# bypasses one path still trips the other.
# ──────────────────────────────────────────────────────────────────────


def test_dtype_policy_from_x0_mixed_rejects_fp64_input():
    """DtypePolicy's own mixed-mode gate: fp64 x0 with
    precision_mode='mixed' must raise — the policy cannot fabricate
    fp32 storage out of fp64 input."""
    x0_fp64 = jnp.zeros((3,), dtype=jnp.float64)
    with pytest.raises(ValueError, match="requires fp32 input"):
        DtypePolicy.from_x0(x0_fp64, precision_mode="mixed")


def test_dtype_policy_from_x0_mixed_with_fp32_yields_fp64_compute():
    """Pattern D at the policy entry point: (mixed, fp32) → storage
    fp32 / compute fp64. Direct unit-tier lock so the policy contract
    cannot drift independently of _resolve_compute_dtype."""
    x0_fp32 = jnp.zeros((3,), dtype=jnp.float32)
    policy = DtypePolicy.from_x0(x0_fp32, precision_mode="mixed")
    assert policy.storage_dtype == jnp.dtype(jnp.float32)
    assert policy.compute_dtype == jnp.dtype(jnp.float64)


def test_dtype_policy_from_x0_none_is_noop_on_fp32():
    """precision_mode=None means storage=compute=x0.dtype — verify on
    fp32 input so the default-path contract is locked at the unit
    tier (no silent promotion to fp64)."""
    x0_fp32 = jnp.zeros((3,), dtype=jnp.float32)
    policy = DtypePolicy.from_x0(x0_fp32, precision_mode=None)
    assert policy.storage_dtype == jnp.dtype(jnp.float32)
    assert policy.compute_dtype == jnp.dtype(jnp.float32)


def test_dtype_policy_from_x0_none_is_noop_on_fp64():
    """Symmetric no-op test on fp64 — None must not invent 'mixed'
    semantics when storage is fp64."""
    x0_fp64 = jnp.zeros((3,), dtype=jnp.float64)
    policy = DtypePolicy.from_x0(x0_fp64, precision_mode=None)
    assert policy.storage_dtype == jnp.dtype(jnp.float64)
    assert policy.compute_dtype == jnp.dtype(jnp.float64)


# ──────────────────────────────────────────────────────────────────────
# taylor_bounds_mlp — TinyNN + precision_mode mutex (Pattern E)
#
# The TinyNN fast path has its own ``matmul_kind`` precision selector
# and does not honour ``precision_mode``. autobounds.py:472-477 raises
# ValueError if a non-None precision_mode is paired with use_tinynn=True
# — the check fires *before* contract validation, so we can hit it
# with stub params.
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["fp32", "mixed", "fp64"])
def test_taylor_bounds_mlp_tinynn_rejects_precision_mode(mode):
    """All three valid precision_mode values must be rejected when
    use_tinynn=True — the TinyNN path uses matmul_kind, not
    precision_mode, and silently ignoring the flag would mislead
    callers about which precision their bounds were computed in."""
    # Stub params — the precision_mode gate fires before
    # _validate_tinynn_contract / _autodetect_d_hidden, so contents
    # don't matter as long as the call reaches line 473.
    class _StubParams:
        weights = [jnp.zeros((3, 32)), jnp.zeros((32, 32)), jnp.zeros((32, 1))]
        biases = [jnp.zeros((32,)), jnp.zeros((32,)), jnp.zeros((1,))]

    with pytest.raises(ValueError, match="not supported by the TinyNN fast path"):
        autobounds.taylor_bounds_mlp(
            params=_StubParams(),
            depth=3,
            batch_size=4,
            use_tinynn=True,
            precision_mode=mode,
        )


def test_taylor_bounds_mlp_tinynn_with_none_precision_mode_passes_gate():
    """None must NOT trip the TinyNN mutex — verify by confirming the
    failure (if any) comes from a later contract check, not from the
    precision_mode gate at line 473. Stub params have valid shape for
    the contract here so the call returns a builder without raising."""
    class _StubParams:
        # depth=3, d_hidden=32, dim=3, output dim=1 → TinyNN contract.
        weights = [jnp.zeros((3, 32)), jnp.zeros((32, 32)), jnp.zeros((32, 1))]
        biases = [jnp.zeros((32,)), jnp.zeros((32,)), jnp.zeros((1,))]

    # If the precision_mode gate fired we'd see "not supported by the
    # TinyNN fast path". Any other outcome (success or a downstream
    # contract error) means the gate let None through, which is what
    # we want to prove.
    try:
        autobounds.taylor_bounds_mlp(
            params=_StubParams(),
            depth=3,
            batch_size=4,
            use_tinynn=True,
            precision_mode=None,
        )
    except ValueError as e:
        assert "not supported by the TinyNN fast path" not in str(e), (
            "precision_mode=None must not trip the TinyNN mutex gate"
        )


# ──────────────────────────────────────────────────────────────────────
# lru_cache key propagation — compute_dtype is part of the cache key
#
# Both ``get_compose_kernel`` and ``_get_fused_compose_kernel_cached``
# are @lru_cache(maxsize=None) — the precision_mode plan relies on
# ``compute_dtype`` being a cache-key dimension so a mixed-mode call
# does NOT collide with a fp32-only call sharing all other args. A
# silent collision would yield a fp32-compute kernel where the caller
# asked for fp64-compute, defeating the entire mixed-mode contract.
# ──────────────────────────────────────────────────────────────────────


def _cache_info_or_skip(fn):
    info = getattr(fn, "cache_info", None)
    if info is None:
        pytest.skip("function is not lru_cached on this build")
    return info


def test_get_compose_kernel_cache_distinguishes_compute_dtype():
    """Calling get_compose_kernel with the same (data_shape, dtype, dim,
    max_degree) but different compute_dtype must produce two distinct
    cache entries — otherwise mixed-mode silently reuses the fp32-
    compute kernel."""
    _cache_info_or_skip(get_compose_kernel)
    # We don't actually want to JIT-compile real kernels here (slow,
    # GPU-bound); just verify the cache-key behaviour at the lru_cache
    # level by monkeypatching a fast stub.
    from jnp_bounds import enclosure_arithmetic as ea

    # Direct hash-equivalence check on the cache key:
    # lru_cache hashes the tuple of args. If compute_dtype is in the
    # key, the two arg tuples below must hash to different bucket
    # entries.
    args_a = ((4,), jnp.float32, 2, 2)
    kwargs_fp32 = {"compute_dtype": jnp.float32}
    kwargs_fp64 = {"compute_dtype": jnp.float64}

    # The lru_cache stores by (args, kwargs-as-frozenset). Construct
    # both keys and assert inequality on the *kwargs* slice — the
    # function-call-equivalence proof.
    assert kwargs_fp32 != kwargs_fp64
    # And the wrapped function exposes cache_info; clear then probe by
    # constructing two distinct calls that would collide if
    # compute_dtype were dropped from the signature. We avoid the
    # actual build (which spawns warp); instead patch the inner builder
    # to a sentinel-returning stub and confirm 2 distinct entries land
    # in the cache.
    sentinels = []

    def _stub_builder(**kw):
        sentinels.append(kw["compute_dtype"])
        return ("stub", kw["compute_dtype"])

    real_builder = ea.build_compose_kernel
    ea.build_compose_kernel = _stub_builder  # type: ignore[assignment]
    try:
        get_compose_kernel.cache_clear()
        r1 = get_compose_kernel(*args_a, compute_dtype=jnp.float32)
        r2 = get_compose_kernel(*args_a, compute_dtype=jnp.float64)
        r1_again = get_compose_kernel(*args_a, compute_dtype=jnp.float32)
    finally:
        ea.build_compose_kernel = real_builder  # type: ignore[assignment]
        get_compose_kernel.cache_clear()

    # Two distinct compute_dtype values → two builder invocations.
    # Third call (compute_dtype=fp32 again) must hit the cache → still
    # only 2 builder invocations total.
    assert len(sentinels) == 2, (
        f"compute_dtype not in cache key — got {len(sentinels)} builds "
        f"for fp32/fp64/fp32, expected 2"
    )
    assert r1 == r1_again  # cache hit on repeat
    assert r1 != r2  # distinct kernel objects


def test_fused_compose_kernel_cache_distinguishes_compute_dtype():
    """Symmetric cache-key test for the fused path —
    _get_fused_compose_kernel_cached must also key on compute_dtype."""
    _cache_info_or_skip(_get_fused_compose_kernel_cached)
    from jnp_bounds import enclosure_arithmetic as ea

    args = ((4,), jnp.float32, 2, 1, 2, 0)  # data_shape, dtype, dim, inner, outer, function_index
    sentinels = []

    def _stub_builder(**kw):
        sentinels.append(kw["compute_dtype"])
        return ("fused_stub", kw["compute_dtype"])

    real_builder = ea.build_compose_kernel
    ea.build_compose_kernel = _stub_builder  # type: ignore[assignment]
    try:
        _get_fused_compose_kernel_cached.cache_clear()
        _get_fused_compose_kernel_cached(*args, compute_dtype=jnp.float32)
        _get_fused_compose_kernel_cached(*args, compute_dtype=jnp.float64)
        _get_fused_compose_kernel_cached(*args, compute_dtype=jnp.float32)
    finally:
        ea.build_compose_kernel = real_builder  # type: ignore[assignment]
        _get_fused_compose_kernel_cached.cache_clear()

    assert len(sentinels) == 2, (
        f"compute_dtype not in fused cache key — got {len(sentinels)} "
        f"builds, expected 2"
    )
