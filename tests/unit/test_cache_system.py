"""Unit tests for ``jnp_bounds.utils.cache_system.LazyCache``.

LazyCache is the project's lazy memoization primitive (see
``src/jnp_bounds/utils/cache_system.py``); ``CacheSystem`` (a triple of
LazyCaches: NumPy / JAX / Static) and the lookup caches under
``utils/dim_degree_coefficients.py`` all rely on these contract bits:

  * **Miss → factory call**, populates entry.
  * **Hit → identity**: same key returns the same Python object.
  * **Different keys** → factory called per distinct key.
  * **Factory exceptions propagate** (no silent swallow / cache pollution).
  * **JAX Tracer values are NOT cached** (the production code special-
    cases ``jax.core.Tracer`` and returns the value without inserting it,
    so a subsequent call recomputes).
  * **clear()** empties the cache.
  * **warmup(keys)** populates entries by calling the factory once each.

Together these gates are what every downstream call site assumes —
``dim_degree_to_exponents_cache``, the metadata caches in
``warp_kernels``, and the dispatch shortcut in
``mixed_polynomials_arithmetic.compose_polynomials`` lines 471-475 which
relies on a populate-on-demand contract.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds.utils.cache_system import CacheSystem, LazyCache


# ---------------------------------------------------------------------------
# Miss / hit / distinct-key behavior
# ---------------------------------------------------------------------------

def test_lazy_cache_miss_invokes_factory_and_returns_value():
    """First call for a key must call the factory and return its result.
    The cache then records the entry so a subsequent call is a hit.
    """
    n_calls = [0]

    def factory(k):
        n_calls[0] += 1
        return ("computed", k)

    cache = LazyCache(factory=factory, name="t1")
    out = cache.get(7)
    assert out == ("computed", 7)
    assert n_calls[0] == 1


def test_lazy_cache_hit_returns_identical_object():
    """Repeated lookups for the same key return the *same* Python object
    (identity, not equality) — this is what callers downstream rely on
    for sharing pre-computed JAX arrays / tuples without re-uploading."""
    factory_calls = [0]

    def factory(k):
        # Build a fresh list every call so identity changes if cache
        # missed twice.
        factory_calls[0] += 1
        return [k, k + 1]

    cache = LazyCache(factory=factory, name="t2")
    a = cache.get(3)
    b = cache.get(3)
    assert a is b, "cache hit should return the same object as the miss"
    assert factory_calls[0] == 1, "factory must run only on miss"


def test_lazy_cache_distinct_keys_produce_distinct_entries():
    """Different keys must each trigger the factory; their results stay
    independent. Guards against any accidental key collapse (e.g. hash
    collisions, mutated key state)."""
    n_calls = [0]

    def factory(k):
        n_calls[0] += 1
        return f"value_for_{k}"

    cache = LazyCache(factory=factory, name="t3")
    v1 = cache.get("alpha")
    v2 = cache.get("beta")
    v3 = cache.get("alpha")  # hit
    assert v1 == "value_for_alpha"
    assert v2 == "value_for_beta"
    assert v1 is v3
    assert n_calls[0] == 2, "factory called once per distinct key (2 misses)"


# ---------------------------------------------------------------------------
# Failure-mode propagation
# ---------------------------------------------------------------------------

def test_lazy_cache_factory_exception_propagates_and_does_not_pollute():
    """A factory that raises must surface the exception unchanged. The
    failed key must NOT be cached as ``None`` / a partial value — a
    retry should call the factory again (so a transient error can be
    retried by the caller)."""
    state = {"raise": True, "calls": 0}

    class FactoryError(RuntimeError):
        pass

    def factory(k):
        state["calls"] += 1
        if state["raise"]:
            raise FactoryError(f"boom for {k}")
        return f"ok_{k}"

    cache = LazyCache(factory=factory, name="t4")

    with pytest.raises(FactoryError, match="boom for 5"):
        cache.get(5)
    assert state["calls"] == 1

    # Second attempt — failure propagates again, no stale value cached.
    with pytest.raises(FactoryError):
        cache.get(5)
    assert state["calls"] == 2

    # Now succeed; cached cleanly.
    state["raise"] = False
    assert cache.get(5) == "ok_5"
    assert state["calls"] == 3
    # And the success is sticky: no further factory call.
    assert cache.get(5) == "ok_5"
    assert state["calls"] == 3


# ---------------------------------------------------------------------------
# clear() / __getitem__ / warmup
# ---------------------------------------------------------------------------

def test_lazy_cache_clear_empties_state_and_recomputes():
    """``clear()`` drops all entries; subsequent ``get`` must call the
    factory again."""
    n_calls = [0]

    def factory(k):
        n_calls[0] += 1
        return [k]

    cache = LazyCache(factory=factory, name="t5")
    a = cache.get(1)
    cache.clear()
    b = cache.get(1)
    assert a == b == [1]
    assert a is not b, "after clear(), miss must build a fresh object"
    assert n_calls[0] == 2


def test_lazy_cache_getitem_dunder_matches_get():
    """``cache[key]`` is sugar for ``cache.get(key)`` per docstring."""
    cache = LazyCache(factory=lambda k: k * 10, name="t6")
    assert cache[3] == 30
    assert cache.get(3) == 30
    assert cache[3] is cache.get(3)


def test_lazy_cache_warmup_populates_all_keys():
    """warmup(keys) calls the factory once per key, leaving the cache
    populated for hot-path access. Callers (e.g. JIT setup paths) use
    this to amortise factory cost ahead of inner-loop calls."""
    n_calls = [0]

    def factory(k):
        n_calls[0] += 1
        return k + 100

    cache = LazyCache(factory=factory, name="t7")
    cache.warmup([1, 2, 3])
    assert n_calls[0] == 3
    # All subsequent lookups are hits; no further factory calls.
    assert cache.get(1) == 101
    assert cache.get(2) == 102
    assert cache.get(3) == 103
    assert n_calls[0] == 3


def test_lazy_cache_warmup_empty_list_is_noop():
    """warmup([]) must not raise and must not invoke the factory."""
    n_calls = [0]

    def factory(k):
        n_calls[0] += 1
        return k

    cache = LazyCache(factory=factory, name="t_warmup_empty")
    cache.warmup([])
    assert n_calls[0] == 0


def test_lazy_cache_warmup_deduplicates_repeat_keys():
    """If warmup receives the same key twice, the factory still only
    fires once (second call is a hit)."""
    n_calls = [0]

    def factory(k):
        n_calls[0] += 1
        return k

    cache = LazyCache(factory=factory, name="t_warmup_dup")
    cache.warmup([4, 4, 4])
    assert n_calls[0] == 1


# ---------------------------------------------------------------------------
# JAX Tracer special-case: must NOT cache traced values
# ---------------------------------------------------------------------------

def test_lazy_cache_does_not_cache_jax_tracer_results():
    """If the factory returns a ``jax.core.Tracer`` (happens when a
    cache miss occurs inside a ``jit``-traced function), the production
    code returns the traced value *without* caching it. The next call
    (outside the trace) must miss again so a concrete value can be
    materialised."""

    concrete = jnp.asarray(7.0)

    def factory(_):
        # Return a Tracer when called inside jit, concrete jnp array outside.
        return concrete + 1.0  # this is concrete when called normally

    cache = LazyCache(factory=factory, name="t_tracer")

    # Drive a traced call: inside jit, ``concrete + 1.0`` becomes a Tracer.
    # We assert the cache is empty after the traced call.
    @jax.jit
    def traced(x):
        # Use ``x`` so the function actually traces.
        val = cache.get("k_tracer")
        return val + x

    _ = traced(jnp.asarray(0.0))
    # Production contract: tracer was returned but NOT inserted.
    assert "k_tracer" not in cache._cache, (
        "Tracer values must not be cached (production special-case in "
        "LazyCache.get)"
    )

    # Now a plain (untraced) call: factory runs again, concrete value cached.
    out = cache.get("k_tracer")
    assert "k_tracer" in cache._cache
    assert float(out) == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------

def test_lazy_cache_repr_reports_name_and_size():
    cache = LazyCache(factory=lambda k: k, name="my_cache")
    assert repr(cache) == "LazyCache(name=my_cache, size=0)"
    cache.get(1)
    cache.get(2)
    assert repr(cache) == "LazyCache(name=my_cache, size=2)"
    cache.clear()
    assert repr(cache) == "LazyCache(name=my_cache, size=0)"


# ---------------------------------------------------------------------------
# CacheSystem triple-tier semantics
# ---------------------------------------------------------------------------

def _make_np_payload(key):
    """Master factory: returns a nested structure mixing np.ndarray,
    tuples and lists — exercises the recursive convert/extract paths."""
    arr = np.asarray([float(key), float(key) + 1.0], dtype=np.float64)
    scalar = np.asarray(float(key) * 2.0)  # 0-d array
    return (arr, [scalar, arr])


def test_cache_system_np_tier_runs_master_factory_once():
    """The np tier caches the result of ``master_factory`` and never
    recomputes for the same key."""
    n_calls = [0]

    def master(k):
        n_calls[0] += 1
        return _make_np_payload(k)

    cs = CacheSystem(master_factory=master)
    a = cs.np[5]
    b = cs.np[5]
    assert a is b
    assert n_calls[0] == 1


def test_cache_system_jnp_tier_derives_from_np_and_preserves_structure():
    """The jnp tier converts ndarrays to jax arrays while preserving
    container types (tuple stays tuple, list stays list)."""
    cs = CacheSystem(master_factory=_make_np_payload)
    jnp_payload = cs.jnp[3]
    np_payload = cs.np[3]

    # Top-level tuple preserved.
    assert isinstance(jnp_payload, tuple)
    assert len(jnp_payload) == 2

    # First element: ndarray -> jax array, values match.
    first = jnp_payload[0]
    assert isinstance(first, jax.Array)
    np.testing.assert_array_equal(np.asarray(first), np_payload[0])

    # Second element: list preserved as list.
    second = jnp_payload[1]
    assert isinstance(second, list)
    assert len(second) == 2
    assert isinstance(second[0], jax.Array)
    assert isinstance(second[1], jax.Array)
    np.testing.assert_array_equal(np.asarray(second[1]), np_payload[1][1])


def test_cache_system_static_tier_extracts_python_scalars_and_tuples():
    """The static tier converts 0-d ndarrays to Python scalars and
    n-d ndarrays to nested tuples (for XLA static injection)."""
    cs = CacheSystem(master_factory=_make_np_payload)
    static_payload = cs.static[4]

    assert isinstance(static_payload, tuple)
    # First element was a 1-d array -> tuple of Python floats.
    first = static_payload[0]
    assert isinstance(first, tuple)
    assert first == (4.0, 5.0)
    # Second element: list preserved; inside, 0-d ndarray -> scalar.
    second = static_payload[1]
    assert isinstance(second, list)
    assert second[0] == 8.0  # scalar from 0-d ndarray
    assert isinstance(second[1], tuple)
    assert second[1] == (4.0, 5.0)


def test_cache_system_derived_caches_memoize_independently():
    """Calling jnp[k] twice runs the derivation factory only once even
    though it also hits the np tier."""
    np_calls = [0]

    def master(k):
        np_calls[0] += 1
        return _make_np_payload(k)

    cs = CacheSystem(master_factory=master)
    a = cs.jnp[2]
    b = cs.jnp[2]
    assert a is b
    # np factory ran once (from the first jnp derivation); the second
    # jnp[2] is a direct hit on the jnp cache.
    assert np_calls[0] == 1


def test_cache_system_jnp_tier_rejects_unsupported_payload_type():
    """``_derive_gpu_data`` raises TypeError on anything that isn't
    ndarray / tuple / list (e.g. a dict or a bare Python int)."""
    cs = CacheSystem(master_factory=lambda k: {"bad": 1})
    with pytest.raises(TypeError, match="Unsupported data type"):
        cs.jnp[0]


def test_cache_system_static_tier_rejects_unsupported_payload_type():
    """``_derive_static_data`` raises TypeError on anything that isn't
    ndarray / tuple / list."""
    cs = CacheSystem(master_factory=lambda k: {"bad": 1})
    with pytest.raises(TypeError, match="Unsupported data type for static"):
        cs.static[0]


def test_cache_system_clear_is_per_tier():
    """clear() is owned by each LazyCache tier — clearing one tier does
    not flush the others. (Documents current behaviour so a future
    change to a top-level cascade is a loud diff.)"""
    cs = CacheSystem(master_factory=_make_np_payload)
    _ = cs.np[1]
    _ = cs.jnp[1]
    _ = cs.static[1]
    cs.np.clear()
    assert 1 not in cs.np._cache
    assert 1 in cs.jnp._cache
    assert 1 in cs.static._cache
