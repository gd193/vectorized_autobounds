"""Test-helpers with rigorous numerical-tolerance discipline.

Tolerances scale with **machine eps × magnitude × op-specific ulp budget**
per-element, not with a global `atol`. This catches near-zero false
positives that fixed-`atol` checking misses.

Caller-side discipline:

  - `assert_close(actual, expected, n_ulp=K, ...)` — equality up to K ulps
    per element. Pick K based on the op's worst-case rounding accumulation:

      n_ulp=1   single fused op (add, sub, mul, sqrt) — bit-precise modulo
                final-bit rounding. Use this when the test should pass
                bit-equally on a correct implementation.

      n_ulp=4   small fixed chain: 4-corner enumeration, or 1 fused mul-
                add chain. Standard for pure-jax binary ops.

      n_ulp=K   K-deep accumulation (sum, prod, dot product over K
                elements). Use n_ulp = K to bound worst-case error.

      n_ulp=16  small JIT-compiled function with internal reordering
                where exact ulp count is hard to predict.

  - `assert_brackets(interval, value, n_ulp=1, ...)` — `lower ≤ value ≤ upper`
    with at most n_ulp slop on each side (default 1, since bound validity
    should hold at machine precision).

  - `assert_dtype(arr, dtype)` — exact dtype match, no implicit promotion.

Failure messages report worst-element location, raw diff, tolerance, and
the actual ulp distance so debugging is mechanical.
"""

import numpy as np


def _eps_for(dtype):
    """Machine epsilon for the given (numpy) floating dtype."""
    if not np.issubdtype(dtype, np.floating):
        raise TypeError(f"_eps_for requires a floating dtype, got {dtype!r}")
    return np.finfo(dtype).eps


def _abs_floor_for(dtype):
    """Floor on |expected| used in tolerance scaling, to handle
    near-zero expected values where ulp scaling collapses to zero.

    Default = `eps`: this absorbs cancellation noise where expected
    underflows but actual is at the rounding floor."""
    return _eps_for(dtype)


def _per_elem_tol(expected, *, n_ulp, dtype, abs_floor=None):
    """Per-element tolerance array.

    tol[i] = n_ulp × eps × max(|expected[i]|, abs_floor)

    Element-wise, so a single near-zero expected doesn't loosen
    tolerance for the rest of the array."""
    if abs_floor is None:
        abs_floor = _abs_floor_for(dtype)
    eps = _eps_for(dtype)
    return n_ulp * eps * np.maximum(np.abs(expected), abs_floor)


def assert_close(actual, expected, *, n_ulp=4, dtype=None, abs_floor=None, msg=""):
    """Assert |actual - expected| ≤ n_ulp × eps × max(|expected|, abs_floor)
    per element.

    Args:
      actual, expected: array-like. Compared element-wise; shapes must match.
      n_ulp: ulp budget. Pick based on the operation's worst-case rounding
        accumulation. See module docstring for guidance.
      dtype: which dtype's eps to use. Defaults to expected's dtype. Pass
        explicitly when the actual and expected have different dtypes
        (e.g. ground-truth in fp64 vs computed in fp32).
      abs_floor: magnitude floor for the tolerance scaling (handles
        near-zero expected). Defaults to `eps` of the chosen dtype.
      msg: prefix for the failure message.

    On failure, raises AssertionError with the worst element's location,
    raw diff, tolerance, and ulp distance.
    """
    a = np.asarray(actual)
    e = np.asarray(expected)

    if a.shape != e.shape:
        raise AssertionError(f"{msg}shape mismatch: actual {a.shape} vs expected {e.shape}")

    use_dtype = dtype if dtype is not None else e.dtype
    if not np.issubdtype(use_dtype, np.floating):
        # Integer / bool — exact comparison, no tolerance.
        if not np.array_equal(a, e):
            mismatches = int(np.sum(a != e))
            raise AssertionError(
                f"{msg}integer arrays differ: {mismatches} mismatches (actual={a}, expected={e})"
            )
        return

    tol = _per_elem_tol(e, n_ulp=n_ulp, dtype=use_dtype, abs_floor=abs_floor)
    diff = np.abs(a.astype(np.float64) - e.astype(np.float64))

    bad = diff > tol
    if not np.any(bad):
        return

    eps = _eps_for(use_dtype)
    floor = abs_floor if abs_floor is not None else _abs_floor_for(use_dtype)
    # ulp distance per element (not just the worst — useful for context)
    ulp_dist = diff / (eps * np.maximum(np.abs(e), floor))
    worst_idx = np.unravel_index(np.argmax(ulp_dist), ulp_dist.shape)
    n_bad = int(np.sum(bad))

    raise AssertionError(
        f"{msg}arrays differ in {n_bad}/{a.size} elements "
        f"(n_ulp budget = {n_ulp}, dtype = {use_dtype}):\n"
        f"  worst at index {worst_idx}:\n"
        f"    actual   = {a[worst_idx]!r}\n"
        f"    expected = {e[worst_idx]!r}\n"
        f"    diff     = {float(diff[worst_idx]):.3e}\n"
        f"    tol      = {float(tol[worst_idx]):.3e}\n"
        f"    ulp dist = {float(ulp_dist[worst_idx]):.2f}  "
        f"(budget {n_ulp})"
    )


def assert_brackets(interval, value, *, n_ulp=1, dtype=None, abs_floor=None, msg=""):
    """Assert `interval.lower ≤ value ≤ interval.upper` per element, with
    at most `n_ulp` slop on each side.

    Bound validity SHOULD hold at machine precision (n_ulp=1 default).
    Increase only when the bound construction includes documented
    widening (e.g. WIDEN_MATMUL adds ~2*eps slack).

    Args:
      interval: an object with `.lower` and `.upper` array-like
        attributes, OR a plain array (degenerate point bracket where
        lower = upper = the array).
      value: array-like, same shape as interval.lower / interval.upper.
      n_ulp: tolerance budget per side. Default 1.
      dtype, abs_floor, msg: as in assert_close.
    """
    if hasattr(interval, "lower") and hasattr(interval, "upper"):
        lo = np.asarray(interval.lower)
        hi = np.asarray(interval.upper)
    else:
        # Degenerate: a plain array is treated as a point bracket.
        # Common when an ipoly.eval result has no interval coeffs and
        # therefore returns a bare ndarray rather than an Interval.
        arr = np.asarray(interval)
        lo = arr
        hi = arr
    v = np.asarray(value)

    if lo.shape != hi.shape:
        raise AssertionError(f"{msg}interval lower/upper shape mismatch: {lo.shape} vs {hi.shape}")
    if v.shape != lo.shape:
        raise AssertionError(f"{msg}value shape {v.shape} doesn't match interval shape {lo.shape}")

    use_dtype = dtype if dtype is not None else v.dtype
    if not np.issubdtype(use_dtype, np.floating):
        # Integer interval: exact bracketing.
        if not (np.all(lo <= v) and np.all(v <= hi)):
            raise AssertionError(f"{msg}value {v} not in integer interval [{lo}, {hi}]")
        return

    # Tolerance computed against the value's magnitude (the thing being
    # bracketed); slop applies symmetrically on each side.
    slop = _per_elem_tol(v, n_ulp=n_ulp, dtype=use_dtype, abs_floor=abs_floor)

    below = (lo - v) > slop  # lo > v + slop  → lower bound violated
    above = (v - hi) > slop  # v > hi + slop  → upper bound violated

    if not (np.any(below) or np.any(above)):
        return

    if np.any(below):
        idx = np.unravel_index(np.argmax(lo - v), lo.shape)
        raise AssertionError(
            f"{msg}lower bound violated at {idx}:\n"
            f"  lower = {lo[idx]!r}\n"
            f"  value = {v[idx]!r}\n"
            f"  diff  = {float((lo - v)[idx]):.3e}, "
            f"slop  = {float(slop[idx]):.3e}  (n_ulp={n_ulp})"
        )
    idx = np.unravel_index(np.argmax(v - hi), hi.shape)
    raise AssertionError(
        f"{msg}upper bound violated at {idx}:\n"
        f"  upper = {hi[idx]!r}\n"
        f"  value = {v[idx]!r}\n"
        f"  diff  = {float((v - hi)[idx]):.3e}, "
        f"slop  = {float(slop[idx]):.3e}  (n_ulp={n_ulp})"
    )


def assert_dtype(arr, dtype, *, msg=""):
    """Assert exact dtype match (no implicit promotion accepted)."""
    actual = np.asarray(arr).dtype
    expected = np.dtype(dtype)
    if actual != expected:
        raise AssertionError(f"{msg}dtype mismatch: actual {actual}, expected {expected}")


def warp_plan(
    inner,
    *,
    primitive,
    algorithm,
    degree=2,
    fused=True,
    params=(),
    supplied_range=None,
    image=False,
    bias=None,
    prepare_matmul=0,
):
    """Resolve a plan for direct Warp adapter tests."""
    from jnp_bounds.primitives import dispatch

    backend = "warp_fused" if fused else "warp"
    selection = dispatch.Selection(degree, inner.dim, algorithm, backend)
    return dispatch.plan(
        primitive,
        inner,
        selection,
        params,
        image=image,
        supplied_range=supplied_range is not None,
        epilogue="affine" if bias is not None or prepare_matmul else None,
    )
