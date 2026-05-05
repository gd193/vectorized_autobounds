"""Parameterized smoke for the (precision_mode × x64 × use_warp) matrix.

Catches regressions like the recent fp32→mixed dispatch bug where
elementwise rewrite rules registered against an x64=True default (fp64)
prototype failed to match fp32-input jaxprs, causing the bound walker
to NotImplementedError on `jit_p`.

Each (mode, x64) cell runs in its own subprocess — `jax_enable_x64` is
process-wide and frozen once jax is imported.

Run:
    pytest testing_notebooks/test_precision_matrix.py -v
or:
    python testing_notebooks/test_precision_matrix.py
"""
import os
import sys
import json
import subprocess
import tempfile
from itertools import product

WORKER_FLAG = "--worker"

# ─── Worker mode ─────────────────────────────────────────────────────

if WORKER_FLAG in sys.argv:
    i = sys.argv.index(WORKER_FLAG)
    precision_mode = sys.argv[i + 1]
    x64 = sys.argv[i + 2] == "1"
    use_warp = sys.argv[i + 3] == "1"
    out_path = sys.argv[i + 4]

    if precision_mode == "None":
        precision_mode = None

    import jax
    if x64:
        jax.config.update("jax_enable_x64", True)
    if precision_mode == "mixed":
        jax.config.update("jax_default_matmul_precision", "highest")

    import jax.numpy as jnp
    import numpy as np
    sys.path.insert(0, "/system/user/volkmann/vectorized_autobounds/src")
    from jnp_bounds import autobounds as ab

    storage_dt = jnp.float64 if precision_mode == "fp64" else jnp.float32
    NP_DT = np.float64 if storage_dt == jnp.float64 else np.float32

    rng = np.random.default_rng(0)
    W = jnp.asarray(rng.normal(size=(32, 3)).astype(NP_DT) * 0.5)

    def f(x):
        return jax.nn.softplus(W @ x)

    result = {"precision_mode": precision_mode, "x64": x64, "use_warp": use_warp}
    try:
        bound_fn = ab.taylor_bounds(
            f, 2, use_warp=use_warp, precision_mode=precision_mode)
        x0 = jnp.array([0.1, -0.05, 0.2], dtype=storage_dt)
        ts = jnp.array(0.05, dtype=storage_dt)
        b = bound_fn(x0, trust_region_size=ts)
        real = np.asarray(b.polynomial_enclosure.real_coeffs)
        result["ok"] = True
        result["real_dtype"] = str(real.dtype)
        result["real_shape"] = list(real.shape)
        result["real_finite"] = bool(np.all(np.isfinite(real)))
    except Exception as e:
        result["ok"] = False
        result["err_type"] = type(e).__name__
        result["err"] = str(e)[:300]

    with open(out_path, "w") as fp:
        json.dump(result, fp)
    sys.exit(0)


# ─── Orchestrator ────────────────────────────────────────────────────

def _run_cell(precision_mode, x64, use_warp):
    """Spawn one worker subprocess; return parsed result dict."""
    out = tempfile.NamedTemporaryFile(suffix=".json", delete=False).name
    rc = subprocess.run([
        sys.executable, sys.argv[0],
        WORKER_FLAG,
        "None" if precision_mode is None else precision_mode,
        "1" if x64 else "0",
        "1" if use_warp else "0",
        out,
    ], capture_output=True, timeout=120)
    if rc.returncode != 0 and not os.path.exists(out):
        return {"ok": False, "err_type": "WorkerCrash",
                "err": rc.stderr.decode()[-300:]}
    if os.path.getsize(out) == 0:
        return {"ok": False, "err_type": "WorkerEmptyOutput",
                "err": rc.stderr.decode()[-300:]}
    with open(out) as fp:
        return json.load(fp)


def _expected_skip(precision_mode, x64):
    """Return reason if combo is invalid, else None."""
    # mixed mode REQUIRES x64 — bound walk allocates fp64 intermediates
    if precision_mode == "mixed" and not x64:
        return "mixed precision requires x64=True"
    # fp64 mode REQUIRES x64
    if precision_mode == "fp64" and not x64:
        return "fp64 storage requires x64=True"
    return None


# ─── pytest entry ────────────────────────────────────────────────────

try:
    import pytest

    @pytest.mark.parametrize("precision_mode", [None, "fp32", "mixed", "fp64"])
    @pytest.mark.parametrize("x64", [False, True])
    @pytest.mark.parametrize("use_warp", [False, True])
    def test_taylor_bounds_dispatch(precision_mode, x64, use_warp):
        skip = _expected_skip(precision_mode, x64)
        if skip:
            pytest.skip(skip)
        r = _run_cell(precision_mode, x64, use_warp)
        assert r["ok"], (
            f"precision_mode={precision_mode!r} x64={x64} use_warp={use_warp}: "
            f"{r.get('err_type')}: {r.get('err')}"
        )
        assert r["real_finite"], "non-finite bound coefficients"
        # Storage dtype contract: fp32 in fp32/None/mixed, fp64 in fp64
        expected_dt = "float64" if precision_mode == "fp64" else "float32"
        assert r["real_dtype"] == expected_dt, (
            f"expected {expected_dt}, got {r['real_dtype']} for "
            f"precision_mode={precision_mode!r}"
        )
except ImportError:
    pass


# ─── direct-run fallback (no pytest) ─────────────────────────────────

if __name__ == "__main__" and WORKER_FLAG not in sys.argv:
    print(f"{'precision_mode':>16s} {'x64':>5s} {'use_warp':>10s}  result")
    print("-" * 60)
    fails = 0
    for pm, x64, uw in product([None, "fp32", "mixed", "fp64"], [False, True], [False, True]):
        skip = _expected_skip(pm, x64)
        if skip:
            print(f"{str(pm):>16s} {str(x64):>5s} {str(uw):>10s}  SKIP ({skip})")
            continue
        r = _run_cell(pm, x64, uw)
        if r["ok"] and r.get("real_finite"):
            expected_dt = "float64" if pm == "fp64" else "float32"
            if r["real_dtype"] == expected_dt:
                print(f"{str(pm):>16s} {str(x64):>5s} {str(uw):>10s}  OK")
                continue
            else:
                msg = f"dtype mismatch: expected {expected_dt}, got {r['real_dtype']}"
        else:
            msg = f"{r.get('err_type', '?')}: {r.get('err', '?')[:80]}"
        print(f"{str(pm):>16s} {str(x64):>5s} {str(uw):>10s}  FAIL — {msg}")
        fails += 1
    print()
    print(f"{'PASS' if fails == 0 else f'FAIL ({fails} failures)'}")
    sys.exit(0 if fails == 0 else 1)
