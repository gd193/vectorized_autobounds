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

import json
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path
from subprocess import TimeoutExpired as WorkerTimeoutExpired
from typing import Any

WORKER_FLAG = "--worker"
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]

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

    jax.config.update("jax_enable_x64", x64)
    if precision_mode == "mixed":
        jax.config.update("jax_default_matmul_precision", "highest")

    import jax.numpy as jnp
    import numpy as np

    sys.path.insert(0, str(_REPO_ROOT / "src"))
    from jnp_bounds import autobounds as ab

    storage_dt = jnp.float64 if precision_mode == "fp64" else jnp.float32
    NP_DT = np.float64 if storage_dt == jnp.float64 else np.float32

    rng = np.random.default_rng(0)
    W = jnp.asarray(rng.normal(size=(32, 3)).astype(NP_DT) * 0.5)

    def f(x: jax.Array) -> jax.Array:
        return jax.nn.softplus(W @ x)

    result: dict[str, Any] = {
        "precision_mode": precision_mode,
        "x64": x64,
        "actual_x64": jax.config.x64_enabled,
        "use_warp": use_warp,
    }
    try:
        implementation = "warp" if use_warp else "jax"
        bound_fn = ab.taylor_bounds(
            f,
            2,
            precision_mode=precision_mode,
            composition_implementation=implementation,
            composition_algorithm="specialized" if use_warp else "generic",
            interval_representation="endpoints",
        )
        x0 = jnp.array([0.1, -0.05, 0.2], dtype=storage_dt)
        ts = jnp.array(0.05, dtype=storage_dt)
        b = bound_fn(x0, trust_region_size=ts)
        real = np.asarray(b.polynomial_enclosure.real_coeffs)
        result["ok"] = True
        result["real_dtype"] = str(real.dtype)
        result["real_shape"] = list(real.shape)
        result["real_finite"] = bool(np.all(np.isfinite(real)))
    except Exception as e:  # noqa: BLE001 - worker records type(e).__name__ into JSON for the orchestrator
        result["ok"] = False
        result["err_type"] = type(e).__name__
        result["err"] = str(e)[:300]

    try:
        with open(out_path, "w") as fp:
            json.dump(result, fp)
    except OSError as exc:
        print(f"failed to write worker output: {exc}", file=sys.stderr)
        sys.exit(2)
    sys.exit(0)


# ─── Orchestrator ────────────────────────────────────────────────────


def _process_tail(value: object) -> str:
    """Return a short, readable subprocess output tail."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return str(value)[-300:]


def _worker_error(
    err_type: str,
    precision_mode: str | None,
    x64: bool,
    use_warp: bool,
    detail: str = "",
) -> dict[str, Any]:
    cell = f"precision_mode={precision_mode!r}, x64={x64}, use_warp={use_warp}"
    return {"ok": False, "err_type": err_type, "err": f"{cell}: {detail}"}


def _run_cell(precision_mode: str | None, x64: bool, use_warp: bool) -> dict[str, Any]:
    """Spawn one worker subprocess; return its parsed result dictionary."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fp:
        out = Path(fp.name)

    argv = [
        sys.executable,
        str(_THIS_FILE),
        WORKER_FLAG,
        "None" if precision_mode is None else precision_mode,
        "1" if x64 else "0",
        "1" if use_warp else "0",
        str(out),
    ]
    try:
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                timeout=120,
                check=False,
            )
        except WorkerTimeoutExpired:
            return _worker_error(
                "WorkerTimeout",
                precision_mode,
                x64,
                use_warp,
                "worker exceeded 120 seconds",
            )

        stderr = _process_tail(completed.stderr)
        stdout = _process_tail(completed.stdout)
        output = stderr or stdout
        if completed.returncode != 0:
            detail = f"exit code {completed.returncode}"
            if output:
                detail += f"; output tail: {output}"
            return _worker_error("WorkerCrash", precision_mode, x64, use_warp, detail)
        if not out.exists() or out.stat().st_size == 0:
            detail = "worker produced no JSON output"
            if output:
                detail += f"; output tail: {output}"
            return _worker_error("WorkerEmptyOutput", precision_mode, x64, use_warp, detail)
        try:
            with out.open() as fp:
                return json.load(fp)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return _worker_error("WorkerInvalidOutput", precision_mode, x64, use_warp, str(exc))
    finally:
        out.unlink(missing_ok=True)


def _expected_skip(precision_mode: str | None, x64: bool) -> str | None:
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
    @pytest.mark.parametrize("use_warp", [False, pytest.param(True, marks=pytest.mark.warp)])
    def test_taylor_bounds_dispatch(precision_mode, x64, use_warp, monkeypatch):
        skip = _expected_skip(precision_mode, x64)
        if skip:
            pytest.skip(skip)
        monkeypatch.setenv("JAX_ENABLE_X64", "0" if x64 else "1")
        r = _run_cell(precision_mode, x64, use_warp)
        assert r.get("actual_x64") is x64, r
        if use_warp and precision_mode == "mixed":
            assert not r["ok"] and r["err_type"] == "ValueError"
            assert "mixed precision" in r["err"]
            return
        assert r["ok"], (
            f"precision_mode={precision_mode!r} x64={x64} use_warp={use_warp}: "
            f"{r.get('err_type')}: {r.get('err')}"
        )
        assert r["real_finite"], "non-finite bound coefficients"
        # Storage dtype contract: fp32 in fp32/None/mixed, fp64 in fp64
        expected_dt = "float64" if precision_mode == "fp64" else "float32"
        assert r["real_dtype"] == expected_dt, (
            f"expected {expected_dt}, got {r['real_dtype']} for precision_mode={precision_mode!r}"
        )

    def test_run_cell_invokes_this_module_and_cleans_output(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen: dict[str, list[str]] = {}

        def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            seen["argv"] = argv
            Path(argv[-1]).write_text(
                json.dumps({"ok": True, "real_finite": True, "real_dtype": "float32"})
            )
            return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")

        monkeypatch.setattr(sys, "argv", ["/path/to/pytest", "-q"])
        monkeypatch.setattr(subprocess, "run", fake_run)

        result = _run_cell("fp32", False, False)

        assert result["ok"]
        assert seen["argv"][1] == str(_THIS_FILE)
        assert not Path(seen["argv"][-1]).exists()

    def test_run_cell_nonzero_is_crash_even_with_precreated_output(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            assert Path(argv[-1]).exists()
            return subprocess.CompletedProcess(
                argv, 2, stdout=b"worker stdout", stderr=b"worker stderr"
            )

        monkeypatch.setattr(subprocess, "run", fake_run)

        result = _run_cell(None, True, False)

        assert not result["ok"]
        assert result["err_type"] == "WorkerCrash"
        err = str(result["err"])
        assert "exit code 2" in err
        assert "worker stderr" in err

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
            print(f"{pm!s:>16s} {x64!s:>5s} {uw!s:>10s}  SKIP ({skip})")
            continue
        r = _run_cell(pm, x64, uw)
        if (
            uw
            and pm == "mixed"
            and not r["ok"]
            and r.get("err_type") == "ValueError"
            and "mixed precision" in r.get("err", "")
        ):
            print(f"{pm!s:>16s} {x64!s:>5s} {uw!s:>10s}  OK (unsupported mode rejected)")
            continue
        if r["ok"] and r.get("real_finite"):
            expected_dt = "float64" if pm == "fp64" else "float32"
            if r["real_dtype"] == expected_dt:
                print(f"{pm!s:>16s} {x64!s:>5s} {uw!s:>10s}  OK")
                continue
            else:
                msg = f"dtype mismatch: expected {expected_dt}, got {r['real_dtype']}"
        else:
            msg = f"{r.get('err_type', '?')}: {str(r.get('err', '?'))[:80]}"
        print(f"{pm!s:>16s} {x64!s:>5s} {uw!s:>10s}  FAIL — {msg}")
        fails += 1
    print()
    print(f"{'PASS' if fails == 0 else f'FAIL ({fails} failures)'}")
    sys.exit(0 if fails == 0 else 1)
