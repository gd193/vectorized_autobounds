"""Parameterized smoke for the (precision mode × storage dtype × algorithm) matrix.

Exercises elementwise rewrite rules on fp32 and fp64 input jaxprs.

Each cell runs in its own subprocess — `jax_enable_x64` is
process-wide and frozen once jax is imported.

Run:
    pytest tests/integration/test_precision_matrix.py -v
or:
    python tests/integration/test_precision_matrix.py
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
PRECISION_CELLS = (
    (None, "float32", False),
    (None, "float32", True),
    (None, "float64", True),
    ("fp32", "float32", False),
    ("fp32", "float32", True),
    ("fp64", "float64", True),
)
ALGORITHMS = ("generic", "specialized")

# ─── Worker mode ─────────────────────────────────────────────────────

if WORKER_FLAG in sys.argv:
    i = sys.argv.index(WORKER_FLAG)
    precision_mode = sys.argv[i + 1]
    x64 = sys.argv[i + 2] == "1"
    dtype = sys.argv[i + 3]
    algorithm = sys.argv[i + 4]
    out_path = sys.argv[i + 5]

    if precision_mode == "None":
        precision_mode = None

    import jax

    jax.config.update("jax_enable_x64", x64)

    import jax.numpy as jnp
    import numpy as np

    sys.path.insert(0, str(_REPO_ROOT / "src"))
    from jnp_bounds import autobounds as ab

    storage_dt = np.dtype(dtype)

    rng = np.random.default_rng(0)
    W = jnp.asarray(rng.normal(size=(32, 3)).astype(storage_dt) * 0.5)

    def f(x: jax.Array) -> jax.Array:
        return jax.nn.softplus(W @ x)

    result: dict[str, Any] = {
        "precision_mode": precision_mode,
        "x64": x64,
        "actual_x64": jax.config.x64_enabled,
        "dtype": dtype,
        "algorithm": algorithm,
    }
    try:
        bound_fn = ab.taylor_bounds(
            f,
            2,
            precision_mode=precision_mode,
            composition_algorithm=algorithm,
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
    dtype: str,
    algorithm: str,
    detail: str = "",
) -> dict[str, Any]:
    cell = f"precision_mode={precision_mode!r}, x64={x64}, dtype={dtype}, algorithm={algorithm}"
    return {"ok": False, "err_type": err_type, "err": f"{cell}: {detail}"}


def _run_cell(precision_mode: str | None, x64: bool, dtype: str, algorithm: str) -> dict[str, Any]:
    """Spawn one worker subprocess; return its parsed result dictionary."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fp:
        out = Path(fp.name)

    argv = [
        sys.executable,
        str(_THIS_FILE),
        WORKER_FLAG,
        "None" if precision_mode is None else precision_mode,
        "1" if x64 else "0",
        dtype,
        algorithm,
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
                dtype,
                algorithm,
                "worker exceeded 120 seconds",
            )

        stderr = _process_tail(completed.stderr)
        stdout = _process_tail(completed.stdout)
        output = stderr or stdout
        if completed.returncode != 0:
            detail = f"exit code {completed.returncode}"
            if output:
                detail += f"; output tail: {output}"
            return _worker_error("WorkerCrash", precision_mode, x64, dtype, algorithm, detail)
        if not out.exists() or out.stat().st_size == 0:
            detail = "worker produced no JSON output"
            if output:
                detail += f"; output tail: {output}"
            return _worker_error("WorkerEmptyOutput", precision_mode, x64, dtype, algorithm, detail)
        try:
            with out.open() as fp:
                return json.load(fp)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return _worker_error(
                "WorkerInvalidOutput", precision_mode, x64, dtype, algorithm, str(exc)
            )
    finally:
        out.unlink(missing_ok=True)


# ─── pytest entry ────────────────────────────────────────────────────

try:
    import pytest

    @pytest.mark.parametrize("precision_mode,dtype,x64", PRECISION_CELLS)
    @pytest.mark.parametrize("algorithm", ALGORITHMS)
    def test_taylor_bounds_dispatch(precision_mode, dtype, x64, algorithm, monkeypatch):
        monkeypatch.setenv("JAX_ENABLE_X64", "0" if x64 else "1")
        result = _run_cell(precision_mode, x64, dtype, algorithm)
        assert result.get("actual_x64") is x64, result
        assert result["ok"], result
        assert result["real_finite"], result
        assert result["real_dtype"] == dtype, result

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

        result = _run_cell("fp32", False, "float32", "generic")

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

        result = _run_cell(None, True, "float64", "specialized")

        assert not result["ok"]
        assert result["err_type"] == "WorkerCrash"
        err = str(result["err"])
        assert "exit code 2" in err
        assert "worker stderr" in err

except ImportError:
    pass


# ─── direct-run fallback (no pytest) ─────────────────────────────────

if __name__ == "__main__" and WORKER_FLAG not in sys.argv:
    print(f"{'precision_mode':>16s} {'x64':>5s} {'dtype':>8s} {'algorithm':>11s}  result")
    print("-" * 60)
    fails = 0
    for (mode, dtype, x64), algorithm in product(PRECISION_CELLS, ALGORITHMS):
        result = _run_cell(mode, x64, dtype, algorithm)
        label = f"{mode!s:>16s} {x64!s:>5s} {dtype:>8s} {algorithm:>11s}"
        if result["ok"] and result.get("real_finite"):
            if result["real_dtype"] == dtype:
                print(f"{label}  OK")
                continue
            msg = f"dtype mismatch: expected {dtype}, got {result['real_dtype']}"
        else:
            msg = f"{result.get('err_type', '?')}: {str(result.get('err', '?'))[:80]}"
        print(f"{label}  FAIL — {msg}")
        fails += 1
    print()
    print(f"{'PASS' if fails == 0 else f'FAIL ({fails} failures)'}")
    sys.exit(0 if fails == 0 else 1)
