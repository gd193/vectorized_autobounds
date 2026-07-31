#!/usr/bin/env python3
"""Small before/after benchmark for polynomial layout routing refactors.

This intentionally benchmarks existing monomial implementations only.  It is
scoped to the layout-refactor hot paths: small static ``dim <= 3`` and
``degree <= 3`` cases where JAX should unroll coefficient loops at compile time.

Outputs JSON/CSV/Markdown so a refactor branch can compare compile time and
warm runtime without relying on the full test suite.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp

from jnp_bounds import mixed_polynomials_arithmetic as mpa
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

wp: ModuleType | None
try:
    import warp as wp  # type: ignore[import-not-found,no-redef]
except Exception:  # pragma: no cover - metadata only
    wp = None

ArrayTree = Any
DTypeName = Literal["float32", "float64"]
OperationName = Literal[
    "metadata_create_degree_exponents_py",
    "eval_jit",
    "add_jit",
    "integer_power2_jit",
    "enclose_to_degree_minus1_jit",
]
JitOperationName = Literal[
    "eval_jit",
    "add_jit",
    "integer_power2_jit",
    "enclose_to_degree_minus1_jit",
]


def _block_until_ready(tree: ArrayTree) -> None:
    leaves = jax.tree_util.tree_leaves(tree)
    for leaf in leaves:
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _dtype(name: DTypeName) -> Any:
    return jnp.float32 if name == "float32" else jnp.float64


def _coeff_len(dim: int, degree: int) -> int:
    return int(dim_degree_to_coeff_len_cache[(dim, degree)])


def _make_poly(
    dim: int, degree: int, dtype_name: DTypeName, batch_size: int
) -> MixedIntervalPolynomial:
    dtype = _dtype(dtype_name)
    coeff_len = _coeff_len(dim, degree)
    n_real = max(1, coeff_len // 2)
    n_intv = coeff_len - n_real
    base = jnp.linspace(-0.25, 0.25, coeff_len * batch_size, dtype=dtype).reshape(
        coeff_len, batch_size
    )
    real = base[:n_real]
    center = base[n_real:]
    radius = jnp.asarray(0.05, dtype=dtype)
    interval = Interval(center - radius, center + radius)
    if n_intv == 0:
        interval = Interval(
            jnp.empty((0, batch_size), dtype=dtype),
            jnp.empty((0, batch_size), dtype=dtype),
        )
    return MixedIntervalPolynomial.create(real, interval, dim=dim)


def _make_point(dim: int, dtype_name: DTypeName) -> jax.Array:
    dtype = _dtype(dtype_name)
    return jnp.linspace(-0.2, 0.2, dim, dtype=dtype)


def _make_trust_region(dim: int, dtype_name: DTypeName) -> Interval:
    dtype = _dtype(dtype_name)
    lo = jnp.linspace(-0.3, -0.1, dim, dtype=dtype)
    hi = jnp.linspace(0.1, 0.3, dim, dtype=dtype)
    return Interval(lo, hi)


def _time_call(fn: Callable[[], ArrayTree]) -> float:
    start = time.perf_counter()
    out = fn()
    _block_until_ready(out)
    return time.perf_counter() - start


def _bench_metadata(
    dim: int, degree: int, dtype_name: DTypeName, batch_size: int, repeat: int
) -> dict[str, Any]:
    # Pure Python metadata path that Task 4 will change first: create(), degree(), exponents().
    # Coefficient arrays are prepared outside the timed region so this tracks constructor and
    # metadata lookup overhead rather than device allocation/transfer noise.
    prepared = _make_poly(dim, degree, dtype_name, batch_size)
    _block_until_ready(
        (
            prepared.real_coeffs,
            prepared.interval_coeffs.lower,
            prepared.interval_coeffs.upper,
        )
    )
    real_coeffs = prepared.real_coeffs
    interval_coeffs = prepared.interval_coeffs
    timings: list[float] = []
    for _ in range(repeat):
        start = time.perf_counter()
        poly = MixedIntervalPolynomial.create(real_coeffs, interval_coeffs, dim=dim)
        got_degree = poly.degree(dim)
        got_exponents = poly.exponents(dim)
        _block_until_ready(got_exponents)
        if int(got_degree) != degree:
            raise AssertionError((got_degree, degree))
        timings.append(time.perf_counter() - start)
    return _row(
        "metadata_create_degree_exponents_py",
        dim,
        degree,
        dtype_name,
        batch_size,
        None,
        timings,
    )


def _bench_jit_op(
    op: JitOperationName,
    dim: int,
    degree: int,
    dtype_name: DTypeName,
    batch_size: int,
    repeat: int,
) -> dict[str, Any]:
    if op == "eval_jit":
        poly = _make_poly(dim, degree, dtype_name, batch_size)
        x = _make_point(dim, dtype_name)

        @jax.jit
        def fn(p: MixedIntervalPolynomial, x_arg: jax.Array) -> ArrayTree:
            return mpa.eval(p, x_arg)

        def call() -> ArrayTree:
            return fn(poly, x)
    elif op == "add_jit":
        poly_a = _make_poly(dim, degree, dtype_name, batch_size)
        poly_b = _make_poly(dim, degree, dtype_name, batch_size)

        def call() -> ArrayTree:
            return mpa.add(poly_a, poly_b, dim)
    elif op == "integer_power2_jit":
        poly = _make_poly(dim, degree, dtype_name, batch_size)

        def call() -> ArrayTree:
            return mpa.integer_power(poly, 2, dim)
    elif op == "enclose_to_degree_minus1_jit":
        if degree < 1:
            raise ValueError("degree must be >= 1")
        poly = _make_poly(dim, degree, dtype_name, batch_size)
        trust_region = _make_trust_region(dim, dtype_name)

        def call() -> ArrayTree:
            return mpa.enclose_in_trust_region(poly, trust_region, max(0, degree - 1))
    else:  # pragma: no cover
        raise ValueError(op)

    compile_s = _time_call(call)
    warmups = min(3, repeat)
    for _ in range(warmups):
        _time_call(call)
    timings = [_time_call(call) for _ in range(repeat)]
    return _row(op, dim, degree, dtype_name, batch_size, compile_s, timings)


def _row(
    op: str,
    dim: int,
    degree: int,
    dtype_name: str,
    batch_size: int,
    compile_s: float | None,
    timings: list[float],
) -> dict[str, Any]:
    mean_s = statistics.fmean(timings)
    median_s = statistics.median(timings)
    return {
        "backend": "jax",
        "operation": op,
        "basis": "monomial",
        "dimension": dim,
        "degree": degree,
        "coeff_len": _coeff_len(dim, degree),
        "dtype": dtype_name,
        "batch_size": batch_size,
        "precision_mode": "default",
        "compile_plus_first_run_s": compile_s,
        "warm_mean_s": mean_s,
        "warm_median_s": median_s,
        "warm_min_s": min(timings),
        "warm_max_s": max(timings),
        "warm_repeat": len(timings),
    }


def _metadata(args: argparse.Namespace) -> dict[str, Any]:
    devices = jax.devices()
    default_backend = jax.default_backend()
    return {
        "command": " ".join(sys.argv),
        "cwd": os.getcwd(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "jax_version": jax.__version__,
        "jaxlib_version": getattr(jax.lib, "__version__", None),
        "warp_version": getattr(wp, "__version__", None) if wp is not None else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "jax_platform_name": os.environ.get("JAX_PLATFORM_NAME"),
        "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
        "default_backend": default_backend,
        "devices": [str(d) for d in devices],
        "benchmark_args": vars(args),
    }


def _write_outputs(
    rows: list[dict[str, Any]], metadata: dict[str, Any], out_dir: Path, prefix: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata, "rows": rows}
    json_path = out_dir / f"{prefix}.json"
    csv_path = out_dir / f"{prefix}.csv"
    md_path = out_dir / f"{prefix}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Polynomial layout routing baseline", "", "## Metadata", ""]
    for key in (
        "cuda_visible_devices",
        "default_backend",
        "devices",
        "jax_version",
        "jaxlib_version",
        "warp_version",
        "jax_enable_x64",
    ):
        lines.append(f"- **{key}**: `{metadata.get(key)}`")
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| op | dim | deg | dtype | batch | coeffs | compile+first ms | warm median us | warm mean us |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        compile_ms = (
            ""
            if r["compile_plus_first_run_s"] is None
            else f"{1000 * r['compile_plus_first_run_s']:.3f}"
        )
        lines.append(
            f"| {r['operation']} | {r['dimension']} | {r['degree']} | {r['dtype']} | "
            f"{r['batch_size']} | {r['coeff_len']} | {compile_ms} | "
            f"{1e6 * r['warm_median_s']:.3f} | {1e6 * r['warm_mean_s']:.3f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "json": str(json_path),
                "csv": str(csv_path),
                "markdown": str(md_path),
                "rows": len(rows),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dims", default="1,2,3", help="comma-separated dimensions")
    parser.add_argument("--degrees", default="1,2,3", help="comma-separated degrees")
    parser.add_argument(
        "--dtypes", default="float32", help="comma-separated: float32,float64"
    )
    parser.add_argument(
        "--batch-sizes", default="1,1024", help="comma-separated batch/data-shape sizes"
    )
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument(
        "--operations",
        default="metadata_create_degree_exponents_py,eval_jit,add_jit,integer_power2_jit,enclose_to_degree_minus1_jit",
        help="comma-separated operations to run",
    )
    parser.add_argument("--out-dir", default="benchmark_results")
    parser.add_argument("--prefix", default="layout_routing_baseline")
    args = parser.parse_args()

    dims = [int(x) for x in args.dims.split(",") if x]
    degrees = [int(x) for x in args.degrees.split(",") if x]
    dtypes = [x for x in args.dtypes.split(",") if x]
    batches = [int(x) for x in args.batch_sizes.split(",") if x]
    operations = [x for x in args.operations.split(",") if x]
    valid_operations = {
        "metadata_create_degree_exponents_py",
        "eval_jit",
        "add_jit",
        "integer_power2_jit",
        "enclose_to_degree_minus1_jit",
    }
    unknown_operations = set(operations) - valid_operations
    if unknown_operations:
        raise ValueError(f"Unknown operations: {sorted(unknown_operations)}")

    rows: list[dict[str, Any]] = []
    for dtype_name in dtypes:
        if dtype_name not in ("float32", "float64"):
            raise ValueError(dtype_name)
        for batch_size in batches:
            for dim in dims:
                for degree in degrees:
                    if "metadata_create_degree_exponents_py" in operations:
                        rows.append(
                            _bench_metadata(
                                dim, degree, dtype_name, batch_size, args.repeat
                            )
                        )
                    for op in cast(
                        tuple[JitOperationName, ...],
                        tuple(
                            x
                            for x in operations
                            if x != "metadata_create_degree_exponents_py"
                        ),
                    ):
                        rows.append(
                            _bench_jit_op(
                                op, dim, degree, dtype_name, batch_size, args.repeat
                            )
                        )
    _write_outputs(rows, _metadata(args), Path(args.out_dir), args.prefix)


if __name__ == "__main__":
    main()
