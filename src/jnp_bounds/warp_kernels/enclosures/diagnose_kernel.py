"""
Diagnose warp enclosure kernels: registers, spills, occupancy, branch density.

Usage (single kernel):
    conda run -n jax_env bash -c 'CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
      python src/jnp_bounds/warp_kernels/enclosures/diagnose_kernel.py \
      --func exp --degree 2 --dtype float32'

Usage (all kernels):
    conda run -n jax_env bash -c 'CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
      python src/jnp_bounds/warp_kernels/enclosures/diagnose_kernel.py --all'

Options:
    --func        Function name (abs, exp, log, sigmoid, softplus, swish, relu, leaky_relu, gelu, hard_silu)
    --degree      Taylor degree (1, 2, 3)
    --dtype       float32 or float64
    --all         Diagnose all (func, degree, dtype) combinations
    --sass        Also dump SASS and count branch instructions
    --cu          Print generated CUDA C++ source
"""

import argparse
import csv
import glob
import math
import os
import re
import subprocess
import sys
import tempfile

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

import shutil

import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import get_elementwise_enclosures
from jnp_bounds.warp_kernels.utils.types import get_enclosure_types

# Clear warp cache before any compilation to avoid diagnosing stale artifacts
_warp_cache = os.path.expanduser(f"~/.cache/warp/{wp.__version__}")
if os.path.isdir(_warp_cache):
    shutil.rmtree(_warp_cache)

FUNC_MAP = {
    name: FUNCTION_NAME_MAP[name]
    for name in [
        "abs",
        "exp",
        "log",
        "sigmoid",
        "softplus",
        "swish",
        "relu",
        "leaky_relu",
        "gelu",
        "hard_silu",
    ]
}

# SM_86 (A40) specs
SM_MAX_REGS = 65536
SM_MAX_WARPS = 48
REG_ALLOC_GRAN = 8  # registers allocated in multiples of 8


# ---------------------------------------------------------------------------
# Compile a single kernel and return cache dir path
# ---------------------------------------------------------------------------


def compile_kernel(func_name, degree, wp_dtype):
    """Compile one enclosure kernel, return (kernel, cache_dir_path)."""
    func_id = FUNC_MAP[func_name]
    encs = get_elementwise_enclosures(wp_dtype, degree)
    enc_fn = encs[func_id]

    LinearEnc, QuadraticEnc, _CubicEnc = get_enclosure_types(wp_dtype)

    if degree == 1:

        @wp.kernel(enable_backward=False)
        def kern(
            x0: wp.array(dtype=wp_dtype),
            arg_l: wp.array(dtype=wp_dtype),
            arg_u: wp.array(dtype=wp_dtype),
            out: wp.array(dtype=LinearEnc),
        ):
            tid = wp.tid()
            out[tid] = enc_fn(x0[tid], arg_l[tid], arg_u[tid])

        out = wp.zeros(1, dtype=LinearEnc)
    elif degree == 2:

        @wp.kernel(enable_backward=False)
        def kern(
            x0: wp.array(dtype=wp_dtype),
            arg_l: wp.array(dtype=wp_dtype),
            arg_u: wp.array(dtype=wp_dtype),
            out: wp.array(dtype=QuadraticEnc),
        ):
            tid = wp.tid()
            out[tid] = enc_fn(x0[tid], arg_l[tid], arg_u[tid])

        out = wp.zeros(1, dtype=QuadraticEnc)
    else:  # degree 3

        @wp.kernel(enable_backward=False)
        def kern(
            x0: wp.array(dtype=wp_dtype),
            arg_l: wp.array(dtype=wp_dtype),
            arg_u: wp.array(dtype=wp_dtype),
            out_p0: wp.array(dtype=wp_dtype),
            out_p1: wp.array(dtype=wp_dtype),
            out_p2: wp.array(dtype=wp_dtype),
            out_p3l: wp.array(dtype=wp_dtype),
            out_p3u: wp.array(dtype=wp_dtype),
        ):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1[tid] = res.p1
            out_p2[tid] = res.p2
            out_p3l[tid] = res.p3_l
            out_p3u[tid] = res.p3_u

        out = None

    # Launch once to trigger compilation
    x0 = wp.array([1.0], dtype=wp_dtype)
    al = wp.array([0.5], dtype=wp_dtype)
    au = wp.array([1.5], dtype=wp_dtype)
    if degree <= 2:
        wp.launch(kern, dim=1, inputs=[x0, al, au, out])
    else:
        p0 = wp.zeros(1, dtype=wp_dtype)
        p1 = wp.zeros(1, dtype=wp_dtype)
        p2 = wp.zeros(1, dtype=wp_dtype)
        p3l = wp.zeros(1, dtype=wp_dtype)
        p3u = wp.zeros(1, dtype=wp_dtype)
        wp.launch(kern, dim=1, inputs=[x0, al, au, p0, p1, p2, p3l, p3u])
    wp.synchronize()

    # Find cache directory
    mod = kern.module
    h = mod.hash_module().hex()[:7]
    cache = os.path.expanduser(f"~/.cache/warp/{wp.__version__}")
    dirs = [d for d in glob.glob(os.path.join(cache, f"*{h}*")) if os.path.isdir(d)]
    if not dirs:
        raise RuntimeError(f"Cache dir not found for hash {h}")

    return kern, dirs[0]


# ---------------------------------------------------------------------------
# Analyze .cu source
# ---------------------------------------------------------------------------


def analyze_cu(cache_dir):
    """Analyze generated CUDA C++ source."""
    cu_files = glob.glob(os.path.join(cache_dir, "*.cu"))
    if not cu_files:
        return {"cu_lines": 0, "entry_points": 0, "device_calls": 0, "cu_path": None}

    cu_path = cu_files[0]
    with open(cu_path) as f:
        source = f.read()

    lines = source.split("\n")
    entry_points = len(re.findall(r"__global__", source))
    # device function calls (non-intrinsic) suggest non-inlined helpers
    device_calls = len(re.findall(r"__device__", source))

    return {
        "cu_lines": len(lines),
        "entry_points": entry_points,
        "device_calls": device_calls,
        "cu_path": cu_path,
    }


# ---------------------------------------------------------------------------
# Run ptxas and parse output
# ---------------------------------------------------------------------------


def run_ptxas(cache_dir, arch):
    """Run ptxas -v on PTX, return parsed metrics and cubin path."""
    ptx_files = glob.glob(os.path.join(cache_dir, f"*.sm{arch}.ptx"))
    if not ptx_files:
        # Try any .ptx
        ptx_files = glob.glob(os.path.join(cache_dir, "*.ptx"))
    if not ptx_files:
        return None, None

    ptx_path = ptx_files[0]

    # Strip trailing null bytes and whitespace, then re-add a final newline
    # — ptxas (CUDA 12.9+) errors on EOF without a trailing line break.
    with open(ptx_path, "rb") as f:
        raw = f.read()
    cleaned = raw.rstrip(b"\x00\r\n\t ") + b"\n"

    tmp_ptx = tempfile.NamedTemporaryFile(suffix=".ptx", delete=False)
    tmp_cubin = tempfile.NamedTemporaryFile(suffix=".cubin", delete=False)
    tmp_ptx.write(cleaned)
    tmp_ptx.close()
    tmp_cubin.close()

    # Resolve ptxas: bare name may not be on PATH — fall back to the JAX
    # env install (CUDA 12.9) which is the only one new enough for sm_120.
    ptxas_bin = shutil.which("ptxas") or "/system/apps/userenv/volkmann/jax_env/bin/ptxas"

    try:
        result = subprocess.run(
            [ptxas_bin, "-v", f"-arch=sm_{arch}", tmp_ptx.name, "-o", tmp_cubin.name],
            capture_output=True,
            text=True,
            timeout=60,
        )
        output = result.stdout + result.stderr

        metrics = {
            "registers": 0,
            "spill_stores": 0,
            "spill_loads": 0,
            "stack_frame": 0,
            "smem": 0,
            "cmem": 0,
            "ptxas_raw": output,
        }

        # Parse forward kernel stats (there should be only one entry with enable_backward=False)
        # Look for "Function properties" then registers
        fn_blocks = re.split(r"Compiling entry function", output)
        for block in fn_blocks:
            if "forward" in block:
                m = re.search(
                    r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                    block,
                )
                if m:
                    metrics["stack_frame"] = int(m.group(1))
                    metrics["spill_stores"] = int(m.group(2))
                    metrics["spill_loads"] = int(m.group(3))

                m = re.search(r"Used (\d+) registers", block)
                if m:
                    metrics["registers"] = int(m.group(1))

                m = re.search(r"(\d+) bytes smem", block)
                if m:
                    metrics["smem"] = int(m.group(1))

        # If no "forward" found, just parse the first/only entry function
        if metrics["registers"] == 0:
            m = re.search(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                output,
            )
            if m:
                metrics["stack_frame"] = int(m.group(1))
                metrics["spill_stores"] = int(m.group(2))
                metrics["spill_loads"] = int(m.group(3))

            m = re.search(r"Used (\d+) registers", output)
            if m:
                metrics["registers"] = int(m.group(1))

            m = re.search(r"(\d+) bytes smem", output)
            if m:
                metrics["smem"] = int(m.group(1))

        return metrics, tmp_cubin.name

    except Exception as e:
        return {"error": str(e)}, None
    finally:
        os.unlink(tmp_ptx.name)


# ---------------------------------------------------------------------------
# Run cuobjdump for SASS analysis
# ---------------------------------------------------------------------------


def analyze_sass(cubin_path):
    """Count SASS instructions and branches."""
    if not cubin_path or not os.path.exists(cubin_path):
        return None

    result = subprocess.run(
        ["cuobjdump", "-sass", cubin_path], capture_output=True, text=True, timeout=30
    )
    sass = result.stdout

    # Count instructions (lines matching /*hex*/ OPCODE)
    instr_lines = re.findall(r"/\*[0-9a-f]+\*/\s+(\w+)", sass, re.IGNORECASE)
    total_instrs = len(instr_lines)

    # Count branch instructions
    branch_instrs = sum(1 for op in instr_lines if op.upper() in ("BRA", "BRX", "BSSY", "BSYNC"))
    # Count conditional selects (predicated execution)
    pred_instrs = len(re.findall(r"@!?P\d+", sass))

    return {
        "total_instrs": total_instrs,
        "branch_instrs": branch_instrs,
        "pred_instrs": pred_instrs,
        "branch_pct": (branch_instrs / total_instrs * 100) if total_instrs > 0 else 0,
    }


# ---------------------------------------------------------------------------
# Compute theoretical occupancy
# ---------------------------------------------------------------------------


def compute_occupancy(regs_per_thread, arch=86):
    """Compute theoretical occupancy for sm_86."""
    if regs_per_thread == 0:
        return 0, 0
    # Round up to allocation granularity
    effective_regs = math.ceil(regs_per_thread / REG_ALLOC_GRAN) * REG_ALLOC_GRAN
    # Max warps limited by registers
    warps_by_regs = SM_MAX_REGS // (effective_regs * 32)
    active_warps = min(SM_MAX_WARPS, warps_by_regs)
    occupancy_pct = active_warps / SM_MAX_WARPS * 100
    return active_warps, occupancy_pct


# ---------------------------------------------------------------------------
# Status flags
# ---------------------------------------------------------------------------


def get_status_flags(metrics, sass_info):
    """Return list of status flags."""
    flags = []
    regs = metrics.get("registers", 0)
    if regs > 64:
        flags.append("VERY_HIGH_REG")
    elif regs > 32:
        flags.append("HIGH_REG")
    if metrics.get("spill_stores", 0) > 0 or metrics.get("spill_loads", 0) > 0:
        flags.append("SPILL")
    if metrics.get("stack_frame", 0) > 0:
        flags.append("STACK")
    _, occ = compute_occupancy(regs)
    if occ < 50:
        flags.append("LOW_OCC")
    if sass_info and sass_info.get("branch_pct", 0) > 10:
        flags.append("BRANCHY")
    return flags or ["OK"]


# ---------------------------------------------------------------------------
# Single kernel diagnostic
# ---------------------------------------------------------------------------


def diagnose_one(func_name, degree, dtype_str, show_sass=False, show_cu=False):
    """Diagnose a single kernel. Returns dict of results."""
    wp_dtype = wp.float64 if dtype_str == "float64" else wp.float32

    # Get GPU arch
    dev = wp.get_cuda_device()
    arch = dev.arch

    kern, cache_dir = compile_kernel(func_name, degree, wp_dtype)

    # Analyze .cu
    cu_info = analyze_cu(cache_dir)

    # Run ptxas
    ptxas_metrics, cubin_path = run_ptxas(cache_dir, arch)
    if ptxas_metrics is None:
        ptxas_metrics = {"error": "no PTX file found"}

    # SASS analysis
    sass_info = None
    if show_sass and cubin_path:
        sass_info = analyze_sass(cubin_path)

    # Occupancy
    regs = ptxas_metrics.get("registers", 0)
    active_warps, occ_pct = compute_occupancy(regs)

    # Status
    flags = get_status_flags(ptxas_metrics, sass_info)

    # Cleanup cubin
    if cubin_path and os.path.exists(cubin_path):
        os.unlink(cubin_path)

    result = {
        "func": func_name,
        "degree": degree,
        "dtype": dtype_str,
        "cu_lines": cu_info["cu_lines"],
        "entry_points": cu_info["entry_points"],
        "registers": regs,
        "spill_stores": ptxas_metrics.get("spill_stores", 0),
        "spill_loads": ptxas_metrics.get("spill_loads", 0),
        "stack_frame": ptxas_metrics.get("stack_frame", 0),
        "smem": ptxas_metrics.get("smem", 0),
        "occupancy": occ_pct,
        "active_warps": active_warps,
        "sass": sass_info,
        "status": ",".join(flags),
    }

    if show_cu and cu_info["cu_path"]:
        with open(cu_info["cu_path"]) as f:
            result["cu_source"] = f.read()

    return result


def print_single_report(r):
    """Print detailed report for a single kernel."""
    print(f"\n{'=' * 60}")
    print(f"  {r['func']} deg{r['degree']} {r['dtype']}")
    print(f"{'=' * 60}")
    print(f"  .cu lines:       {r['cu_lines']}")
    print(f"  entry points:    {r['entry_points']}  (expect 1 with enable_backward=False)")
    print(f"  registers:       {r['registers']}")
    print(f"  spill st/ld:     {r['spill_stores']} / {r['spill_loads']} bytes")
    print(f"  stack frame:     {r['stack_frame']} bytes")
    print(f"  smem:            {r['smem']} bytes")
    print(f"  occupancy:       {r['occupancy']:.0f}% ({r['active_warps']}/{SM_MAX_WARPS} warps)")
    if r["sass"]:
        s = r["sass"]
        print(
            f"  SASS instrs:     {s['total_instrs']}  ({s['branch_instrs']} branches, {s['branch_pct']:.1f}% branch ratio)"
        )
        print(f"  predicated:      {s['pred_instrs']} instructions")
    print(f"  status:          {r['status']}")

    if "cu_source" in r:
        print(f"\n{'─' * 60}")
        print("  CUDA C++ SOURCE")
        print(f"{'─' * 60}")
        print(r["cu_source"])


def write_csv(results, csv_path):
    """Write results to CSV file."""
    fieldnames = [
        "func",
        "degree",
        "dtype",
        "cu_lines",
        "entry_points",
        "registers",
        "spill_stores",
        "spill_loads",
        "stack_frame",
        "smem",
        "occupancy",
        "active_warps",
        "sass_instrs",
        "branch_instrs",
        "branch_pct",
        "pred_instrs",
        "status",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {k: r[k] for k in fieldnames if k in r}
            if r.get("sass"):
                row["sass_instrs"] = r["sass"]["total_instrs"]
                row["branch_instrs"] = r["sass"]["branch_instrs"]
                row["branch_pct"] = f"{r['sass']['branch_pct']:.1f}"
                row["pred_instrs"] = r["sass"]["pred_instrs"]
            writer.writerow(row)
    print(f"\nResults written to {csv_path}")


def print_summary_table(results):
    """Print compact summary table."""
    has_sass = any(r["sass"] is not None for r in results)

    header = f"{'func':>12} {'deg':>3} {'dtype':>7} {'regs':>5} {'spill_st':>8} {'spill_ld':>8} {'stack':>5} {'occ%':>5}"
    if has_sass:
        header += f" {'sass':>6} {'br%':>5}"
    header += f"  {'status'}"

    print(f"\n{'=' * len(header)}")
    print(header)
    print(f"{'=' * len(header)}")

    for r in results:
        line = (
            f"{r['func']:>12} {r['degree']:>3} {r['dtype']:>7} "
            f"{r['registers']:>5} {r['spill_stores']:>8} {r['spill_loads']:>8} "
            f"{r['stack_frame']:>5} {r['occupancy']:>4.0f}%"
        )
        if has_sass:
            if r["sass"]:
                line += f" {r['sass']['total_instrs']:>6} {r['sass']['branch_pct']:>4.1f}%"
            else:
                line += f" {'N/A':>6} {'N/A':>5}"
        line += f"  {r['status']}"
        print(line)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Diagnose warp enclosure kernels")
    parser.add_argument("--func", type=str, help="Function name")
    parser.add_argument("--degree", type=int, help="Taylor degree (1, 2, 3)")
    parser.add_argument("--dtype", type=str, default="float32", help="float32 or float64")
    parser.add_argument("--all", action="store_true", help="Diagnose all combinations")
    parser.add_argument("--sass", action="store_true", help="Include SASS analysis")
    parser.add_argument("--cu", action="store_true", help="Print CUDA C++ source")
    parser.add_argument("--csv", type=str, help="Path to output CSV file")
    parser.add_argument("--opt-level", type=int, default=None, help="Warp optimization level (0-3)")
    args = parser.parse_args()

    if args.opt_level is not None:
        wp.config.optimization_level = args.opt_level
    wp.init()

    if args.all:
        results = []
        funcs = list(FUNC_MAP.keys())
        degrees = [1, 2, 3]
        dtypes = ["float32", "float64"]

        total = len(funcs) * len(degrees) * len(dtypes)
        print(f"Diagnosing {total} kernels...")

        for dtype_str in dtypes:
            for degree in degrees:
                for func_name in funcs:
                    try:
                        r = diagnose_one(func_name, degree, dtype_str, show_sass=args.sass)
                        results.append(r)
                    except Exception as e:
                        print(f"  FAILED: {func_name} deg{degree} {dtype_str}: {e}")
                        results.append(
                            {
                                "func": func_name,
                                "degree": degree,
                                "dtype": dtype_str,
                                "cu_lines": 0,
                                "entry_points": 0,
                                "registers": 0,
                                "spill_stores": 0,
                                "spill_loads": 0,
                                "stack_frame": 0,
                                "smem": 0,
                                "occupancy": 0,
                                "active_warps": 0,
                                "sass": None,
                                "status": "COMPILE_FAIL",
                            }
                        )

        print_summary_table(results)

        if args.csv:
            write_csv(results, args.csv)

        # Summary stats
        spill_count = sum(1 for r in results if r["spill_stores"] > 0 or r["spill_loads"] > 0)
        high_reg = sum(1 for r in results if r["registers"] > 32)
        low_occ = sum(1 for r in results if 0 < r["occupancy"] < 50)
        print(f"\n  {len(results)} kernels analyzed")
        print(f"  {spill_count} with spills")
        print(f"  {high_reg} with >32 registers")
        print(f"  {low_occ} with <50% occupancy")

    elif args.func:
        r = diagnose_one(args.func, args.degree, args.dtype, show_sass=args.sass, show_cu=args.cu)
        print_single_report(r)
        if args.csv:
            write_csv([r], args.csv)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
