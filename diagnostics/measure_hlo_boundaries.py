"""Layer 1 of the launch-overhead measurement plan: dump HLO for the
jit'd taylor-bounds pipeline and count the cuBLAS ↔ Warp FFI boundary
crossings.

The goal is a *static* count of kernel dispatches per forward, so
subsequent layers can sanity-check the GPU-trace numbers against the
HLO's op count.

Usage:
    python diagnostics/measure_hlo_boundaries.py
    python diagnostics/measure_hlo_boundaries.py --depth 9
    python diagnostics/measure_hlo_boundaries.py --depth 3 --max-degree 2 --dump /tmp/bound_hlo_D3.txt
"""

from __future__ import annotations

import argparse
import math
import os
import os.path
import re
from typing import NamedTuple

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import jax
import jax.numpy as jnp

from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval

# ── tiny MLP factory (parameterised by depth + width) ──────────────


class Params(NamedTuple):
    weights: list
    biases: list


def init_params(layer_sizes: list[int], key: jax.Array) -> Params:
    weights, biases = [], []
    keys = jax.random.split(key, 2 * (len(layer_sizes) - 1))
    for i in range(len(layer_sizes) - 1):
        d_in, d_out = layer_sizes[i], layer_sizes[i + 1]
        b = 1.0 / math.sqrt(d_in)
        W = jax.random.uniform(keys[2 * i], (d_in, d_out), jnp.float32, -b, b)
        c = jax.random.uniform(keys[2 * i + 1], (d_out,), jnp.float32, -b, b)
        weights.append(W)
        biases.append(c)
    return Params(weights=weights, biases=biases)


def net(params: Params, x: jnp.ndarray) -> jnp.ndarray:
    for i, (W, b) in enumerate(zip(params.weights, params.biases)):
        x = x @ W + b
        if i < len(params.weights) - 1:
            x = jax.nn.swish(x)
    return x


# ── HLO op counters ───────────────────────────────────────────────

# Each entry: category → list of (regex, friendly label).  Ordered:
# more specific patterns first.  We scan line-by-line so every
# matched line attributes to its category.
OP_PATTERNS = {
    # Stable HLO counting (for function-call-based structure)
    "cuBLAS (stablehlo.dot)": [
        re.compile(r"\bdot_general\("),
        re.compile(r"stablehlo\.dot"),
    ],
    "Warp FFI (custom-call)": [
        re.compile(r"custom[-_]call"),
        re.compile(r"\bffi_call\("),
    ],
    "reduce/reduce-window": [
        re.compile(r"\breduce(_window)?\("),
    ],
}


class Counts(NamedTuple):
    total_instructions: int
    by_category: dict[str, int]
    # custom-call targets seen, with hits
    custom_call_targets: dict[str, int]


def count_ops(hlo_text: str) -> Counts:
    by_category: dict[str, int] = dict.fromkeys(OP_PATTERNS, 0)
    custom_call_targets: dict[str, int] = {}
    total = 0
    target_re = re.compile(r'custom_call_target\s*=\s*"([^"]+)"')
    for line in hlo_text.splitlines():
        # skip blank / brace / metadata-only lines
        s = line.strip()
        if not s or s in ("{", "}"):
            continue
        # count instruction lines — HLO body lines have " = "
        if " = " not in line:
            continue
        total += 1
        attributed = False
        for cat, patterns in OP_PATTERNS.items():
            if attributed:
                break
            for p in patterns:
                if p.search(line):
                    by_category[cat] += 1
                    attributed = True
                    break
        m = target_re.search(line)
        if m:
            t = m.group(1)
            custom_call_targets[t] = custom_call_targets.get(t, 0) + 1
    return Counts(
        total_instructions=total,
        by_category=by_category,
        custom_call_targets=custom_call_targets,
    )


# Post-compile HLO: count entry-level launches. Each line in ENTRY with
# a top-level ``= <op>`` is roughly one kernel dispatch:
#   custom-call → Warp FFI
#   dot         → cuBLAS SGEMM
#   *_fusion    → XLA-emitted elementwise kernel
# plus a handful of data-movement ops (reduce, select, etc.) that can
# also launch their own kernels.


def count_entry_launches(post_hlo: str) -> tuple[dict[str, int], list[str]]:
    """Extract the ENTRY computation's op list and count launch-causing ops."""
    # Find the ENTRY computation block.
    entry_re = re.compile(r"^ENTRY .* \{$", re.MULTILINE)
    m = entry_re.search(post_hlo)
    if not m:
        return {}, []
    start = m.end()
    # Scan forward to matching '}' (top-level brace).
    depth = 1
    i = start
    while i < len(post_hlo) and depth:
        c = post_hlo[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        i += 1
    entry_block = post_hlo[start : i - 1]

    # Each instruction line (after leading whitespace) looks like one of:
    #   %name = f32[shape]{layout} op(operand, ...), attr=...     (scalar/array return)
    #   %name = (f32[...]{..}, f32[...]{..}) op(operand, ...), attr=...  (tuple return)
    # The return type may be a tuple — which itself contains spaces — so we
    # accept either ``(...)`` or a non-whitespace token as the type.
    op_re = re.compile(
        r"=\s+(?:\([^)]*\)|[^\s(]+)\s+([a-z_][a-zA-Z_0-9-]*)\(",
        re.MULTILINE,
    )
    counts: dict[str, int] = {}
    ops: list[str] = []
    for line in entry_block.splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s == "}":
            continue
        m2 = op_re.search(line)
        if m2:
            op = m2.group(1)
            counts[op] = counts.get(op, 0) + 1
            ops.append(op)
    return counts, ops


def pretty_entry_counts(counts: dict[str, int]) -> str:
    # Group into categories that correspond to kernel launches.
    groups = {
        "Warp FFI (custom-call)": [],
        "cuBLAS (dot)": [],
        "XLA fusion (kernel)": [],
        "reduce/reduce-window": [],
        "data movement / misc": [],
        "pass-through (no kernel)": [],
    }
    # Data movement / pass-through ops don't launch kernels on GPU.
    passthrough = {
        "parameter",
        "constant",
        "get-tuple-element",
        "tuple",
        "reshape",
        "transpose",
        "bitcast",
        "slice",
        "pad",
        "broadcast",
        "iota",
    }
    for op, n in counts.items():
        if op == "custom-call":
            groups["Warp FFI (custom-call)"].append((op, n))
        elif op == "dot":
            groups["cuBLAS (dot)"].append((op, n))
        elif op.endswith("_fusion") or op == "fusion":
            groups["XLA fusion (kernel)"].append((op, n))
        elif op in ("reduce", "reduce-window"):
            groups["reduce/reduce-window"].append((op, n))
        elif op in passthrough:
            groups["pass-through (no kernel)"].append((op, n))
        else:
            groups["data movement / misc"].append((op, n))

    out = []
    for g, items in groups.items():
        if not items:
            continue
        total_g = sum(n for _, n in items)
        out.append(
            f"    {g:<32s} {total_g:>4d}   "
            f"({', '.join(f'{op}×{n}' for op, n in sorted(items))})"
        )
    return "\n".join(out)


# ── main ──────────────────────────────────────────────────────────


def build_jitted_bound_fn(
    depth: int, d_hidden: int, max_degree: int, use_warp: bool, batch: int
):
    """Return (jitted_fn, example_args)."""
    assert depth >= 2, "need at least one hidden transition"
    layer_sizes = [3] + [d_hidden] * (depth - 1) + [1]
    key = jax.random.PRNGKey(0)
    params = init_params(layer_sizes, key)

    tr = Interval(
        lower=jnp.array([-0.3, -0.3, -0.3], jnp.float32),
        upper=jnp.array([0.3, 0.3, 0.3], jnp.float32),
    )
    x0 = jax.random.uniform(jax.random.PRNGKey(1), (batch, 3), jnp.float32, -1.0, 1.0)

    implementation = "warp" if use_warp else "jax"
    bound_fn = ab.taylor_bounds(
        lambda x: net(params, x),
        max_degree,
        composition_implementation=implementation,
        composition_algorithm="generic",
        interval_representation="endpoints",
    )
    jitted = jax.jit(
        jax.vmap(lambda center, region: bound_fn(center, x_trust_region=region),
                 in_axes=(0, None))
    )
    return jitted, (x0, tr)


def report(
    depth: int,
    d_hidden: int,
    max_degree: int,
    batch: int,
    use_warp: bool,
    dump_path: str | None,
):
    label = f"depth={depth:<2d} d_hidden={d_hidden:<3d} max_deg={max_degree}  batch={batch:<5d}  use_warp={use_warp}"
    print("─" * 78)
    print(label)
    jitted, args = build_jitted_bound_fn(depth, d_hidden, max_degree, use_warp, batch)
    lowered = jitted.lower(*args)
    stable_hlo = lowered.as_text()

    # Post-compile HLO — after fusion, function inlining, cuBLAS autotuning
    try:
        post_hlo = lowered.compile().as_text()
    except Exception as e:
        post_hlo = f"<compile failed: {e}>"

    print("  ── stable HLO (pre-compile) ──")
    counts = count_ops(stable_hlo)
    print(f"  HLO instructions: {counts.total_instructions}")
    for cat, n in counts.by_category.items():
        if n:
            print(f"    {cat:<40s} {n:>4d}")
    if counts.custom_call_targets:
        print("  custom-call targets:")
        for tgt, n in sorted(counts.custom_call_targets.items()):
            print(f"    {tgt:<64s} {n:>4d}")

    print("  ── post-compile entry launches (what actually runs) ──")
    entry_counts, entry_ops = count_entry_launches(post_hlo)
    launchers = {"custom-call", "dot", "reduce", "reduce-window"}
    n_launches = sum(
        n
        for op, n in entry_counts.items()
        if op in launchers or op.endswith("_fusion") or op == "fusion"
    )
    n_transitions = 0
    prev_is_ffi = None
    for op in entry_ops:
        is_ffi = op == "custom-call"
        is_compute = op in launchers or op.endswith("_fusion")
        if not is_compute:
            continue
        if prev_is_ffi is not None and prev_is_ffi != is_ffi:
            n_transitions += 1
        prev_is_ffi = is_ffi
    print(pretty_entry_counts(entry_counts))
    print(f"    --- estimated kernel launches: {n_launches}")
    print(f"    --- cuBLAS ↔ Warp-FFI transitions: {n_transitions}")

    hidden_transitions = depth - 2  # # of activations
    expected_dot_per_layer = 3  # real + 2× interval at deg≥2
    dot_guess = expected_dot_per_layer * (depth - 1)
    print(
        f"  naive expect: ≈{dot_guess} cuBLAS calls "
        f"({expected_dot_per_layer} per {depth - 1} Dense); "
        f"≈{hidden_transitions + 1} Warp FFI custom-calls "
        f"(1 per activation, incl. first-layer Group A)"
    )

    if dump_path:
        base, ext = os.path.splitext(dump_path)
        with open(f"{base}_stable{ext}", "w") as fh:
            fh.write(stable_hlo)
        with open(f"{base}_post{ext}", "w") as fh:
            fh.write(post_hlo)
        print(
            f"  HLO dumped → {base}_stable{ext} ({len(stable_hlo) // 1024} KB)"
            f" and {base}_post{ext} ({len(post_hlo) // 1024} KB)"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--depth",
        type=int,
        default=None,
        help="If unset, sweeps depth in {2, 3, 5, 9}.",
    )
    p.add_argument("--d-hidden", type=int, default=32)
    p.add_argument("--max-degree", type=int, default=2)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument(
        "--dump",
        type=str,
        default=None,
        help="Path to save HLO text (only used when --depth is set).",
    )
    p.add_argument(
        "--no-warp",
        action="store_true",
        help="Run with use_warp=False (pure JAX path) for comparison.",
    )
    args = p.parse_args()

    depths = [args.depth] if args.depth else [2, 3, 5, 9]
    use_warps = [not args.no_warp]
    for use_warp in use_warps:
        for d in depths:
            report(
                d,
                args.d_hidden,
                args.max_degree,
                args.batch,
                use_warp,
                args.dump if d == args.depth else None,
            )


if __name__ == "__main__":
    main()
