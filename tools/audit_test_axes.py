"""Static audit: which test functions miss dim/dtype/degree parametrize cells.

Complements the `required_axes` conftest gate. The gate is collection-time and
binary — it fires once if a file declares `pytestmark = pytest.mark.required_axes(...)`.
This tool is offline and discovery-driven: it walks every file in `tests/unit/`,
reads every `parametrize` decorator (module-level `pytestmark` + per-function),
and reports which test functions miss values on the dim/dtype/degree axes —
*even in files that don't declare the gate yet*.

Use to find new coverage holes before deciding what to gate.

Usage:
    python tools/audit_test_axes.py
    python tools/audit_test_axes.py tests/unit/test_polynomial_validity.py
    python tools/audit_test_axes.py --axes dim=1,2,3 dtype=float32,float64

Exit code 1 if gaps found, 0 if clean. Use in CI as a soft gate.
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections import defaultdict
from pathlib import Path

# axes the project cares about, and what "full coverage" means for each
DEFAULT_REQUIRED = {
    "dim": {"1", "2", "3"},
    "dtype": {"float32", "float64"},
    "degree": {"1", "2", "3"},
}

# files that legitimately don't carry a numeric matrix (mechanics-only)
SKIP_FILES = {
    "test_cache_system.py",
    "test_combinatorial_helpers.py",
    "test_containment_policy.py",
    "test_primitive_cases.py",
    "test_primitive_catalog.py",
    "test_primitive_references.py",
    "test_soundness_guards.py",
    "test_tracing.py",
    "test_native_protocols.py",
    "test_native_runtime.py",
    "test_register_cluster_fusion.py",
    "test_dim_degree_coefficients.py",
    "test_precision_mode_validation.py",
    "conftest.py",
    "__init__.py",
}


def _const_str(node):
    """Return a normalized string for a parametrize value node, or None."""
    if isinstance(node, ast.Constant):
        return str(node.value).split(".")[-1]
    if isinstance(node, ast.Attribute):
        # jnp.float32 → "float32"
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    # pytest.param(jnp.float32, id=...) → first arg
    if isinstance(node, ast.Call) and node.args:
        return _const_str(node.args[0])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_str(node.operand)
        return f"-{inner}" if inner else None
    return None


def _is_parametrize(dec):
    """Match pytest.mark.parametrize(...) regardless of how it's spelled."""
    if not isinstance(dec, ast.Call):
        return False
    func = dec.func
    return isinstance(func, ast.Attribute) and func.attr == "parametrize"


def _is_no_required_axes(dec):
    if isinstance(dec, ast.Attribute) and dec.attr == "no_required_axes":
        return True
    if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
        return dec.func.attr == "no_required_axes"
    return False


def _axes_from_parametrize(dec):
    """Yield (axis_name, set(value_strs)) for one parametrize call.

    Handles:
        @parametrize("dim", [1, 2, 3])
        @parametrize("dim, dtype", [(1, jnp.float32), (2, jnp.float64)])
    """
    if len(dec.args) < 2:
        return
    argname_node, values_node = dec.args[0], dec.args[1]
    if not isinstance(argname_node, ast.Constant):
        return
    axis_names = [a.strip() for a in str(argname_node.value).split(",")]
    if not isinstance(values_node, (ast.List, ast.Tuple)):
        return

    per_axis = [set() for _ in axis_names]
    for cell in values_node.elts:
        if len(axis_names) == 1:
            v = _const_str(cell)
            if v is not None:
                per_axis[0].add(v)
        else:
            elts = cell.args if isinstance(cell, ast.Call) else getattr(cell, "elts", None)
            if elts is None:
                continue
            for i, sub in enumerate(elts[: len(axis_names)]):
                v = _const_str(sub)
                if v is not None:
                    per_axis[i].add(v)

    for name, vals in zip(axis_names, per_axis, strict=True):
        if vals:
            yield name, vals


def _module_axes(tree):
    """Collect axes declared at module scope via `pytestmark = [...]` or
    `pytestmark = pytest.mark.parametrize(...)`."""
    seen = defaultdict(set)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets):
            continue
        marks = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
        for m in marks:
            if _is_parametrize(m):
                for axis, vals in _axes_from_parametrize(m):
                    seen[axis] |= vals
    return seen


def audit_file(path: Path, required: dict[str, set[str]]):
    """Return list of (test_name, axis, missing_values) for gaps in this file."""
    src = path.read_text()
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [("<parse error>", "syntax", {str(e)})]

    mod_axes = _module_axes(tree)
    gaps = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test_"):
            continue

        if any(_is_no_required_axes(d) for d in node.decorator_list):
            continue

        seen = defaultdict(set)
        for axis, vals in mod_axes.items():
            seen[axis] |= vals
        for dec in node.decorator_list:
            if _is_parametrize(dec):
                for axis, vals in _axes_from_parametrize(dec):
                    seen[axis] |= vals

        for axis, required_vals in required.items():
            if not seen[axis]:
                # axis never appears — treat as gap only if test name implies numeric work
                gaps.append((node.name, axis, required_vals))
                continue
            missing = required_vals - seen[axis]
            if missing:
                gaps.append((node.name, axis, missing))

    return gaps


def parse_axes_arg(items):
    if not items:
        return DEFAULT_REQUIRED
    out = {}
    for it in items:
        axis, vals = it.split("=", 1)
        out[axis.strip()] = {v.strip() for v in vals.split(",")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", default=["tests/unit"])
    ap.add_argument(
        "--axes",
        action="append",
        default=None,
        help="repeatable, e.g. --axes dim=1,2,3 --axes dtype=float32,float64",
    )
    ap.add_argument(
        "--include-empty",
        action="store_true",
        help="Report tests that have NO parametrize on the axis at all "
        "(default: only report partial coverage)",
    )
    args = ap.parse_args()

    required = parse_axes_arg(args.axes)

    files = []
    for p in args.paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(p.glob("test_*.py")))
        elif p.is_file():
            files.append(p)

    total_gaps = 0
    for f in files:
        if f.name in SKIP_FILES:
            continue
        gaps = audit_file(f, required)
        if not args.include_empty:
            gaps = [g for g in gaps if g[2] != required.get(g[1], set())]
        if not gaps:
            continue
        print(f"\n{f.relative_to(Path.cwd()) if f.is_absolute() else f}:")
        for name, axis, missing in gaps:
            print(f"  {name}: axis '{axis}' missing {sorted(missing)}")
            total_gaps += 1

    if total_gaps:
        print(f"\n{total_gaps} gap(s) across {len(files)} file(s).")
        sys.exit(1)
    print(f"clean: {len(files)} file(s) checked.")


if __name__ == "__main__":
    main()
