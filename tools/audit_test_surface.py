#!/usr/bin/env python3
"""AST-based audit for likely missing test coverage of public Python symbols.

This is a lightweight *test-surface* scanner, not a replacement for coverage.py:

- walks source files under ``src/jnp_bounds``;
- records public top-level functions/classes and public methods;
- walks tests under ``tests``;
- resolves simple imports/usages such as ``from jnp_bounds.foo import bar``,
  ``import jnp_bounds.foo as foo``, ``foo.bar(...)``, and bare ``bar(...)``;
- reports public symbols that are not referenced by tests.

The goal is to find places worth reviewing for missing test cases. False
positives are expected for dispatcher-only helpers, protocol members, and
symbols exercised only indirectly.

Usage:
    python tools/audit_test_surface.py
    python tools/audit_test_surface.py --src src/jnp_bounds --tests tests/unit tests/property
    python tools/audit_test_surface.py --include-methods --json

Exit code is 1 when unreferenced public symbols are found, 0 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


DEFAULT_SKIP_MODULE_PARTS = {
    "__pycache__",
    ".pytest_cache",
}

DEFAULT_SKIP_FILE_NAMES = {
    "__init__.py",
}

DEFAULT_SKIP_SOURCE_GLOBS = (
    "**/test_*.py",
    "**/*_test.py",
    "**/diagnose_*.py",
    "**/speed_test_*.py",
    "**/*benchmark*.py",
)


@dataclass(frozen=True)
class Symbol:
    module: str
    qualname: str
    kind: str
    path: str
    line: int

    @property
    def fqname(self) -> str:
        return f"{self.module}.{self.qualname}"

    @property
    def short(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]


def module_name(path: Path, src_root: Path) -> str:
    rel = path.relative_to(src_root.parent).with_suffix("")
    return ".".join(rel.parts)


def is_public(name: str) -> bool:
    return not name.startswith("_")


def iter_py_files(roots: Iterable[Path]) -> Iterable[Path]:
    for root in roots:
        if root.is_file() and root.suffix == ".py":
            yield root
        elif root.is_dir():
            yield from sorted(root.rglob("*.py"))


def skipped_source_file(path: Path) -> bool:
    if any(part in DEFAULT_SKIP_MODULE_PARTS for part in path.parts):
        return True
    if path.name in DEFAULT_SKIP_FILE_NAMES:
        return True
    return any(path.match(pattern) for pattern in DEFAULT_SKIP_SOURCE_GLOBS)


def collect_source_symbols(src_root: Path, *, include_methods: bool) -> list[Symbol]:
    symbols: list[Symbol] = []
    for path in iter_py_files([src_root]):
        if skipped_source_file(path):
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        mod = module_name(path, src_root)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and is_public(
                node.name
            ):
                symbols.append(
                    Symbol(mod, node.name, "function", str(path), node.lineno)
                )
            elif isinstance(node, ast.ClassDef) and is_public(node.name):
                symbols.append(Symbol(mod, node.name, "class", str(path), node.lineno))
                if include_methods:
                    for child in node.body:
                        if isinstance(
                            child, (ast.FunctionDef, ast.AsyncFunctionDef)
                        ) and is_public(child.name):
                            symbols.append(
                                Symbol(
                                    mod,
                                    f"{node.name}.{child.name}",
                                    "method",
                                    str(path),
                                    child.lineno,
                                )
                            )
    return symbols


class TestUsageVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.import_aliases: dict[str, str] = {}
        self.imported_symbols: dict[str, str] = {}
        self.used_names: set[str] = set()
        self.used_fqnames: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == "jnp_bounds" or alias.name.startswith("jnp_bounds."):
                local = alias.asname or alias.name.split(".", 1)[0]
                self.import_aliases[local] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and (
            node.module == "jnp_bounds" or node.module.startswith("jnp_bounds.")
        ):
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                fq = f"{node.module}.{alias.name}"
                self.imported_symbols[local] = fq
                self.used_fqnames.add(
                    fq
                )  # importing it in a test is already evidence of test surface
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self.used_names.add(node.id)
        if node.id in self.imported_symbols:
            self.used_fqnames.add(self.imported_symbols[node.id])
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        parts = attribute_parts(node)
        if parts:
            self.used_names.add(parts[-1])
            root = parts[0]
            if root in self.import_aliases:
                fq = ".".join([self.import_aliases[root], *parts[1:]])
                self.used_fqnames.add(fq)
            elif root in self.imported_symbols:
                fq = ".".join([self.imported_symbols[root], *parts[1:]])
                self.used_fqnames.add(fq)
        self.generic_visit(node)


def attribute_parts(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return list(reversed(parts))
    return None


def collect_test_usage(
    test_roots: list[Path],
) -> tuple[set[str], set[str], dict[str, list[str]]]:
    used_names: set[str] = set()
    used_fqnames: set[str] = set()
    parse_errors: dict[str, list[str]] = {}
    for path in iter_py_files(test_roots):
        if path.name == "__init__.py" or "__pycache__" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError as exc:
            parse_errors.setdefault(str(path), []).append(str(exc))
            continue
        visitor = TestUsageVisitor()
        visitor.visit(tree)
        used_names |= visitor.used_names
        used_fqnames |= visitor.used_fqnames
    return used_names, used_fqnames, parse_errors


def is_symbol_used(sym: Symbol, used_names: set[str], used_fqnames: set[str]) -> bool:
    if sym.fqname in used_fqnames:
        return True
    # Attribute chains can be longer than the declared symbol when methods are called.
    prefix = sym.fqname + "."
    if any(name.startswith(prefix) for name in used_fqnames):
        return True
    # Fallback for direct imports, fixtures, and local aliases: name-only evidence.
    return sym.short in used_names


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="src/jnp_bounds", help="source package root")
    parser.add_argument(
        "--tests", nargs="+", default=["tests"], help="test roots/files"
    )
    parser.add_argument(
        "--include-methods", action="store_true", help="also audit public class methods"
    )
    parser.add_argument(
        "--json", action="store_true", help="emit machine-readable JSON"
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="substring to ignore in fully-qualified symbol names; repeatable",
    )
    args = parser.parse_args()

    src_root = Path(args.src).resolve()
    test_roots = [Path(p).resolve() for p in args.tests]

    symbols = collect_source_symbols(src_root, include_methods=args.include_methods)
    used_names, used_fqnames, parse_errors = collect_test_usage(test_roots)

    ignored = tuple(args.ignore)
    missing = [
        sym
        for sym in symbols
        if not any(token in sym.fqname for token in ignored)
        and not is_symbol_used(sym, used_names, used_fqnames)
    ]

    by_module: dict[str, list[Symbol]] = {}
    for sym in missing:
        by_module.setdefault(sym.module, []).append(sym)

    if args.json:
        print(
            json.dumps(
                {
                    "summary": {
                        "source_symbols": len(symbols),
                        "unreferenced": len(missing),
                        "test_name_tokens": len(used_names),
                        "test_fqname_tokens": len(used_fqnames),
                    },
                    "unreferenced": [
                        asdict(sym) | {"fqname": sym.fqname} for sym in missing
                    ],
                    "parse_errors": parse_errors,
                },
                indent=2,
            )
        )
    else:
        print(
            f"source symbols: {len(symbols)}; "
            f"test tokens: {len(used_names)} names / {len(used_fqnames)} fqnames; "
            f"unreferenced: {len(missing)}"
        )
        for mod in sorted(by_module):
            print(f"\n{mod}:")
            for sym in sorted(
                by_module[mod], key=lambda s: (s.path, s.line, s.qualname)
            ):
                print(
                    f"  {sym.kind:8s} {sym.qualname}  ({Path(sym.path).as_posix()}:{sym.line})"
                )
        if parse_errors:
            print("\nParse errors:", file=sys.stderr)
            for path, errors in parse_errors.items():
                print(f"  {path}: {errors[0]}", file=sys.stderr)

    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
