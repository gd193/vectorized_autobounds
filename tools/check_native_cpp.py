#!/usr/bin/env python3
"""Format and check Warp native headers with the active Python environment."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "src/jnp_bounds/warp_kernels"
WARNINGS = (
    "-Wall -Wextra -Werror -Wpedantic -Wshadow -Wdouble-promotion "
    "-Wconversion -Wsign-conversion -Wundef"
).split()
INSTANTIATIONS = """
template wp::vec2f jnp::sincos<false>(float);
template wp::vec2f jnp::sincos<true>(float);
template struct jnp::GateSearch<jnp::Swish>;
template struct jnp::GateSearch<jnp::Gelu>;
template struct jnp::PeriodicSearch<>;
template wp::vec2f jnp::periodic<0>(float, float, float, float, float, float, float, float);
template wp::vec2f jnp::periodic<1>(float, float, float, float, float, float, float, float);
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("format", "format-check", "lint", "typecheck"))
    parser.add_argument("--clang-tidy", default=os.environ.get("CLANG_TIDY", "clang-tidy"))
    args = parser.parse_args()
    headers = sorted(KERNELS.glob("**/native/*.h"))
    if not headers:
        parser.error(f"no native headers under {KERNELS}")
    if args.command.startswith("format"):
        flags = ["-i"] if args.command == "format" else ["--dry-run", "--Werror"]
        formatter = os.environ.get("CLANG_FORMAT", "clang-format")
        subprocess.run([formatter, *flags, *headers], check=True)
        return

    import warp

    includes = ["-I", KERNELS, "-isystem", Path(warp.__file__).parent / "native"]
    with TemporaryDirectory() as directory:
        source = Path(directory) / "headers.cpp"
        source.write_text(
            "#include <builtin.h>\n"
            + "".join(f'#include "{h.relative_to(KERNELS)}"\n' for h in headers)
            + INSTANTIATIONS
        )
        flags = ["-x", "c++", "-std=c++17", *includes, *WARNINGS]
        if args.command == "lint":
            config = f"--config-file={ROOT / '.clang-tidy'}"
            subprocess.run([args.clang_tidy, "--quiet", config, source, "--", *flags], check=True)
            return

        clang = shutil.which("clang++")
        if not clang:
            parser.error("typecheck requires clang++ on PATH")
        subprocess.run([clang, *flags, "-fsyntax-only", source], check=True)
        nvcc = shutil.which("nvcc", path=str(Path(sys.executable).parent)) or shutil.which("nvcc")
        if not nvcc:
            parser.error("typecheck requires nvcc in the Python bin directory or on PATH")
        # Warp's toolkit build requires CUDA vector and half types from the SDK.
        cuda_flags = (
            "-x cu -std=c++17 -arch=compute_90 -ptx --keep-device-functions "
            "-Werror=all-warnings -Xcompiler=-Werror -DWP_ENABLE_CUDA=1 -include cuda_fp16.h"
        ).split()
        command = [nvcc, "-ccbin", clang, *cuda_flags, *includes, source, "-o", os.devnull]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
