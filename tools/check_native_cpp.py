#!/usr/bin/env python3
"""Format and check native headers and the XLA FFI bridge."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "src/jnp_bounds/native"
NATIVE_INCLUDE = NATIVE / "include"
FFI_SOURCE = NATIVE / "ffi/jnp_ffi.cpp"
HOST_WARNINGS = "-Wall -Wextra -Werror -Wpedantic -Wshadow".split()
HEADER_WARNINGS = [
    *HOST_WARNINGS,
    "-Wdouble-promotion",
    "-Wconversion",
    "-Wsign-conversion",
    "-Wundef",
]
NATIVE_INSTANTIATIONS = """
static_assert(jnp::same_as<jnp::make_index_sequence<3>, jnp::index_sequence<0, 1, 2>>);
static_assert(jnp::FastDiv32::make(0).div(10) == 0);
static_assert(jnp::FastDiv32::make(1).div(0xffffffffu) == 0xffffffffu);
static_assert(jnp::FastDiv32::make(8).div(0xffffffffu) == 0xffffffffu / 8);
static_assert(jnp::FastDiv32::make(7).div(0xffffffffu) == 0xffffffffu / 7);
static_assert(jnp::FastDiv32::make(0x80000001u).div(0xffffffffu) == 1);

JNP_HD float native_identity(float value) { return value; }

JNP_HD void native_body(const jnp::LaunchArgs& args, jnp::i64 lane) {
    const auto coords = args.decode_lane(lane);
    const auto* in = args.input_ptr<float>(0, args.input_vmap_offset(0, coords));
    auto* out = args.output_ptr<float>(0, args.output_vmap_offset(0, coords));
    const auto bits = jnp::bit_cast<jnp::u32>(in[coords.tid]);
    const auto value = jnp::bit_cast<float>(bits);
    const auto forced = jnp::Dispatch<jnp::Inline::Force, native_identity>::call(value);
    const auto automatic = jnp::Dispatch<jnp::Inline::Auto, native_identity>::call(forced);
    out[coords.tid] = jnp::Dispatch<jnp::Inline::No, native_identity>::call(automatic);
}

JNP_DEFINE_KERNEL(native_body)
"""


def include_headers(headers: list[Path], include_dir: Path) -> str:
    return "".join(f'#include "{header.relative_to(include_dir)}"\n' for header in headers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("format", "format-check", "lint", "typecheck"))
    parser.add_argument("--clang-tidy", default=os.environ.get("CLANG_TIDY", "clang-tidy"))
    args = parser.parse_args()
    native_headers = sorted((NATIVE_INCLUDE / "jnp").rglob("*.hpp"))
    if not native_headers or not FFI_SOURCE.is_file():
        parser.error("expected freestanding headers and the native FFI bridge")
    if args.command.startswith("format"):
        flags = ["-i"] if args.command == "format" else ["--dry-run", "--Werror"]
        formatter = os.environ.get("CLANG_FORMAT", "clang-format")
        subprocess.run([formatter, *flags, *native_headers, FFI_SOURCE], check=True)
        return

    from jax import ffi

    native_includes = ["-I", NATIVE_INCLUDE]
    with TemporaryDirectory() as directory:
        native_source = Path(directory) / "native_headers.cpp"
        native_source.write_text(
            include_headers(native_headers, NATIVE_INCLUDE) + NATIVE_INSTANTIATIONS,
            encoding="utf-8",
        )
        native_flags = [
            "-x",
            "c++",
            "-std=c++23",
            "-nostdinc++",
            *native_includes,
            *HEADER_WARNINGS,
        ]
        ffi_flags = ["-std=c++23", *native_includes, "-isystem", ffi.include_dir(), *HOST_WARNINGS]
        host_sources = ((native_source, native_flags), (FFI_SOURCE, ffi_flags))
        if args.command == "lint":
            config = f"--config-file={ROOT / '.clang-tidy'}"
            for source, flags in host_sources:
                subprocess.run(
                    [args.clang_tidy, "--quiet", config, source, "--", *flags], check=True
                )
            return

        clang = shutil.which("clang++")
        if not clang:
            parser.error("typecheck requires clang++ on PATH")
        for source, flags in host_sources:
            subprocess.run([clang, *flags, "-fsyntax-only", source], check=True)
        nvcc = shutil.which("nvcc", path=str(Path(sys.executable).parent)) or shutil.which("nvcc")
        if not nvcc:
            parser.error("typecheck requires nvcc in the Python bin directory or on PATH")
        cuda_flags = (
            "-x cu -arch=compute_90 -ptx --keep-device-functions "
            "-Werror=all-warnings -Xcompiler=-Werror"
        ).split()
        cuda = [nvcc, "-ccbin", clang, *cuda_flags]
        subprocess.run(
            [*cuda, "-std=c++23", *native_includes, native_source, "-o", os.devnull], check=True
        )


if __name__ == "__main__":
    main()
