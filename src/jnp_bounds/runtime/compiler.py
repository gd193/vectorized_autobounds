"""Build host libraries with Clang and device kernels with NVRTC."""

import ctypes
import ctypes.util
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import jax
from jaxlib import __version__ as jaxlib_version

from .cache import FFI_SOURCE, INCLUDE_DIR, artifact_key, atomic_write_bytes, cache_dir


@dataclass(frozen=True)
class CompiledArtifact:
    key: str
    platform: Literal["cpu", "cuda"]
    path: Path
    entry_name: str = "jnp_entry"
    ptx: str | None = None
    arch: str = ""


@cache
def _clang_version(compiler: str) -> str:
    result = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{compiler} --version failed:\n{result.stderr}")
    return result.stdout.splitlines()[0]


def _clang() -> str:
    compiler = os.environ.get("CXX") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("Could not find clang++. Set CXX to the compiler executable.")
    return compiler


def _build_host_library(
    source: Path,
    destination: Path,
    compiler: str,
    flags: tuple[str, ...],
    *,
    link_flags: tuple[str, ...] = (),
) -> None:
    result = subprocess.run(
        [compiler, *flags, str(source), *link_flags, "-o", str(destination)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Compilation of {source.name} failed:\n{result.stderr}")


def compile_cpu(source: str, *, extra_flags: tuple[str, ...] = ()) -> CompiledArtifact:
    if {"-ffast-math", "-ffinite-math-only", "-Ofast"}.intersection(extra_flags):
        raise ValueError("CPU kernel flags must preserve infinities and NaNs")
    compiler = _clang()
    arch = platform.machine()
    flags = (
        "-std=c++23",
        "-O3",
        "-fno-math-errno",
        "-ffp-contract=fast",
        "-march=native",
        "-shared",
        "-fPIC",
        "-I",
        str(INCLUDE_DIR),
        *extra_flags,
    )
    key = artifact_key(
        source, target=f"cpu:{arch}", compiler_id=_clang_version(compiler), flags=flags
    )
    path = cache_dir() / f"{key}.so"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            working = Path(directory)
            cpp = working / "kernel.cpp"
            cpp.write_text(source, encoding="utf-8")
            output = working / path.name
            _build_host_library(cpp, output, compiler, flags)
            os.replace(output, path)
    return CompiledArtifact(key, "cpu", path, arch=arch)


def build_ffi_library() -> Path:
    compiler = _clang()
    jax_include = Path(jax.ffi.include_dir())
    flags = (
        "-std=c++23",
        "-O3",
        "-shared",
        "-fPIC",
        "-I",
        str(INCLUDE_DIR),
        "-isystem",
        str(jax_include),
        "-Wall",
        "-Wextra",
    )
    link_flags = ("-ldl",)
    key = artifact_key(
        FFI_SOURCE.read_text(encoding="utf-8"),
        target=f"ffi:{platform.machine()}:jaxlib-{jaxlib_version}",
        compiler_id=_clang_version(compiler),
        flags=(*flags, *link_flags),
        include_dirs=(INCLUDE_DIR, jax_include),
    )
    path = cache_dir() / f"_jnp_ffi_{key}.so"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            output = Path(directory) / path.name
            _build_host_library(FFI_SOURCE, output, compiler, flags, link_flags=link_flags)
            os.replace(output, path)
    return path


@cache
def _nvrtc() -> tuple[ctypes.CDLL, str]:
    lib_dir = Path(sys.executable).resolve().parents[1] / "lib"
    local_libraries = (
        lib_dir / "libnvrtc.so.13",
        *sorted(lib_dir.glob("libnvrtc.so.13.*"), reverse=True),
        lib_dir / "libnvrtc.so",
    )
    candidates = [str(path) for path in local_libraries if path.is_file()]
    system_library = ctypes.util.find_library("nvrtc")
    if system_library:
        candidates.append(system_library)
    errors: list[str] = []
    for candidate in candidates:
        try:
            lib = ctypes.CDLL(candidate)
        except OSError as error:
            errors.append(str(error))
        else:
            break
    else:
        suffix = "\n" + "\n".join(errors) if errors else ""
        raise RuntimeError(f"Could not load CUDA NVRTC (libnvrtc.so.13 or libnvrtc.so).{suffix}")

    char_pp = ctypes.POINTER(ctypes.c_char_p)
    program_p = ctypes.POINTER(ctypes.c_void_p)
    size_p = ctypes.POINTER(ctypes.c_size_t)
    signatures: dict[str, tuple[type[object], ...]] = {
        "nvrtcVersion": (ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)),
        "nvrtcCreateProgram": (
            program_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            char_pp,
            char_pp,
        ),
        "nvrtcCompileProgram": (ctypes.c_void_p, ctypes.c_int, char_pp),
        "nvrtcDestroyProgram": (program_p,),
        "nvrtcGetProgramLogSize": (ctypes.c_void_p, size_p),
        "nvrtcGetProgramLog": (ctypes.c_void_p, ctypes.c_char_p),
        "nvrtcGetCUBINSize": (ctypes.c_void_p, size_p),
        "nvrtcGetCUBIN": (ctypes.c_void_p, ctypes.c_char_p),
        "nvrtcGetPTXSize": (ctypes.c_void_p, size_p),
        "nvrtcGetPTX": (ctypes.c_void_p, ctypes.c_char_p),
    }
    for name, argtypes in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = ctypes.c_int
    lib.nvrtcGetErrorString.argtypes = (ctypes.c_int,)
    lib.nvrtcGetErrorString.restype = ctypes.c_char_p

    major, minor = ctypes.c_int(), ctypes.c_int()
    _check_nvrtc(lib, lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)), "nvrtcVersion")
    return lib, f"nvrtc-{major.value}.{minor.value}"


def _check_nvrtc(lib: ctypes.CDLL, status: int, operation: str) -> None:
    if status:
        message: bytes = lib.nvrtcGetErrorString(status)
        raise RuntimeError(f"{operation} failed ({status}): {message.decode(errors='replace')}")


def _nvrtc_bytes(lib: ctypes.CDLL, program: ctypes.c_void_p, kind: str) -> bytes:
    size = ctypes.c_size_t()
    size_function = f"nvrtcGet{kind}Size"
    data_function = f"nvrtcGet{kind}"
    _check_nvrtc(lib, getattr(lib, size_function)(program, ctypes.byref(size)), size_function)
    buffer = ctypes.create_string_buffer(size.value)
    _check_nvrtc(lib, getattr(lib, data_function)(program, buffer), data_function)
    return buffer.raw


def _compile_nvrtc(
    lib: ctypes.CDLL, source: str, flags: tuple[str, ...], *, output: Literal["CUBIN", "PTX"]
) -> bytes:
    program = ctypes.c_void_p()
    status = lib.nvrtcCreateProgram(
        ctypes.byref(program), source.encode(), b"kernel.cu", 0, None, None
    )
    _check_nvrtc(lib, status, "nvrtcCreateProgram")
    try:
        options = (ctypes.c_char_p * len(flags))(*(flag.encode() for flag in flags))
        status = lib.nvrtcCompileProgram(program, len(options), options)
        if status:
            log = _nvrtc_bytes(lib, program, "ProgramLog").rstrip(b"\0").decode(errors="replace")
            raise RuntimeError(f"nvrtcCompileProgram failed ({status}):\n{log}")
        return _nvrtc_bytes(lib, program, output)
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(program))


def _driver_sm_arch(ordinal: int) -> str:
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as error:
        raise RuntimeError("CUDA driver unavailable. Pass sm_arch for offline compilation.") from error

    int_p = ctypes.POINTER(ctypes.c_int)
    driver.cuInit.argtypes = (ctypes.c_uint,)
    driver.cuDeviceGet.argtypes = (int_p, ctypes.c_int)
    driver.cuDeviceGetAttribute.argtypes = (int_p, ctypes.c_int, ctypes.c_int)
    for function in (driver.cuInit, driver.cuDeviceGet, driver.cuDeviceGetAttribute):
        function.restype = ctypes.c_int

    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_{MAJOR,MINOR} from the CUDA driver ABI.
    if (
        driver.cuInit(0)
        or driver.cuDeviceGet(ctypes.byref(device), ordinal)
        or driver.cuDeviceGetAttribute(ctypes.byref(major), 75, device)
        or driver.cuDeviceGetAttribute(ctypes.byref(minor), 76, device)
    ):
        raise RuntimeError("Could not query a CUDA device. Pass sm_arch for offline compilation.")
    return f"sm_{major.value}{minor.value}"


def cuda_device_arch(device: jax.Device) -> str:
    capability: object = getattr(device, "compute_capability", None)
    if isinstance(capability, str) and re.fullmatch(r"[0-9]+\.[0-9]", capability):
        return f"sm_{capability.replace('.', '')}"
    if isinstance(capability, int) and capability >= 10:
        return f"sm_{capability}"
    ordinal: object = getattr(device, "local_hardware_id", None)
    if isinstance(ordinal, int):
        return _driver_sm_arch(ordinal)
    raise RuntimeError(
        f"Could not read the compute capability of {device}. Pass sm_arch explicitly."
    )


def _active_sm_arch() -> str:
    try:
        devices = jax.local_devices(backend="cuda")
    except (RuntimeError, ValueError):
        devices = []
    return cuda_device_arch(devices[0]) if devices else _driver_sm_arch(0)


def _cuda_flags(
    arch: str, fast_math: bool, maxrregcount: int | None, extra_flags: tuple[str, ...]
) -> tuple[str, ...]:
    flags = (
        "--std=c++23",
        f"--gpu-architecture={arch}",
        f"-I{INCLUDE_DIR}",
        "--fmad=true",
        "--extra-device-vectorization",
        "--restrict",
    )
    if fast_math:
        flags += ("--use_fast_math",)
    if maxrregcount is not None:
        flags += (f"--maxrregcount={maxrregcount}",)
    return (*flags, *extra_flags)


def compile_cuda(
    source: str,
    *,
    sm_arch: str | None = None,
    fast_math: bool = False,
    maxrregcount: int | None = None,
    extra_flags: tuple[str, ...] = (),
) -> CompiledArtifact:
    arch = _active_sm_arch() if sm_arch is None else sm_arch
    if re.fullmatch(r"sm_[0-9]+[af]?", arch) is None:
        raise ValueError(f"Expected a real CUDA SM architecture, got {arch!r}")
    lib, compiler_id = _nvrtc()
    flags = _cuda_flags(arch, fast_math, maxrregcount, extra_flags)
    key = artifact_key(source, target=f"cuda:{arch}", compiler_id=compiler_id, flags=flags)
    directory = cache_dir()
    path = directory / f"{key}.cubin"
    if not path.is_file():
        atomic_write_bytes(path, _compile_nvrtc(lib, source, flags, output="CUBIN"))
    try:
        ptx = (directory / f"{key}.ptx").read_text(encoding="utf-8")
    except FileNotFoundError:
        ptx = None
    return CompiledArtifact(key, "cuda", path, ptx=ptx, arch=arch)


def compile_cuda_ptx(
    source: str,
    *,
    compute_arch: str = "compute_90",
    fast_math: bool = False,
    maxrregcount: int | None = None,
    extra_flags: tuple[str, ...] = (),
) -> str:
    """Compile and cache PTX for the virtual counterpart of a cubin target."""
    if re.fullmatch(r"compute_[0-9]+[af]?", compute_arch) is None:
        raise ValueError(f"Expected a virtual CUDA architecture, got {compute_arch!r}")
    lib, compiler_id = _nvrtc()
    sm_arch = f"sm_{compute_arch.removeprefix('compute_')}"
    flags = _cuda_flags(sm_arch, fast_math, maxrregcount, extra_flags)
    key = artifact_key(source, target=f"cuda:{sm_arch}", compiler_id=compiler_id, flags=flags)
    path = cache_dir() / f"{key}.ptx"
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        ptx_flags = _cuda_flags(compute_arch, fast_math, maxrregcount, extra_flags)
        data = _compile_nvrtc(lib, source, ptx_flags, output="PTX").rstrip(b"\0")
        atomic_write_bytes(path, data)
        return data.decode()
