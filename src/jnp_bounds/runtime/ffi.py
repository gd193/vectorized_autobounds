"""Register the native XLA FFI handlers and bind compiled kernel calls."""

import ctypes
import os
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal

import jax
import numpy as np

from .cache import INCLUDE_DIR, cache_dir
from .compiler import (
    CompiledArtifact,
    build_ffi_library,
    compile_cpu,
    compile_cuda,
    cuda_device_arch,
)

_TARGET = "jnp_bounds.run"
_REGISTRATION_LOCK = threading.Lock()


def ensure_registered() -> ctypes.CDLL:
    with _REGISTRATION_LOCK:
        lib = _register()
        directory = cache_dir()
        status = lib.jnp_set_cache_dir(os.fsencode(directory))
        if status:
            raise RuntimeError(
                f"Could not configure native artifact directory {directory} ({status})"
            )
        return lib


@cache
def _register() -> ctypes.CDLL:
    # Ensure JAX initializes its backends before registering FFI types and targets:
    # jaxlib's deferred CPU initialization flushes targets before types.
    jax.devices()
    lib = ctypes.CDLL(str(build_ffi_library()))
    lib.jnp_set_cache_dir.argtypes = (ctypes.c_char_p,)
    lib.jnp_set_cache_dir.restype = ctypes.c_int
    lib.jnp_register_artifact.argtypes = (
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
    )
    lib.jnp_register_artifact.restype = ctypes.c_int

    for backend, platform, init_stage in (
        ("cpu", "cpu", "instantiate"),
        ("cuda", "CUDA", "initialize"),
    ):
        state_type_id = getattr(lib, f"jnp_{backend}_state_type_id")
        state_type_info = getattr(lib, f"jnp_{backend}_state_type_info")
        for accessor in (state_type_id, state_type_info):
            accessor.argtypes = ()
            accessor.restype = ctypes.c_void_p
        jax.ffi.register_ffi_type(
            f"jnp_bounds.{backend}_state",
            {
                "type_id": jax.ffi.pycapsule(ctypes.c_void_p(state_type_id())),
                "type_info": jax.ffi.pycapsule(ctypes.c_void_p(state_type_info())),
            },
            platform=platform,
        )
        jax.ffi.register_ffi_target(
            _TARGET,
            {
                stage: jax.ffi.pycapsule(
                    ctypes.cast(getattr(lib, f"jnp_{backend}_{stage}"), ctypes.c_void_p)
                )
                for stage in (init_stage, "execute")
            },
            platform=platform,
        )

    return lib


def register_compiled_artifact(artifact: CompiledArtifact) -> None:
    lib = ensure_registered()
    status = lib.jnp_register_artifact(
        artifact.key.encode(),
        int(artifact.platform == "cuda"),
        os.fsencode(artifact.path),
    )
    if status:
        raise RuntimeError(
            f"Could not register native artifact {artifact.key} at {artifact.path} ({status})"
        )


# The freestanding header is also the source of truth for Python launch planning.
_launch_constants = {
    name: int(value)
    for name, value in re.findall(
        r"inline constexpr int k(\w+) = (\d+);",
        (INCLUDE_DIR / "jnp/core/launch.hpp").read_text(),
    )
}
MAX_INPUTS = _launch_constants["MaxInputs"]
MAX_OUTPUTS = _launch_constants["MaxOutputs"]
MAX_SCALARS = _launch_constants["MaxScalars"]
DEFAULT_BLOCK_SIZE = 128


@dataclass(frozen=True)
class KernelSpec:
    name: str
    source: str


def invoke_kernel(
    spec: KernelSpec,
    inputs: Sequence[jax.Array],
    result_shape_dtypes: Sequence[jax.ShapeDtypeStruct],
    *,
    batch: int,
    in_ranks: Sequence[int],
    out_ranks: Sequence[int],
    scalars: Sequence[int] = (),
    platform: Literal["cpu", "cuda"] | None = None,
) -> tuple[jax.Array, ...]:
    """Compile and register a kernel during tracing, then bind its typed FFI call."""
    devices = {
        device
        for array in inputs
        if not isinstance(array, jax.core.Tracer)
        for device in array.devices()
    }
    if platform is None:
        backends = {device.platform for device in devices}
        if len(backends) > 1:
            raise ValueError(
                f"{spec.name} received inputs on different backends: {sorted(backends)}"
            )
        backend = next(iter(backends)) if backends else jax.default_backend()
        if backend in ("gpu", "cuda"):
            platform = "cuda"
        elif backend == "cpu":
            platform = "cpu"
        else:
            raise ValueError(f"{spec.name} cannot run native kernels on {backend}")

    if len(in_ranks) != len(inputs) or len(out_ranks) != len(result_shape_dtypes):
        raise ValueError("An intrinsic rank is required for every input and output")
    if len(inputs) > MAX_INPUTS or len(result_shape_dtypes) > MAX_OUTPUTS:
        raise ValueError("Kernel buffer count exceeds LaunchArgs capacity")
    if batch < 0 or len(scalars) > MAX_SCALARS:
        raise ValueError(f"Expected batch >= 0 and at most {MAX_SCALARS} scalars")

    ensure_registered()
    if platform == "cuda":
        architectures = {
            cuda_device_arch(device) for device in devices if device.platform in ("gpu", "cuda")
        }
        if len(architectures) > 1:
            raise ValueError(f"{spec.name} received inputs on different CUDA architectures")
        artifact = compile_cuda(
            spec.source,
            sm_arch=next(iter(architectures), None),
        )
    else:
        artifact = compile_cpu(spec.source)
    register_compiled_artifact(artifact)

    call = jax.ffi.ffi_call(_TARGET, tuple(result_shape_dtypes), vmap_method="expand_dims")
    return tuple(
        call(
            *inputs,
            artifact_key=artifact.key,
            schema_version=np.int32(_launch_constants["LaunchSchemaVersion"]),
            in_ranks=np.asarray(in_ranks, dtype=np.int32),
            out_ranks=np.asarray(out_ranks, dtype=np.int32),
            batch=np.int64(batch),
            scalars=np.asarray(scalars, dtype=np.int64),
            block_size=np.int32(DEFAULT_BLOCK_SIZE),
        )
    )
