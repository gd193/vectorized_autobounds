"""Phase 1 cache, compilation, and native XLA FFI acceptance tests."""

import os
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import jax
import numpy as np
import pytest

from jnp_bounds.runtime import (
    KernelSpec,
    assert_fp32_clean,
    audit_ptx,
    cache_dir,
    compile_cpu,
    compile_cuda,
    compile_cuda_ptx,
    estimate_occupancy,
    invoke_kernel,
    profile_ncu,
    sweep_maxrregcount,
)
from jnp_bounds.runtime.cache import artifact_key, atomic_write_bytes, collect_header_closure

_SCALE = KernelSpec(
    "scale",
    """
#include "jnp/core/launch.hpp"

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 lane) {
    args.output_ptr<float>(0)[lane] = 3.0f * args.input_ptr<float>(0)[lane];
}
JNP_DEFINE_KERNEL(body)
""",
)

_MIXED = KernelSpec(
    "mixed",
    """
#include "jnp/core/launch.hpp"

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 lane) {
    const auto lc = args.decode_lane(lane);
    const auto batch = args.batch;
    const auto tid = lc.tid;
    const auto bias_offset = args.input_vmap_offset(1, lc);
    const auto* values = args.input_ptr<float>(0, args.input_vmap_offset(0, lc));
    const auto* bias = args.input_ptr<float>(1, bias_offset);
    auto* adjusted = args.output_ptr<float>(0, args.output_vmap_offset(0, lc));
    auto* difference = args.output_ptr<float>(1, args.output_vmap_offset(1, lc));
    const float b = bias[tid % args.scalars[0]];
    adjusted[tid] = values[tid] + b;
    adjusted[batch + tid] = values[batch + tid] + b;
    // Expose the bias's physical offset to check that unmapped axes use stride zero.
    difference[tid] = values[tid] - values[batch + tid] + static_cast<float>(bias_offset);
}
JNP_DEFINE_KERNEL(body)
""",
)

_CPP23 = """
#include "jnp/core/launch.hpp"

template <class T>
concept Arithmetic = requires(T x) { x * x; };

template <double Scale>
JNP_HD constexpr float factor(float x) {
    if consteval {
        return static_cast<float>(Scale);
    } else {
        return x;
    }
}

template <Arithmetic T, double Scale>
JNP_HD consteval T constant() { return static_cast<T>(factor<Scale>(0.0f)); }

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 lane) {
    args.output_ptr<float>(0)[lane] = constant<float, 1.25>() * args.input_ptr<float>(0)[lane];
}
JNP_DEFINE_KERNEL(body)
"""

_F64 = """
#include "jnp/core/launch.hpp"

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 lane) {
    const double value = static_cast<double>(args.input_ptr<float>(0)[lane]);
    args.output_ptr<float>(0)[lane] = static_cast<float>(value * value + 1.0);
}
JNP_DEFINE_KERNEL(body)
"""

_NONFINITE = KernelSpec(
    "nonfinite",
    """
#include "jnp/core/launch.hpp"

JNP_HD void body(const jnp::LaunchArgs& args, jnp::i64 lane) {
    const float x = args.input_ptr<float>(0)[lane];
    args.output_ptr<float>(0)[lane] = x + 1.0f;
    args.output_ptr<float>(1)[lane] = __builtin_isfinite(x) ? 1.0f : 0.0f;
}
JNP_DEFINE_KERNEL(body)
""",
)

Backend = Literal["cpu", "cuda"]
ArrayPair = tuple[jax.Array, jax.Array]


def _scale(values: jax.Array, platform: Backend) -> jax.Array:
    (result,) = invoke_kernel(
        _SCALE,
        (values,),
        (jax.ShapeDtypeStruct(values.shape, values.dtype),),
        batch=values.size,
        in_ranks=(1,),
        out_ranks=(1,),
        platform=platform,
    )
    return result


def _mixed(platform: Backend) -> Callable[[jax.Array, jax.Array], ArrayPair]:
    def apply(values: jax.Array, bias: jax.Array) -> ArrayPair:
        batch = values.shape[1]
        adjusted, difference = invoke_kernel(
            _MIXED,
            (values, bias),
            (
                jax.ShapeDtypeStruct((2, batch), values.dtype),
                jax.ShapeDtypeStruct((1, batch), values.dtype),
            ),
            batch=batch,
            in_ranks=(2, 1),
            out_ranks=(2, 2),
            scalars=(batch // 2,),
            platform=platform,
        )
        return adjusted, difference

    return apply


@pytest.fixture
def cpu_device() -> jax.Device:
    return jax.local_devices(backend="cpu")[0]


@pytest.fixture
def cuda_device() -> jax.Device:
    try:
        devices = jax.local_devices(backend="cuda")
    except (RuntimeError, ValueError):
        pytest.skip("CUDA device required")
    if not devices:
        pytest.skip("CUDA device required")
    return devices[0]


def test_cache_dir_avoids_home_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("JNP_BOUNDS_CACHE_DIR", raising=False)
    default = cache_dir()
    assert default == Path(f"/tmp/jnp_bounds_cache_{os.getuid()}").resolve()
    assert not default.is_relative_to(Path.home())
    configured = tmp_path / "subdir" / "artifacts"
    monkeypatch.setenv("JNP_BOUNDS_CACHE_DIR", str(configured))
    assert cache_dir() == configured
    assert configured.is_dir()


def test_artifact_key_tracks_transitive_headers_and_flags(tmp_path: Path) -> None:
    source = '#include "outer.hpp"\n'
    outer, inner = tmp_path / "outer.hpp", tmp_path / "inner.hpp"
    outer.write_bytes(b'#include "inner.hpp"\n')
    inner.write_bytes(b"constexpr int inner = 1;\n")

    def key(text: str = source, target: str = "cuda:sm_90", flags: tuple[str, ...] = ()) -> str:
        return artifact_key(
            text, target=target, compiler_id="compiler", flags=flags, include_dirs=(tmp_path,)
        )

    assert collect_header_closure(source, (tmp_path,)) == (
        ("inner.hpp", inner.read_bytes()),
        ("outer.hpp", outer.read_bytes()),
    )
    original = key()
    assert len(original) == 32
    assert key(source + "// change\n") != original
    assert key(target="cuda:sm_86") != original
    assert key(flags=("-O3",)) != original
    inner.write_bytes(b"constexpr int inner = 2;\n")
    assert key() != original
    inner.unlink()
    with pytest.raises(FileNotFoundError, match="inner.hpp"):
        key()


def test_atomic_write_and_disk_cache_hit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("JNP_BOUNDS_CACHE_DIR", str(tmp_path))
    destination = tmp_path / "payload"
    atomic_write_bytes(destination, b"old")
    with destination.open("rb") as previous:
        assert atomic_write_bytes(destination, b"new") == destination
        assert previous.read() == b"old"
    assert destination.read_bytes() == b"new"

    artifact = compile_cpu(_SCALE.source)
    initial = artifact.path.stat()
    assert artifact.path.read_bytes().startswith(b"\x7fELF")
    assert compile_cpu(_SCALE.source) == artifact
    cached = artifact.path.stat()
    assert (cached.st_ino, cached.st_mtime_ns) == (initial.st_ino, initial.st_mtime_ns)
    assert set(tmp_path.iterdir()) == {destination, artifact.path}


def test_nvrtc_compiles_freestanding_cpp23_cubin_and_ptx() -> None:
    artifact = compile_cuda(_CPP23, sm_arch="sm_90")
    assert artifact.arch == "sm_90"
    assert artifact.path.suffix == ".cubin"
    assert artifact.path.read_bytes().startswith(b"\x7fELF")
    ptx = compile_cuda_ptx(_CPP23, compute_arch="compute_90")
    assert ".target sm_90" in ptx
    assert ".entry jnp_entry(" in ptx
    cached = compile_cuda(_CPP23, sm_arch="sm_90")
    assert cached.path == artifact.path
    assert cached.ptx == ptx


def test_ptx_audit_passes_clean_fp32_and_catches_f64_leak() -> None:
    clean = audit_ptx(compile_cuda_ptx(_SCALE.source))
    assert_fp32_clean(clean)

    leaky = audit_ptx(compile_cuda_ptx(_F64), run_ptxas=False)
    assert any("cvt." in instruction for instruction in leaky.f64_instructions)
    with pytest.raises(AssertionError, match="FP64"):
        assert_fp32_clean(leaky)

    local = audit_ptx(
        "// cvt.f64.f32\n.reg .f64 %rd;\n @!%p1 ld.local.f32 %f1, [%rd1];\n",
        run_ptxas=False,
    )
    assert len(local.local_memory_ops) == 1
    assert not local.f64_instructions
    with pytest.raises(AssertionError, match="local-memory"):
        assert_fp32_clean(local)
    assert_fp32_clean(local, allow_local_memory=True)


def test_ptx_audit_instruction_mix_occupancy_and_sass() -> None:
    occ_full = estimate_occupancy("sm_86", 32, block_size=256)
    assert occ_full is not None
    assert occ_full.active_blocks_per_sm == 6
    assert occ_full.active_warps_per_sm == 48
    assert occ_full.occupancy == pytest.approx(1.0)
    assert occ_full.regs_to_next_tier is None

    occ_cliff = estimate_occupancy("sm_86", 82, block_size=256)
    assert occ_cliff is not None
    assert occ_cliff.active_blocks_per_sm == 2
    assert occ_cliff.occupancy == pytest.approx(16 / 48)
    assert occ_cliff.regs_to_next_tier == 2
    assert occ_cliff.next_tier_occupancy == pytest.approx(24 / 48)

    occ_hopper = estimate_occupancy("sm_90", 64, block_size=256)
    assert occ_hopper is not None
    assert occ_hopper.active_blocks_per_sm == 4
    assert occ_hopper.occupancy == pytest.approx(0.5)

    synthetic = audit_ptx(
        "\n".join(
            (
                "ld.global.f32 %f1, [%rd1];",
                "ex2.approx.f32 %f2, %f1;",
                "div.rn.f32 %f3, %f2, %f1;",
                "div.s32 %r1, %r2, %r3;",
                "rem.u32 %r4, %r2, %r3;",
                "@%p1 bra L_exit;",
                "st.global.f32 [%rd2], %f3;",
            )
        ),
        run_ptxas=False,
    )
    assert synthetic.mix is not None
    assert synthetic.mix.global_loads == 1
    assert synthetic.mix.global_stores == 1
    assert synthetic.mix.sfu_ops == 1
    assert synthetic.mix.fp32_divs == 1
    assert synthetic.mix.int_div_rem == 2
    assert synthetic.mix.approx_ops == 1
    assert synthetic.mix.branches == 1
    assert synthetic.mix.cmem_bytes is None
    with pytest.raises(AssertionError, match="integer div/rem"):
        assert_fp32_clean(synthetic, forbid_int_div=True)

    full = audit_ptx(
        compile_cuda_ptx(_SCALE.source, compute_arch="compute_86", extra_flags=("-lineinfo",)),
        arch="sm_86",
        include_sass=True,
    )
    assert_fp32_clean(full, forbid_int_div=True, min_occupancy=0.5)
    assert full.mix is not None and full.mix.global_loads >= 1 and full.mix.global_stores >= 1
    assert full.mix.cmem_bytes is not None and full.mix.cmem_bytes >= 0
    assert full.occupancy is not None and full.occupancy.occupancy >= 0.5
    assert full.occupancy.block_size == _SCALE.block_size
    assert full.sass is not None
    assert full.sass.total_instructions > 0
    assert full.sass.f64_ops == 0
    assert full.sass.local_loads == 0 and full.sass.local_stores == 0
    assert full.sass.global_loads >= 1 and full.sass.global_stores >= 1
    assert full.sass.global_bytes_loaded >= 4 and full.sass.global_bytes_stored >= 4
    assert full.sass.fp32_flops >= 1 and full.sass.arithmetic_intensity is not None
    assert full.sass.uniform_ops >= 1
    assert full.sass.peak_live_gprs is not None and full.sass.peak_live_gprs > 0
    assert full.sass.peak_gpr_pc is not None and full.sass.peak_gpr_instruction is not None
    assert full.sass.peak_gpr_source is not None
    with pytest.raises(AssertionError, match="occupancy"):
        assert_fp32_clean(full, min_occupancy=1.1)

    ptx_86 = compile_cuda_ptx(_SCALE.source, compute_arch="compute_86")
    sweep = sweep_maxrregcount(ptx_86, arch="sm_86", caps=(32,))
    assert len(sweep) == 2
    assert sweep[0].cap is None and sweep[0].registers is not None
    assert sweep[1].cap == 32 and sweep[1].registers is not None and sweep[1].registers <= 32
    assert sweep[1].occupancy is not None
    assert sweep[1].occupancy.block_size == _SCALE.block_size


def test_profile_ncu_handles_permission_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0], 1, stdout="", stderr="==ERROR== ERR_NVGPUCTRPERM - The user does not have permission"
        )

    monkeypatch.setattr("jnp_bounds.runtime.ptx_audit._find_tool", lambda name: "/usr/bin/ncu")
    monkeypatch.setattr("jnp_bounds.runtime.ptx_audit.subprocess.run", fake_run)
    report = profile_ncu(["python", "-c", "pass"])
    assert report.permission_denied is True
    assert report.metrics == ()
    assert report.error is not None and "ERR_NVGPUCTRPERM" in report.error


def _check_mixed_io(device: jax.Device, platform: Backend) -> None:
    batch = 12
    values = np.arange(2 * batch, dtype=np.float32).reshape(2, batch)
    bias = np.arange(batch, dtype=np.float32) * 2
    adjusted, difference = jax.jit(_mixed(platform))(
        jax.device_put(values, device), jax.device_put(bias, device)
    )
    np.testing.assert_array_equal(adjusted, values + bias[np.arange(batch) % (batch // 2)])
    np.testing.assert_array_equal(difference, values[:1] - values[1:])


def _check_nested_vmap(device: jax.Device, platform: Backend) -> None:
    outer, inner, batch = 3, 5, 14
    values = np.arange(outer * inner * 2 * batch, dtype=np.float32).reshape(outer, inner, 2, batch)
    bias = np.arange(outer * batch, dtype=np.float32).reshape(outer, batch)
    mapped = jax.jit(jax.vmap(jax.vmap(_mixed(platform), in_axes=(0, None)), in_axes=(0, 0)))
    operands = jax.device_put(values, device), jax.device_put(bias, device)
    lowered = mapped.lower(*operands)
    (custom_call,) = (line for line in lowered.as_text().splitlines() if "@jnp_bounds.run(" in line)
    assert f"tensor<{outer}x1x{batch}xf32>" in custom_call

    adjusted, difference = lowered.compile()(*operands)
    expected_bias = bias[:, np.arange(batch) % (batch // 2)]
    np.testing.assert_array_equal(adjusted, values + expected_bias[:, None, None, :])
    physical_bias_offsets = (np.arange(outer, dtype=np.float32) * batch)[:, None, None, None]
    np.testing.assert_array_equal(
        difference, values[:, :, :1, :] - values[:, :, 1:, :] + physical_bias_offsets
    )


def _check_batches(device: jax.Device, platform: Backend, large_batch: int) -> None:
    run = jax.jit(lambda values: _scale(values, platform))
    for batch in (0, large_batch):
        values = np.arange(batch, dtype=np.float32)
        result = run(jax.device_put(values, device))
        assert result.shape == (batch,)
        np.testing.assert_array_equal(result, 3 * values)


def test_cpu_mixed_io_multi_output_and_scalars(cpu_device: jax.Device) -> None:
    _check_mixed_io(cpu_device, "cpu")


def test_cpu_nested_mixed_axis_vmap_expand_dims(cpu_device: jax.Device) -> None:
    _check_nested_vmap(cpu_device, "cpu")


def test_cpu_empty_and_large_batch(cpu_device: jax.Device) -> None:
    _check_batches(cpu_device, "cpu", 50_000)


def test_cpu_preserves_inf_and_nan_semantics(cpu_device: jax.Device) -> None:
    values = np.array([-np.inf, np.inf, np.nan, -2.0], dtype=np.float32)
    metadata = jax.ShapeDtypeStruct(values.shape, values.dtype)
    result, finite = invoke_kernel(
        _NONFINITE,
        (jax.device_put(values, cpu_device),),
        (metadata, metadata),
        batch=values.size,
        in_ranks=(1,),
        out_ranks=(1, 1),
    )
    np.testing.assert_array_equal(result, values + 1)
    np.testing.assert_array_equal(finite, np.isfinite(values).astype(np.float32))


def test_cpu_fresh_process_cache_recovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("JNP_BOUNDS_CACHE_DIR", str(tmp_path))
    artifact = compile_cpu(_SCALE.source)
    script = """
import sys

import jax
import numpy as np

from jnp_bounds.runtime import ensure_registered

ensure_registered()
values = np.arange(16, dtype=np.float32)
(result,) = jax.ffi.ffi_call(
    "jnp_bounds.run",
    (jax.ShapeDtypeStruct(values.shape, values.dtype),),
    vmap_method="expand_dims",
)(
    jax.device_put(values),
    artifact_key=sys.argv[1],
    schema_version=np.int32(1),
    in_ranks=np.array([1], dtype=np.int32),
    out_ranks=np.array([1], dtype=np.int32),
    batch=np.int64(values.size),
    scalars=np.array([], dtype=np.int64),
    block_size=np.int32(128),
)
np.testing.assert_array_equal(result, 3 * values)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, artifact.key],
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.cuda
def test_cuda_mixed_io_multi_output_and_scalars(cuda_device: jax.Device) -> None:
    _check_mixed_io(cuda_device, "cuda")


@pytest.mark.cuda
def test_cuda_nested_mixed_axis_vmap_expand_dims(cuda_device: jax.Device) -> None:
    _check_nested_vmap(cuda_device, "cuda")


@pytest.mark.cuda
def test_cuda_empty_and_large_batch(cuda_device: jax.Device) -> None:
    _check_batches(cuda_device, "cuda", 200_000)


@pytest.mark.cuda
def test_cuda_repeated_jit_execution_and_different_buffers(cuda_device: jax.Device) -> None:
    original = np.arange(4096, dtype=np.float32)
    inputs = [jax.device_put(original + step, cuda_device) for step in range(5)]
    run = jax.jit(lambda values: _scale(values, "cuda")).lower(inputs[0]).compile()
    for step, values in enumerate(inputs):
        np.testing.assert_array_equal(run(values), 3 * (original + step))


@pytest.mark.cuda
def test_cuda_concurrent_executions(cuda_device: jax.Device) -> None:
    original = np.arange(200_000, dtype=np.float32)
    inputs = [jax.device_put(original + step, cuda_device) for step in range(4)]
    run = jax.jit(lambda values: _scale(values, "cuda"))
    run(inputs[0]).block_until_ready()
    barrier = threading.Barrier(len(inputs), timeout=30)

    def check(step: int) -> None:
        barrier.wait()
        np.testing.assert_array_equal(run(inputs[step]), 3 * (original + step))

    with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
        list(pool.map(check, range(len(inputs))))
