"""Inspect generated PTX, assembler resource diagnostics, occupancy, SASS, and optional NCU."""

import csv
import io
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .ffi import DEFAULT_BLOCK_SIZE


@dataclass(frozen=True)
class PtxInstructionMix:
    total_instructions: int
    global_loads: int
    global_stores: int
    sfu_ops: int
    fp32_divs: int
    int_div_rem: int
    approx_ops: int
    branches: int
    cmem_bytes: int | None = None


@dataclass(frozen=True)
class OccupancyEstimate:
    arch: str
    block_size: int
    registers: int
    active_blocks_per_sm: int
    active_warps_per_sm: int
    max_warps_per_sm: int
    occupancy: float
    regs_to_next_tier: int | None
    next_tier_occupancy: float | None


@dataclass(frozen=True)
class SassStats:
    total_instructions: int
    f64_ops: int
    local_loads: int
    local_stores: int
    global_loads: int
    global_stores: int
    mufu_ops: int
    branches: int
    global_bytes_loaded: int = 0
    global_bytes_stored: int = 0
    vectorized_global_ops: int = 0
    fp32_flops: int = 0
    arithmetic_intensity: float | None = None
    uniform_ops: int = 0
    integer_addr_ops: int = 0
    predicated_select_ops: int = 0
    divergent_sync_ops: int = 0
    mufu_breakdown: tuple[tuple[str, int], ...] = ()
    peak_live_gprs: int | None = None
    peak_live_ugprs: int | None = None
    peak_gpr_pc: str | None = None
    peak_gpr_instruction: str | None = None
    peak_gpr_source: str | None = None


@dataclass(frozen=True)
class MaxRegSweepEntry:
    cap: int | None
    registers: int | None
    occupancy: OccupancyEstimate | None
    stack_frame_bytes: int | None
    spill_stores_bytes: int | None
    spill_loads_bytes: int | None


@dataclass(frozen=True)
class NcuProfileReport:
    kernel_name: str | None
    metrics: tuple[tuple[str, float], ...]
    permission_denied: bool = False
    error: str | None = None


@dataclass(frozen=True)
class PtxAuditReport:
    arch: str
    f64_instructions: tuple[str, ...]
    local_memory_ops: tuple[str, ...]
    registers: int | None
    stack_frame_bytes: int | None
    spill_stores_bytes: int | None
    spill_loads_bytes: int | None
    mix: PtxInstructionMix | None = None
    occupancy: OccupancyEstimate | None = None
    sass: SassStats | None = None


_INSTRUCTION = re.compile(r"(?:[\w$]+:\s*)?(?:@!?%[\w$]+\s+)?([a-z][\w.]*)\b")
_F64 = re.compile(r"\.f64\b")
_SFU_PREFIXES = ("ex2.", "lg2.", "sin.", "cos.", "rcp.", "rsqrt.", "sqrt.", "tanh.")
_FP32_DIV = re.compile(r"^div\..*\.f32\b")
_INT_DIV_REM = re.compile(r"^(?:div|rem)\.[su](?:16|32|64)\b")
_APPROX = re.compile(r"\.approx(?:\.|$)")
_SASS_LINE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b([^;]*)")
_SASS_F64 = re.compile(r"^(?:DADD|DMUL|DFMA|DSETP|DMNMX)(?:\.|$)|^(?:F2F|I2F|F2I)\..*F64")
_SASS_LIFE = re.compile(r"//\s*\|\s*(\d*)\s[^|]*\|[^|]*\|\s*(\d*)")
_SASS_SOURCE = re.compile(r'//##\s*File\s+"([^"]+)",\s*line\s+(\d+)')
_SASS_SECTION = re.compile(r"^\s*\.section\s+(\.text\.[^,\s]+)")
_UNIFORM_OPS = frozenset(
    {"ULDC", "UIMAD", "UIADD3", "UMOV", "USHF", "ULEA", "USEL", "UISETP", "UPLOP3", "ULOP3"}
)
_INT_ADDR_OPS = frozenset({"IMAD", "IADD3", "LEA", "SHF"})

# (max_warps_per_sm, max_blocks_per_sm, regs_per_sm, subpartitions, reg_alloc_granularity)
_ARCH_SPECS: dict[str, tuple[int, int, int, int, int]] = {
    "sm_80": (64, 32, 65536, 4, 256),
    "sm_86": (48, 16, 65536, 4, 256),
    "sm_87": (48, 16, 65536, 4, 256),
    "sm_89": (48, 24, 65536, 4, 256),
    "sm_90": (64, 32, 65536, 4, 256),
    "sm_100": (64, 32, 65536, 4, 256),
    "sm_120": (48, 24, 65536, 4, 256),
}
_WARP_SIZE = 32
_MAX_REGS_PER_THREAD = 255

_NCU_DEFAULT_METRICS = (
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "smsp__thread_inst_executed_per_inst_executed.ratio",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
)


def _find_tool(name: str) -> str | None:
    local = Path(sys.executable).resolve().with_name(name)
    return str(local) if local.is_file() else shutil.which(name)


def _active_blocks_for_regs(
    registers: int,
    block_size: int,
    max_warps_per_sm: int,
    max_blocks_per_sm: int,
    regs_per_sm: int,
    subpartitions: int,
    reg_granularity: int,
) -> tuple[int, int]:
    if registers <= 0 or registers > _MAX_REGS_PER_THREAD or block_size <= 0:
        return 0, 0
    warps_per_block = math.ceil(block_size / _WARP_SIZE)
    if warps_per_block > max_warps_per_sm:
        return 0, 0
    regs_per_warp = math.ceil((registers * _WARP_SIZE) / reg_granularity) * reg_granularity
    regs_per_subp = regs_per_sm // subpartitions
    warps_per_sm = min(max_warps_per_sm, subpartitions * (regs_per_subp // regs_per_warp))
    blocks = min(max_blocks_per_sm, warps_per_sm // warps_per_block)
    return blocks, blocks * warps_per_block


def estimate_occupancy(
    arch: str, registers: int, *, block_size: int = DEFAULT_BLOCK_SIZE
) -> OccupancyEstimate | None:
    """Compute theoretical register-limited occupancy and headroom to the next tier."""
    spec = _ARCH_SPECS.get(arch.rstrip("a"))
    if spec is None:
        return None
    max_warps, max_blocks, regs_per_sm, subp, gran = spec
    blocks, warps = _active_blocks_for_regs(
        registers, block_size, max_warps, max_blocks, regs_per_sm, subp, gran
    )
    occupancy = warps / max_warps
    regs_to_next: int | None = None
    next_occ: float | None = None
    for candidate in range(min(registers, _MAX_REGS_PER_THREAD) - 1, 0, -1):
        cand_blocks, cand_warps = _active_blocks_for_regs(
            candidate, block_size, max_warps, max_blocks, regs_per_sm, subp, gran
        )
        if cand_blocks > blocks:
            regs_to_next = registers - candidate
            next_occ = cand_warps / max_warps
            break
    return OccupancyEstimate(
        arch=arch,
        block_size=block_size,
        registers=registers,
        active_blocks_per_sm=blocks,
        active_warps_per_sm=warps,
        max_warps_per_sm=max_warps,
        occupancy=occupancy,
        regs_to_next_tier=regs_to_next,
        next_tier_occupancy=next_occ,
    )


def _mem_op_bytes(op: str) -> int:
    tokens = op.split(".")
    if "128" in tokens:
        return 16
    if "64" in tokens:
        return 8
    if "U16" in tokens or "S16" in tokens or "16" in tokens:
        return 2
    if "U8" in tokens or "S8" in tokens or "8" in tokens:
        return 1
    return 4


def _sass_instructions(
    text: str,
) -> Iterator[tuple[tuple[str | None, str], str | None, str, str, str]]:
    section = None
    source = None
    for line in text.splitlines():
        if match := _SASS_SECTION.match(line):
            section = match[1]
            source = None
        if match := _SASS_SOURCE.search(line):
            source = f"{Path(match[1]).name}:{match[2]}"
        if match := _SASS_LINE.search(line):
            yield (section, match[1]), source, match[2], match[3].strip(), line


def _parse_sass(text: str, line_info: str = "") -> SassStats:
    total = f64 = ldl = stl = ldg = stg = mufu = bra = 0
    bytes_ld = bytes_st = vec_global = flops = 0
    uniform = int_addr = pred_sel = div_sync = 0
    mufu_counts: Counter[str] = Counter()
    peak_gpr: int | None = None
    peak_ugpr: int | None = None
    peak_location: tuple[str | None, str] | None = None
    peak_inst: str | None = None
    peak_src: str | None = None
    for location, source, op, rest, line in _sass_instructions(text):
        base = op.partition(".")[0]
        total += 1
        if _SASS_F64.search(op):
            f64 += 1
        if base == "LDL":
            ldl += 1
        elif base == "STL":
            stl += 1
        elif base == "LDG":
            ldg += 1
            width = _mem_op_bytes(op)
            bytes_ld += width
            if width >= 8:
                vec_global += 1
        elif base == "STG":
            stg += 1
            width = _mem_op_bytes(op)
            bytes_st += width
            if width >= 8:
                vec_global += 1
        elif base == "MUFU":
            mufu += 1
            flops += 1
            subop = op.split(".")[1] if "." in op else "MUFU"
            mufu_counts[subop] += 1
        elif base in ("BRA", "BRX"):
            bra += 1
        elif base in ("BSSY", "BSYNC"):
            div_sync += 1

        if base == "FFMA":
            flops += 2
        elif base in ("FADD", "FMUL"):
            flops += 1
        if base in _UNIFORM_OPS:
            uniform += 1
        elif base in _INT_ADDR_OPS:
            int_addr += 1
        if base in ("SEL", "FSETP", "ISETP"):
            pred_sel += 1

        life = _SASS_LIFE.search(line)
        if life is not None:
            if life[1]:
                live_gpr = int(life[1])
                if peak_gpr is None or live_gpr > peak_gpr:
                    peak_gpr = live_gpr
                    peak_location = location
                    peak_inst = f"{op} {rest}".strip()
                    peak_src = source
            if life[2]:
                live_ugpr = int(life[2])
                if peak_ugpr is None or live_ugpr > peak_ugpr:
                    peak_ugpr = live_ugpr

    if peak_src is None and peak_location is not None:
        peak_src = next(
            (source for location, source, *_ in _sass_instructions(line_info) if location == peak_location),
            None,
        )
    total_bytes = bytes_ld + bytes_st
    intensity = flops / total_bytes if total_bytes > 0 else None
    return SassStats(
        total_instructions=total,
        f64_ops=f64,
        local_loads=ldl,
        local_stores=stl,
        global_loads=ldg,
        global_stores=stg,
        mufu_ops=mufu,
        branches=bra,
        global_bytes_loaded=bytes_ld,
        global_bytes_stored=bytes_st,
        vectorized_global_ops=vec_global,
        fp32_flops=flops,
        arithmetic_intensity=intensity,
        uniform_ops=uniform,
        integer_addr_ops=int_addr,
        predicated_select_ops=pred_sel,
        divergent_sync_ops=div_sync,
        mufu_breakdown=tuple(sorted(mufu_counts.items())),
        peak_live_gprs=peak_gpr,
        peak_live_ugprs=peak_ugpr,
        peak_gpr_pc=peak_location[1] if peak_location is not None else None,
        peak_gpr_instruction=peak_inst,
        peak_gpr_source=peak_src,
    )


def _assemble_verbose(
    ptx: str,
    arch: str,
    *,
    include_sass: bool = False,
    maxrregcount: int | None = None,
) -> tuple[str, SassStats | None]:
    ptxas = _find_tool("ptxas")
    if ptxas is None:
        return "", None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "kernel.ptx"
        cubin = Path(directory) / "kernel.cubin"
        path.write_text(ptx, encoding="utf-8")
        out_path = str(cubin) if include_sass else "/dev/null"
        cmd = [ptxas, "-v", f"-arch={arch}"]
        if maxrregcount is not None:
            cmd.append(f"--maxrregcount={maxrregcount}")
        cmd.extend((str(path), "-o", out_path))
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(f"ptxas failed for {arch}:\n{result.stderr}")
        sass_stats: SassStats | None = None
        if include_sass and cubin.is_file():
            # Prefer nvdisasm for live-register ranges + lineinfo; fall back to cuobjdump.
            nvdisasm = _find_tool("nvdisasm")
            cuobjdump = None if nvdisasm is not None else _find_tool("cuobjdump")
            dis_cmd = (
                [nvdisasm, "--print-life-ranges", "--print-code", str(cubin)]
                if nvdisasm is not None
                else ([cuobjdump, "--dump-sass", str(cubin)] if cuobjdump is not None else None)
            )
            if dis_cmd is not None:
                dis = subprocess.run(dis_cmd, capture_output=True, text=True, check=False)
                if dis.returncode == 0:
                    line_info = ""
                    if nvdisasm is not None:
                        # CUDA 13.4 ignores line info when life ranges are also requested.
                        lines = subprocess.run(
                            [nvdisasm, "--print-line-info", "--print-code", str(cubin)],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        if lines.returncode == 0:
                            line_info = lines.stdout
                    sass_stats = _parse_sass(dis.stdout, line_info)
    return result.stderr, sass_stats


def _parse_ptxas_peak(diagnostics: str, pattern: str) -> int | None:
    return max((int(value) for value in re.findall(pattern, diagnostics)), default=None)


def sweep_maxrregcount(
    ptx: str,
    *,
    arch: str = "sm_90",
    caps: Sequence[int] | None = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
    max_tiers: int = 3,
) -> tuple[MaxRegSweepEntry, ...]:
    """Sweep ptxas --maxrregcount across occupancy tier ceilings to check for spill-free wins."""
    base_diag, _ = _assemble_verbose(ptx, arch)
    if not base_diag:
        return ()
    base_regs = _parse_ptxas_peak(base_diag, r"Used (\d+) registers")
    entries = [
        MaxRegSweepEntry(
            cap=None,
            registers=base_regs,
            occupancy=(
                estimate_occupancy(arch, base_regs, block_size=block_size)
                if base_regs is not None
                else None
            ),
            stack_frame_bytes=_parse_ptxas_peak(base_diag, r"(\d+) bytes stack frame"),
            spill_stores_bytes=_parse_ptxas_peak(base_diag, r"(\d+) bytes spill stores"),
            spill_loads_bytes=_parse_ptxas_peak(base_diag, r"(\d+) bytes spill loads"),
        )
    ]
    if caps is None:
        tier_caps: list[int] = []
        current = base_regs
        while current is not None and len(tier_caps) < max_tiers:
            occ = estimate_occupancy(arch, current, block_size=block_size)
            if occ is None or occ.regs_to_next_tier is None:
                break
            next_cap = current - occ.regs_to_next_tier
            tier_caps.append(next_cap)
            current = next_cap
        target_caps: Sequence[int] = tier_caps
    else:
        target_caps = caps

    for cap in target_caps:
        diag, _ = _assemble_verbose(ptx, arch, maxrregcount=cap)
        regs = _parse_ptxas_peak(diag, r"Used (\d+) registers")
        entries.append(
            MaxRegSweepEntry(
                cap=cap,
                registers=regs,
                occupancy=(
                    estimate_occupancy(arch, regs, block_size=block_size)
                    if regs is not None
                    else None
                ),
                stack_frame_bytes=_parse_ptxas_peak(diag, r"(\d+) bytes stack frame"),
                spill_stores_bytes=_parse_ptxas_peak(diag, r"(\d+) bytes spill stores"),
                spill_loads_bytes=_parse_ptxas_peak(diag, r"(\d+) bytes spill loads"),
            )
        )
    return tuple(entries)


def profile_ncu(
    command: Sequence[str],
    *,
    kernel_regex: str = "jnp_entry",
    metrics: Sequence[str] = _NCU_DEFAULT_METRICS,
    extra_args: Sequence[str] = (),
) -> NcuProfileReport:
    """Run Nsight Compute (ncu) on a command; reports admin counter restrictions gracefully."""
    ncu = _find_tool("ncu")
    if ncu is None:
        return NcuProfileReport(None, (), error="ncu executable not found")
    cmd = [
        ncu,
        "--csv",
        "--kernel-name-base",
        "demangled",
        "--kernel-name",
        f"regex:{kernel_regex}",
        "--metrics",
        ",".join(metrics),
        *extra_args,
        *command,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = f"{result.stdout}\n{result.stderr}"
    if "ERR_NVGPUCTRPERM" in combined:
        return NcuProfileReport(
            None,
            (),
            permission_denied=True,
            error="GPU performance counters disabled by administrator (ERR_NVGPUCTRPERM)",
        )
    if result.returncode:
        return NcuProfileReport(None, (), error=result.stderr.strip() or f"ncu exited {result.returncode}")

    lines = [line for line in result.stdout.splitlines() if line.startswith('"')]
    if not lines:
        return NcuProfileReport(None, (), error="No matching kernels captured by ncu")
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    captured: list[tuple[str, float]] = []
    kernel_name: str | None = None
    for row in reader:
        kernel_name = kernel_name or row.get("Kernel Name")
        name = row.get("Metric Name")
        raw_val = row.get("Metric Value", "").replace(",", "")
        if name and raw_val:
            try:
                captured.append((name, float(raw_val)))
            except ValueError:
                continue
    return NcuProfileReport(kernel_name=kernel_name, metrics=tuple(captured))


def audit_ptx(
    ptx: str,
    *,
    arch: str = "sm_90",
    run_ptxas: bool = True,
    include_sass: bool = False,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> PtxAuditReport:
    f64: list[str] = []
    local: list[str] = []
    total = g_ld = g_st = sfu = fp32_div = int_div = approx = bra = 0
    uncommented = re.sub(r"/\*.*?\*/|//[^\n]*", "", ptx, flags=re.DOTALL)
    for line in uncommented.splitlines():
        instruction = line.strip()
        match = _INSTRUCTION.match(instruction)
        if match is None:
            continue
        opcode = match[1]
        total += 1
        if _F64.search(opcode):
            f64.append(instruction)
        if opcode.startswith(("ld.local.", "st.local.")):
            local.append(instruction)
        elif opcode.startswith("ld.global."):
            g_ld += 1
        elif opcode.startswith("st.global."):
            g_st += 1
        if opcode.startswith(_SFU_PREFIXES):
            sfu += 1
        if _FP32_DIV.search(opcode):
            fp32_div += 1
        elif _INT_DIV_REM.search(opcode):
            int_div += 1
        if _APPROX.search(opcode):
            approx += 1
        if opcode == "bra" or opcode.startswith("bra."):
            bra += 1

    diagnostics, sass_stats = (
        _assemble_verbose(ptx, arch, include_sass=include_sass) if run_ptxas else ("", None)
    )

    cmem_matches = [int(value) for value in re.findall(r"(\d+) bytes cmem\[\d+\]", diagnostics)]
    cmem_bytes = sum(cmem_matches) if cmem_matches else (0 if diagnostics else None)
    registers = _parse_ptxas_peak(diagnostics, r"Used (\d+) registers")
    occupancy = (
        estimate_occupancy(arch, registers, block_size=block_size)
        if registers is not None
        else None
    )

    return PtxAuditReport(
        arch=arch,
        f64_instructions=tuple(f64),
        local_memory_ops=tuple(local),
        registers=registers,
        stack_frame_bytes=_parse_ptxas_peak(diagnostics, r"(\d+) bytes stack frame"),
        spill_stores_bytes=_parse_ptxas_peak(diagnostics, r"(\d+) bytes spill stores"),
        spill_loads_bytes=_parse_ptxas_peak(diagnostics, r"(\d+) bytes spill loads"),
        mix=PtxInstructionMix(
            total_instructions=total,
            global_loads=g_ld,
            global_stores=g_st,
            sfu_ops=sfu,
            fp32_divs=fp32_div,
            int_div_rem=int_div,
            approx_ops=approx,
            branches=bra,
            cmem_bytes=cmem_bytes,
        ),
        occupancy=occupancy,
        sass=sass_stats,
    )


def assert_fp32_clean(
    report: PtxAuditReport,
    *,
    allow_local_memory: bool = False,
    max_registers: int | None = None,
    forbid_int_div: bool = False,
    min_occupancy: float | None = None,
) -> None:
    failures: list[str] = []
    if report.f64_instructions:
        failures.append("FP64 instructions: " + ", ".join(report.f64_instructions))
    if report.sass is not None and report.sass.f64_ops:
        failures.append(f"SASS FP64 instructions: {report.sass.f64_ops}")
    if not allow_local_memory:
        if report.local_memory_ops:
            failures.append("local-memory instructions: " + ", ".join(report.local_memory_ops))
        if report.spill_stores_bytes or report.spill_loads_bytes:
            failures.append(
                f"register spills: {report.spill_stores_bytes or 0} store bytes, "
                f"{report.spill_loads_bytes or 0} load bytes"
            )
        if report.sass is not None and (report.sass.local_loads or report.sass.local_stores):
            failures.append(
                f"SASS local memory: {report.sass.local_loads} loads, "
                f"{report.sass.local_stores} stores"
            )
    if (
        max_registers is not None
        and report.registers is not None
        and report.registers > max_registers
    ):
        failures.append(f"register count {report.registers} exceeds the limit of {max_registers}")
    if forbid_int_div and report.mix is not None and report.mix.int_div_rem:
        failures.append(f"integer div/rem instructions: {report.mix.int_div_rem}")
    if (
        min_occupancy is not None
        and report.occupancy is not None
        and report.occupancy.occupancy < min_occupancy
    ):
        failures.append(
            f"occupancy {report.occupancy.occupancy:.1%} below minimum {min_occupancy:.1%} "
            f"({report.occupancy.registers} regs)"
        )
    if failures:
        raise AssertionError(f"PTX audit failed for {report.arch}:\n" + "\n".join(failures))
