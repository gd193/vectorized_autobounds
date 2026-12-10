"""Inspect generated PTX, assembler resource diagnostics, occupancy, and optional SASS."""

import math
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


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
_SASS_LINE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b")
_SASS_F64 = re.compile(r"^(?:DADD|DMUL|DFMA|DSETP|DMNMX)(?:\.|$)|^(?:F2F|I2F|F2I)\..*F64")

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
    arch: str, registers: int, *, block_size: int = 256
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


def _parse_sass(text: str) -> SassStats:
    total = f64 = ldl = stl = ldg = stg = mufu = bra = 0
    for line in text.splitlines():
        match = _SASS_LINE.search(line)
        if match is None:
            continue
        op = match[1]
        total += 1
        if _SASS_F64.search(op):
            f64 += 1
        if op == "LDL" or op.startswith("LDL."):
            ldl += 1
        elif op == "STL" or op.startswith("STL."):
            stl += 1
        elif op == "LDG" or op.startswith("LDG."):
            ldg += 1
        elif op == "STG" or op.startswith("STG."):
            stg += 1
        elif op == "MUFU" or op.startswith("MUFU."):
            mufu += 1
        elif op in ("BRA", "BRX") or op.startswith(("BRA.", "BRX.")):
            bra += 1
    return SassStats(
        total_instructions=total,
        f64_ops=f64,
        local_loads=ldl,
        local_stores=stl,
        global_loads=ldg,
        global_stores=stg,
        mufu_ops=mufu,
        branches=bra,
    )


def _assemble_verbose(ptx: str, arch: str, *, include_sass: bool = False) -> tuple[str, SassStats | None]:
    ptxas = _find_tool("ptxas")
    if ptxas is None:
        return "", None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "kernel.ptx"
        cubin = Path(directory) / "kernel.cubin"
        path.write_text(ptx, encoding="utf-8")
        out_path = str(cubin) if include_sass else "/dev/null"
        result = subprocess.run(
            [ptxas, "-v", f"-arch={arch}", str(path), "-o", out_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"ptxas failed for {arch}:\n{result.stderr}")
        sass_stats: SassStats | None = None
        if include_sass and cubin.is_file():
            cuobjdump = _find_tool("cuobjdump")
            nvdisasm = None if cuobjdump is not None else _find_tool("nvdisasm")
            cmd = (
                [cuobjdump, "--dump-sass", str(cubin)]
                if cuobjdump is not None
                else ([nvdisasm, str(cubin)] if nvdisasm is not None else None)
            )
            if cmd is not None:
                dis = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if dis.returncode == 0:
                    sass_stats = _parse_sass(dis.stdout)
    return result.stderr, sass_stats


def audit_ptx(
    ptx: str,
    *,
    arch: str = "sm_90",
    run_ptxas: bool = True,
    include_sass: bool = False,
    block_size: int = 256,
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

    def peak(pattern: str) -> int | None:
        return max((int(value) for value in re.findall(pattern, diagnostics)), default=None)

    cmem_matches = [int(value) for value in re.findall(r"(\d+) bytes cmem\[\d+\]", diagnostics)]
    cmem_bytes = sum(cmem_matches) if cmem_matches else (0 if diagnostics else None)
    registers = peak(r"Used (\d+) registers")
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
        stack_frame_bytes=peak(r"(\d+) bytes stack frame"),
        spill_stores_bytes=peak(r"(\d+) bytes spill stores"),
        spill_loads_bytes=peak(r"(\d+) bytes spill loads"),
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
