"""Inspect generated PTX and optional assembler resource diagnostics."""

import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PtxAuditReport:
    arch: str
    f64_instructions: tuple[str, ...]
    local_memory_ops: tuple[str, ...]
    registers: int | None
    stack_frame_bytes: int | None
    spill_stores_bytes: int | None
    spill_loads_bytes: int | None


_INSTRUCTION = re.compile(r"(?:[\w$]+:\s*)?(?:@!?%[\w$]+\s+)?([a-z][\w.]*)\b")
_F64 = re.compile(r"\.f64\b")


def _assemble_verbose(ptx: str, arch: str) -> str:
    local_ptxas = Path(sys.executable).resolve().with_name("ptxas")
    ptxas = str(local_ptxas) if local_ptxas.is_file() else shutil.which("ptxas")
    if ptxas is None:
        return ""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "kernel.ptx"
        path.write_text(ptx, encoding="utf-8")
        result = subprocess.run(
            [ptxas, "-v", f"-arch={arch}", str(path), "-o", "/dev/null"],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(f"ptxas failed for {arch}:\n{result.stderr}")
    return result.stderr


def audit_ptx(ptx: str, *, arch: str = "sm_90", run_ptxas: bool = True) -> PtxAuditReport:
    f64: list[str] = []
    local: list[str] = []
    uncommented = re.sub(r"/\*.*?\*/|//[^\n]*", "", ptx, flags=re.DOTALL)
    for line in uncommented.splitlines():
        instruction = line.strip()
        match = _INSTRUCTION.match(instruction)
        if match is None:
            continue
        opcode = match[1]
        if _F64.search(opcode):
            f64.append(instruction)
        if opcode.startswith(("ld.local.", "st.local.")):
            local.append(instruction)

    diagnostics = _assemble_verbose(ptx, arch) if run_ptxas else ""

    def peak(pattern: str) -> int | None:
        return max((int(value) for value in re.findall(pattern, diagnostics)), default=None)

    return PtxAuditReport(
        arch=arch,
        f64_instructions=tuple(f64),
        local_memory_ops=tuple(local),
        registers=peak(r"Used (\d+) registers"),
        stack_frame_bytes=peak(r"(\d+) bytes stack frame"),
        spill_stores_bytes=peak(r"(\d+) bytes spill stores"),
        spill_loads_bytes=peak(r"(\d+) bytes spill loads"),
    )


def assert_fp32_clean(
    report: PtxAuditReport, *, allow_local_memory: bool = False, max_registers: int | None = None
) -> None:
    failures: list[str] = []
    if report.f64_instructions:
        failures.append("FP64 instructions: " + ", ".join(report.f64_instructions))
    if not allow_local_memory:
        if report.local_memory_ops:
            failures.append("local-memory instructions: " + ", ".join(report.local_memory_ops))
        if report.spill_stores_bytes or report.spill_loads_bytes:
            failures.append(
                f"register spills: {report.spill_stores_bytes or 0} store bytes, "
                f"{report.spill_loads_bytes or 0} load bytes"
            )
    if (
        max_registers is not None
        and report.registers is not None
        and report.registers > max_registers
    ):
        failures.append(f"register count {report.registers} exceeds the limit of {max_registers}")
    if failures:
        raise AssertionError(f"PTX audit failed for {report.arch}:\n" + "\n".join(failures))
