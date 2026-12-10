"""Content-addressed storage for native kernel artifacts."""

import hashlib
import os
import re
import uuid
from pathlib import Path

NATIVE_ROOT = Path(__file__).resolve().parents[1] / "native"
INCLUDE_DIR = NATIVE_ROOT / "include"
FFI_SOURCE = NATIVE_ROOT / "ffi" / "jnp_ffi.cpp"

_QUOTED_INCLUDE = re.compile(r'^\s*#\s*include[ \t]+"([^"\n]+)"', re.MULTILINE)


def cache_dir() -> Path:
    configured = os.environ.get("JNP_BOUNDS_CACHE_DIR")
    path = Path(configured or f"/tmp/jnp_bounds_cache_{os.getuid()}").resolve()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def collect_header_closure(
    source: str, include_dirs: tuple[Path, ...]
) -> tuple[tuple[str, bytes], ...]:
    """Collect quoted headers using the compiler's ordered include roots."""
    headers: dict[str, bytes] = {}

    def visit(text: str) -> None:
        for name in _QUOTED_INCLUDE.findall(text):
            if name in headers:
                continue
            for directory in include_dirs:
                path = directory / name
                if path.is_file():
                    data = path.read_bytes()
                    headers[name] = data
                    visit(data.decode())
                    break
            else:
                raise FileNotFoundError(f'Could not resolve quoted include "{name}"')

    visit(source)
    return tuple(sorted(headers.items()))


def artifact_key(
    source: str,
    *,
    target: str,
    compiler_id: str,
    flags: tuple[str, ...],
    abi_version: int = 1,
    include_dirs: tuple[Path, ...] = (INCLUDE_DIR,),
) -> str:
    """Hash length-prefixed fields to distinguish sources, flags, and headers."""
    digest = hashlib.sha256()

    def add(data: bytes) -> None:
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    for value in (str(abi_version), target, compiler_id, str(len(flags)), *flags, source):
        add(value.encode())
    for name, data in collect_header_closure(source, include_dirs):
        add(name.encode())
        add(data)
    return digest.hexdigest()[:32]


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as file:
            file.write(data)
            file.flush()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
