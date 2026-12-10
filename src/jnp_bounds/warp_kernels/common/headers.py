"""Package-local includes for Warp's CPU and CUDA translation units."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import warp as wp


@dataclass(frozen=True)
class NativeHeaders:
    """Entry headers and their additional transitive files, resolved before caching."""

    include_dirs: tuple[Path, ...]
    headers: tuple[str, ...]
    dependencies: tuple[Path, ...] = ()

    def __post_init__(self):
        directories = tuple(dict.fromkeys(Path(p).resolve(strict=True) for p in self.include_dirs))
        if not all(directory.is_dir() for directory in directories):
            raise ValueError(f"Expected include directories, got {directories}")
        entries = []
        for header in self.headers:
            path = next((d / header for d in directories if (d / header).is_file()), None)
            if path is None or any(c in str(path) for c in '"\r\n'):
                raise ValueError(f"Invalid native header {header!r}")
            entries.append(str(path.resolve()))
        object.__setattr__(self, "include_dirs", directories)
        object.__setattr__(self, "headers", tuple(dict.fromkeys(entries)))
        dependencies = tuple(dict.fromkeys(Path(p).resolve(strict=True) for p in self.dependencies))
        if not all(path.is_file() for path in dependencies):
            raise ValueError(f"Expected native dependency files, got {dependencies}")
        object.__setattr__(self, "dependencies", dependencies)

    def merged(self, *others):
        groups = [self, *(group for group in others if group is not None)]
        return NativeHeaders(
            tuple(d for group in groups for d in group.include_dirs),
            tuple(h for group in groups for h in group.headers),
            tuple(p for group in groups for p in group.dependencies),
        )

    def to_build_options(self) -> wp.ModuleBuildOptions:
        preamble = []
        for path in self.headers:
            guard = "JNP_NATIVE_" + sha256(path.encode()).hexdigest().upper()
            preamble.append(f'#ifndef {guard}\n#define {guard}\n#include "{path}"\n#endif\n')
        includes = "".join(preamble)
        return wp.ModuleBuildOptions(
            extra_cpu_include_dirs=self.include_dirs, extra_cuda_include_dirs=self.include_dirs,
            extra_cpu_preamble=includes, extra_cuda_preamble=includes,
            extra_build_dependencies=(*self.headers, *self.dependencies),
        )


def package_headers(*headers: str, dependencies: tuple[str, ...] = ()) -> NativeHeaders:
    root = Path(__file__).resolve().parents[1]
    return NativeHeaders((root,), headers, tuple(root / name for name in dependencies))
