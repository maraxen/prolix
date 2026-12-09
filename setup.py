"""Optional CUDA XLA FFI extension build for prolix (skips cleanly without nvcc/CUDA)."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def find_nvcc() -> str | None:
    """Locate ``nvcc`` via CUDA_HOME/CUDA_PATH, PATH, or ``nvidia.cuda_nvcc``."""
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        cuda_root = os.environ.get(env_var, "").strip()
        if cuda_root:
            cand = Path(cuda_root) / "bin" / "nvcc"
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)

    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        return which_nvcc

    try:
        spec = importlib.util.find_spec("nvidia.cuda_nvcc")
    except ModuleNotFoundError:
        spec = None
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            cand = Path(loc) / "bin" / "nvcc"
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def detect_nvcc_version(nvcc: str) -> tuple[int, int]:
    """Parse ``(major, minor)`` from ``nvcc --version`` output."""
    try:
        out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return (12, 0)
    match = re.search(r"release\s+(\d+)\.(\d+)", out)
    if match:
        return (int(match.group(1)), int(match.group(2)))
    return (12, 0)


def filter_cuda_archs(nvcc_ver: tuple[int, int]) -> list[str]:
    """Filter target SM architectures by detected ``nvcc`` version."""
    raw = os.environ.get("PROLIX_CUDA_ARCHS", "80;89;90;100;120").strip()
    requested = [tok.strip() for tok in re.split(r"[;,\s]+", raw) if tok.strip()]
    supported: list[str] = []
    for arch in requested:
        try:
            num = int(re.sub(r"\D+$", "", arch))
        except ValueError:
            continue
        if num >= 100 and nvcc_ver < (12, 8):
            continue
        if num >= 90 and nvcc_ver < (12, 0):
            continue
        if num >= 89 and nvcc_ver < (11, 8):
            continue
        supported.append(arch)
    if not supported:
        supported = ["80"]
    return supported


def find_jax_ffi_include_dir() -> str | None:
    """Return ``jax.ffi.include_dir()`` if ``xla/ffi/api/ffi.h`` is present."""
    try:
        import jax.ffi

        inc_dir = Path(jax.ffi.include_dir())
        if (inc_dir / "xla" / "ffi" / "api" / "ffi.h").is_file():
            return str(inc_dir)
    except (ImportError, OSError, RuntimeError):
        return None
    return None


def cuda_build_requested() -> bool:
    """Return False when CUDA extension building is disabled or unsupported on this host."""
    if os.environ.get("PROLIX_BUILD_CUDA", "").strip() == "0":
        return False
    if sys.platform != "linux":
        return False
    return find_nvcc() is not None and find_jax_ffi_include_dir() is not None


class OptionalCudaBuildExt(build_ext):
    """Build ``.cu`` extensions with ``nvcc`` when available; no-op skip otherwise."""

    def build_extensions(self) -> None:
        """Build CUDA extensions with ``nvcc`` when available, skipping otherwise."""
        if not self.extensions:
            return
        if os.environ.get("PROLIX_BUILD_CUDA", "").strip() == "0" or sys.platform != "linux":
            return
        nvcc = find_nvcc()
        inc_dir = find_jax_ffi_include_dir()
        if nvcc is None or inc_dir is None:
            return

        nvcc_ver = detect_nvcc_version(nvcc)
        archs = filter_cuda_archs(nvcc_ver)
        gencodes: list[str] = []
        for arch in archs:
            gencodes.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
        ptx_arch = "90" if "90" in archs else archs[-1]
        gencodes.append(f"-gencode=arch=compute_{ptx_arch},code=compute_{ptx_arch}")

        libstdcxx_dir: str | None = None
        for cxx in (os.environ.get("CXX", "").strip(), shutil.which("g++")):
            if cxx:
                try:
                    out = subprocess.check_output(  # noqa: S603
                        [cxx, "-print-file-name=libstdc++.so.6"], text=True
                    ).strip()
                    if Path(out).is_file():
                        libstdcxx_dir = str(Path(out).resolve().parent)
                        break
                except (OSError, subprocess.SubprocessError):
                    pass

        for ext in self.extensions:
            out_path = Path(self.get_ext_fullpath(ext.name))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            base_cmd = [
                nvcc,
                "-shared",
                "-std=c++17",
                "-O3",
                "--use_fast_math",
                "--ptxas-options=-v",
                "-Xcompiler",
                "-fPIC",
                f"-I{inc_dir}",
                *gencodes,
                *[str(src) for src in ext.sources],
                "-ldl",
                "-o",
                str(out_path),
            ]
            profiles: list[list[str]] = [
                ["-Xcompiler", "-static-libstdc++", "-Xcompiler", "-static-libgcc", "-cudart", "static"],
            ]
            if libstdcxx_dir:
                profiles.append(["-Xlinker", f"-rpath,{libstdcxx_dir}", "-cudart", "static"])
            profiles.append(
                ["-Xcompiler", "-static-libstdc++", "-Xcompiler", "-static-libgcc", "-cudart", "shared"]
            )
            if libstdcxx_dir:
                profiles.append(["-Xlinker", f"-rpath,{libstdcxx_dir}", "-cudart", "shared"])
            last_exc: Exception | None = None
            for rt_flags in profiles:
                try:
                    subprocess.run([*base_cmd, *rt_flags], check=True)  # noqa: S603
                    last_exc = None
                    break
                except subprocess.CalledProcessError as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc


_EXT_MODULES: list[Extension] = []
if cuda_build_requested():
    _EXT_MODULES.append(
        Extension(
            "prolix.ffi._prolix_ffi_cuda",
            sources=["src/prolix/ffi/warp_nonbonded.cu", "src/prolix/ffi/spme_cuda.cu"],
        )
    )

setup(
    ext_modules=_EXT_MODULES,
    cmdclass={"build_ext": OptionalCudaBuildExt},
)
