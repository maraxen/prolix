#!/usr/bin/env python3
"""Stdlib-only builder for the optional Prolix CUDA XLA FFI shared library.

Avoids ``setuptools`` so it can build cleanly inside Engaging's lock-keyed
runtime virtualenv, locating ``nvcc``, CUDA headers, and ``jax.ffi.include_dir()``
automatically and verifying clean ``dlopen`` without ambient ``LD_LIBRARY_PATH``.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


def _find_pkg_subdirs(pkg_name: str, rel_subpath: str) -> list[Path]:
    """Locate subdirectories inside PEP 420 or regular Python packages."""
    try:
        spec = importlib.util.find_spec(pkg_name)
    except ModuleNotFoundError:
        return []
    if spec is None:
        return []
    roots: list[str] = []
    if spec.submodule_search_locations:
        roots.extend(spec.submodule_search_locations)
    elif spec.origin:
        roots.append(str(Path(spec.origin).parent))
    hits: list[Path] = []
    for root in roots:
        cand = Path(root) / rel_subpath
        if cand.exists():
            hits.append(cand)
    return hits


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
    for bin_dir in _find_pkg_subdirs("nvidia.cuda_nvcc", "bin"):
        cand = bin_dir / "nvcc"
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def detect_nvcc_version(nvcc: str) -> tuple[int, int]:
    """Parse ``(major, minor)`` from ``nvcc --version`` output."""
    try:
        out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT)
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
    return supported or ["80"]


def find_cuda_include_and_lib_dirs(nvcc: str) -> tuple[list[Path], list[Path]]:
    """Find CUDA runtime headers and libraries across CUDA_HOME and nvidia wheels."""
    inc_dirs: list[Path] = []
    lib_dirs: list[Path] = []
    nvcc_root = Path(nvcc).resolve().parent.parent
    for root in [
        *(Path(os.environ[v]) for v in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(v, "").strip()),
        nvcc_root,
    ]:
        if (root / "include" / "cuda_runtime.h").is_file():
            inc_dirs.append(root / "include")
        for lib_sub in ("lib64", "lib"):
            if (root / lib_sub).is_dir():
                lib_dirs.append(root / lib_sub)

    for pkg in ("nvidia.cuda_runtime", "nvidia.cuda_cudart", "nvidia.cuda_nvcc"):
        for inc_dir in _find_pkg_subdirs(pkg, "include"):
            if inc_dir not in inc_dirs:
                inc_dirs.append(inc_dir)
        for lib_dir in _find_pkg_subdirs(pkg, "lib"):
            if lib_dir not in lib_dirs:
                lib_dirs.append(lib_dir)
    return inc_dirs, lib_dirs


def find_libstdcxx_dir(nvcc: str) -> str | None:
    """Locate host ``g++``'s ``libstdc++.so.6`` parent directory for rpath fallback."""
    candidates: list[str] = []
    for compiler in (os.environ.get("CXX", "").strip(), shutil.which("g++")):
        if compiler:
            candidates.append(compiler)
    nvcc_bin_gxx = Path(nvcc).resolve().parent / "g++"
    if nvcc_bin_gxx.is_file():
        candidates.append(str(nvcc_bin_gxx))
    for cxx in candidates:
        try:
            out = subprocess.check_output([cxx, "-print-file-name=libstdc++.so.6"], text=True).strip()
        except (OSError, subprocess.SubprocessError):
            continue
        cand_path = Path(out)
        if cand_path.is_file():
            return str(cand_path.resolve().parent)
    return None


def verify_stripped_env_dlopen(so_path: Path) -> str | None:
    """Verify ``ctypes.CDLL`` + symbol lookup in a minimal stripped-env subprocess."""
    probe_code = (
        "import ctypes, sys; "
        "lib = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_LOCAL); "
        "syms = ('ProlixWarpNonbondedFwdF32', 'ProlixSpmeFusedInstantiateF32', 'ProlixSpmeFusedExecuteF32'); "
        "[getattr(lib, s) for s in syms]"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(so_path)],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return None
    return (proc.stderr or proc.stdout).strip() or f"dlopen exited {proc.returncode}"


def build_link_profiles(libstdcxx_dir: str | None, cuda_libs: list[Path]) -> list[tuple[str, list[str]]]:
    """Return ordered link-flag profiles prioritizing static ``libstdc++`` & ``cudart``."""
    profiles: list[tuple[str, list[str]]] = [
        (
            "static-libstdc++ + cudart static",
            ["-Xcompiler", "-static-libstdc++", "-Xcompiler", "-static-libgcc", "-cudart", "static"],
        )
    ]
    if libstdcxx_dir:
        profiles.append(
            (
                f"rpath({libstdcxx_dir}) + cudart static",
                ["-Xlinker", f"-rpath,{libstdcxx_dir}", "-cudart", "static"],
            )
        )
    profiles.append(
        (
            "static-libstdc++ + cudart shared",
            ["-Xcompiler", "-static-libstdc++", "-Xcompiler", "-static-libgcc", "-cudart", "shared"],
        )
    )
    rpath_dirs = ([libstdcxx_dir] if libstdcxx_dir else []) + [str(d) for d in cuda_libs]
    if rpath_dirs:
        profiles.append(
            (
                "rpath(libstdc++/cuda) + cudart shared",
                [*(f"-Xlinker" if i % 2 == 0 else f"-rpath,{rpath_dirs[i // 2]}" for i in range(len(rpath_dirs) * 2)), "-cudart", "shared"],
            )
        )
    return profiles


def build_ffi_cuda() -> Path:
    """Compile ``warp_nonbonded.cu`` and ``spme_cuda.cu`` into ``_prolix_ffi_cuda<EXT_SUFFIX>``."""
    import jax.ffi

    repo_root = Path(__file__).resolve().parent.parent
    ffi_dir = repo_root / "src" / "prolix" / "ffi"
    src_cus = [ffi_dir / "warp_nonbonded.cu", ffi_dir / "spme_cuda.cu"]
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = ffi_dir / f"_prolix_ffi_cuda{ext_suffix}"

    nvcc = find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found in CUDA_HOME/CUDA_PATH, PATH, or nvidia.cuda_nvcc")

    jax_inc = Path(jax.ffi.include_dir())
    if not (jax_inc / "xla" / "ffi" / "api" / "ffi.h").is_file():
        raise RuntimeError(f"xla/ffi/api/ffi.h missing under {jax_inc}")

    nvcc_ver = detect_nvcc_version(nvcc)
    archs = filter_cuda_archs(nvcc_ver)
    gencodes = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in archs]
    ptx_arch = "90" if "90" in archs else archs[-1]
    gencodes.append(f"-gencode=arch=compute_{ptx_arch},code=compute_{ptx_arch}")

    cuda_incs, cuda_libs = find_cuda_include_and_lib_dirs(nvcc)
    inc_flags = [f"-I{jax_inc}", *(f"-I{d}" for d in cuda_incs)]
    lib_flags = [f"-L{d}" for d in cuda_libs]
    libstdcxx_dir = find_libstdcxx_dir(nvcc)

    out_so.parent.mkdir(parents=True, exist_ok=True)
    base_cmd = [
        nvcc,
        "-shared",
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "--ptxas-options=-v",
        "-Xcompiler",
        "-fPIC",
        *inc_flags,
        *gencodes,
        *(str(src) for src in src_cus),
        *lib_flags,
        "-ldl",
        "-o",
        str(out_so),
    ]
    print(f"Building {out_so.name} with nvcc {nvcc_ver[0]}.{nvcc_ver[1]} archs={archs}")
    errors: list[str] = []
    for label, rt_flags in build_link_profiles(libstdcxx_dir, cuda_libs):
        proc = subprocess.run([*base_cmd, *rt_flags], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout).strip()
            errors.append(f"[{label}] compile exit {proc.returncode}: {err_msg}")
            continue
        dl_err = verify_stripped_env_dlopen(out_so)
        if dl_err is not None:
            errors.append(f"[{label}] stripped-env dlopen failed: {dl_err}")
            continue
        if proc.stdout:
            print(proc.stdout.rstrip())
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr)
        print(f"Built & dlopen-verified ({label}): {out_so} ({out_so.stat().st_size} bytes)")
        return out_so
    raise RuntimeError("nvcc/dlopen failed across all link profiles:\n" + "\n".join(errors))


if __name__ == "__main__":
    build_ffi_cuda()
