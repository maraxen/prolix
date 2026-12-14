#!/usr/bin/env python3
"""Anti-Fallback OpenMM CUDA Platform Sensor, Provenance Recorder, & CUDA MPS Multi-Replica Harness.

Enforces that every OpenMM benchmark invocation runs on genuine OpenMM `CUDA`
(`libOpenMMCUDA.so`) rather than silently falling back to `OpenCL`, `CPU`, or `Reference`.
Also provides a reproducible NVIDIA Multi-Process Service (`CUDA MPS`) multi-replica
benchmark runner (`B = 1, 2, 4, 8, 16, 32` concurrent OpenMM CUDA worker processes
synchronized via `multiprocessing.Barrier` after JIT/PME compilation).
"""

from __future__ import annotations

import argparse
import ctypes.util
import json
import math
import multiprocessing as mp
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def find_lib_openmm_cuda_path() -> str | None:
    """Locate `libOpenMMCUDA.so` via `/proc/self/maps`, OpenMM plugin dirs, site-packages, and LD_LIBRARY_PATH."""
    try:
        import openmm as mm

        # 1. Check /proc/self/maps first (proves libOpenMMCUDA.so is mapped in process memory)
        maps_path = Path("/proc/self/maps")
        if maps_path.exists():
            for line in maps_path.read_text(errors="ignore").splitlines():
                if "libOpenMMCUDA" in line:
                    parts = line.split()
                    if len(parts) >= 6 and parts[-1].startswith("/"):
                        return parts[-1]

        candidates: list[Path] = []
        env_plug = os.environ.get("OPENMM_PLUGIN_DIR", "").strip()
        if env_plug:
            for p in env_plug.split(":"):
                if p.strip():
                    candidates.append(Path(p.strip()))
        default_dir = mm.Platform.getDefaultPluginsDirectory()
        if default_dir:
            candidates.append(Path(default_dir))
        mm_file = getattr(mm, "__file__", None)
        if mm_file:
            mm_root = Path(mm_file).resolve().parent
            site_pkgs = mm_root.parent
            candidates.extend(
                [
                    mm_root / "lib" / "plugins",
                    mm_root / "plugins",
                    site_pkgs / "openmm.libs",
                    site_pkgs.parent / "lib" / "plugins",
                    Path(sys.prefix) / "lib" / "plugins",
                ]
            )
            for pkg_dir in site_pkgs.glob("*openmm*"):
                if pkg_dir.is_dir():
                    candidates.append(pkg_dir)
                    candidates.append(pkg_dir / "lib")
                    candidates.append(pkg_dir / "lib" / "plugins")
                    candidates.append(pkg_dir / "plugins")
        for ld_dir in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
            if ld_dir.strip():
                candidates.append(Path(ld_dir.strip()))
                candidates.append(Path(ld_dir.strip()) / "plugins")

        for d in candidates:
            if not d.is_dir():
                continue
            direct = d / "libOpenMMCUDA.so"
            if direct.exists():
                return str(direct.resolve())
            for match in d.rglob("libOpenMMCUDA*.so*"):
                if match.is_file():
                    return str(match.resolve())
    except Exception:
        pass
    found = ctypes.util.find_library("OpenMMCUDA")
    return found


def is_cuda_mps_active() -> bool:
    """Return True if an `nvidia-cuda-mps-control` or `nvidia-cuda-mps-server` process is active."""
    pipe_dir = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps")
    if os.path.exists(os.path.join(pipe_dir, "control")):
        return True
    try:
        out = subprocess.run(
            ["pgrep", "-f", "nvidia-cuda-mps"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return out.returncode == 0 and bool(out.stdout.strip())
    except Exception:
        return False


def get_openmm_platform_inventory() -> dict[str, Any]:
    """Return registered OpenMM platforms, plugin load failures, and `libOpenMMCUDA.so` path."""
    try:
        import openmm as mm
    except ImportError as exc:
        return {
            "openmm_version": None,
            "python_executable": sys.executable,
            "default_plugin_dir": None,
            "env_plugin_dir": os.environ.get("OPENMM_PLUGIN_DIR") or None,
            "platforms": [],
            "has_cuda_platform": False,
            "lib_openmm_cuda_path": None,
            "plugin_load_failures": [f"ImportError: {exc}"],
            "mps_active": is_cuda_mps_active(),
        }

    plugin_dir = mm.Platform.getDefaultPluginsDirectory()
    if plugin_dir and os.path.isdir(plugin_dir):
        try:
            mm.Platform.loadPluginsFromDirectory(plugin_dir)
        except Exception:
            pass
    env_plug = os.environ.get("OPENMM_PLUGIN_DIR", "").strip()
    if env_plug and os.path.isdir(env_plug):
        try:
            mm.Platform.loadPluginsFromDirectory(env_plug)
        except Exception:
            pass

    platforms = [
        mm.Platform.getPlatform(i).getName()
        for i in range(mm.Platform.getNumPlatforms())
    ]
    failures = list(mm.Platform.getPluginLoadFailures())
    lib_cuda = find_lib_openmm_cuda_path()
    return {
        "openmm_version": getattr(mm, "__version__", "unknown"),
        "python_executable": sys.executable,
        "default_plugin_dir": plugin_dir,
        "env_plugin_dir": env_plug or None,
        "platforms": platforms,
        "has_cuda_platform": "CUDA" in platforms,
        "lib_openmm_cuda_path": lib_cuda,
        "plugin_load_failures": failures,
        "mps_active": is_cuda_mps_active(),
    }


def ensure_openmm_cuda_installed(
    python_exe: str | None = None,
    auto_repair: bool = True,
) -> dict[str, Any]:
    """Verify `'CUDA'` is in OpenMM platforms; optionally install `OpenMM-CUDA-12` via `uv pip`."""
    inv = get_openmm_platform_inventory()
    if inv["has_cuda_platform"] and inv["lib_openmm_cuda_path"] is not None:
        return {"repaired": False, **inv}
    if not auto_repair:
        return {"repaired": False, **inv}

    py = python_exe or sys.executable
    uv_bin = shutil.which("uv")
    ver = inv.get("openmm_version")
    cuda_pkg = f"OpenMM-CUDA-12=={ver}" if ver and ver != "unknown" else "OpenMM-CUDA-12"
    cmds: list[list[str]] = []
    if uv_bin:
        cmds.append([uv_bin, "pip", "install", "--python", py, cuda_pkg])
        cmds.append([uv_bin, "pip", "install", "--python", py, "--upgrade", "openmm[cuda12]"])
    cmds.append([py, "-m", "pip", "install", cuda_pkg])

    repair_logs: list[str] = []
    for cmd in cmds:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            repair_logs.append(
                f"$ {' '.join(cmd)} -> rc={proc.returncode}\n{proc.stdout[-400:]}\n{proc.stderr[-400:]}"
            )
            if proc.returncode == 0:
                break
        except Exception as exc:
            repair_logs.append(f"$ {' '.join(cmd)} -> exc={exc}")

    # Re-query in a fresh subprocess so newly installed shared libraries are loaded cleanly
    check_code = (
        "import json; from scripts.benchmarks.openmm_cuda_guard import get_openmm_platform_inventory; "
        "print(json.dumps(get_openmm_platform_inventory()))"
    )
    try:
        sub = subprocess.run(
            [py, "-c", check_code],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if sub.returncode == 0 and sub.stdout.strip():
            inv_after = json.loads(sub.stdout.strip().splitlines()[-1])
            return {"repaired": True, "repair_logs": repair_logs, **inv_after}
    except Exception:
        pass
    inv_after = get_openmm_platform_inventory()
    return {"repaired": True, "repair_logs": repair_logs, **inv_after}


_CACHED_NVIDIA_DRIVER_VERSION: str | None = None
_CACHED_CUDA_COMPILER_PATH: str | None = None


def _get_fallback_cuda_driver_version() -> str:
    global _CACHED_NVIDIA_DRIVER_VERSION
    if _CACHED_NVIDIA_DRIVER_VERSION is not None:
        return _CACHED_NVIDIA_DRIVER_VERSION
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            _CACHED_NVIDIA_DRIVER_VERSION = proc.stdout.strip().splitlines()[0].strip()
            return _CACHED_NVIDIA_DRIVER_VERSION
    except Exception:
        pass
    _CACHED_NVIDIA_DRIVER_VERSION = "unknown-driver"
    return _CACHED_NVIDIA_DRIVER_VERSION


def _get_fallback_cuda_compiler() -> str:
    global _CACHED_CUDA_COMPILER_PATH
    if _CACHED_CUDA_COMPILER_PATH is not None:
        return _CACHED_CUDA_COMPILER_PATH
    env_comp = os.environ.get("OPENMM_CUDA_COMPILER")
    if env_comp:
        _CACHED_CUDA_COMPILER_PATH = env_comp
        return _CACHED_CUDA_COMPILER_PATH
    nvcc_p = shutil.which("nvcc")
    _CACHED_CUDA_COMPILER_PATH = nvcc_p if nvcc_p else "openmm-nvrtc-builtin"
    return _CACHED_CUDA_COMPILER_PATH


def extract_openmm_context_provenance(ctx: Any) -> dict[str, Any]:
    """Extract hardware, compiler, driver, and library provenance from a live OpenMM `Context`."""
    plat = ctx.getPlatform()
    plat_name = plat.getName()
    prop_names = set(plat.getPropertyNames())

    def _prop(keys: tuple[str, ...]) -> str | None:
        for k in keys:
            if k in prop_names:
                try:
                    val = plat.getPropertyValue(ctx, k)
                    if val is not None and str(val) != "":
                        return str(val)
                except Exception:
                    pass
        return None

    cuda_compiler = _prop(("Compiler", "CudaCompiler"))
    cuda_driver = _prop(("CudaDriverVersion", "DriverVersion"))
    if plat_name == "CUDA":
        if not cuda_compiler:
            cuda_compiler = _get_fallback_cuda_compiler()
        if not cuda_driver:
            cuda_driver = _get_fallback_cuda_driver_version()

    return {
        "platform_name": plat_name,
        "device_name": _prop(("DeviceName", "OpenCLDeviceName")),
        "device_index": _prop(("DeviceIndex", "OpenCLDeviceIndex")),
        "precision": _prop(("Precision", "CudaPrecision", "OpenCLPrecision")),
        "cuda_Compiler": cuda_compiler,
        "CudaDriverVersion": cuda_driver,
        "lib_openmm_cuda_path": find_lib_openmm_cuda_path(),
        "mps_active": is_cuda_mps_active(),
        "cuda_mps_pipe_directory": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
        "plugin_load_failures": list(__import__("openmm").Platform.getPluginLoadFailures()),
    }


def verify_openmm_cuda_context(
    ctx: Any,
    expected_precision: str = "single",
    *,
    allow_opencl_fallback: bool = False,
    allow_cpu_fallback: bool = False,
) -> dict[str, Any]:
    """Verify an existing OpenMM `Context` (or `Simulation`) is running on `CUDA` with `expected_precision`.

    Raises a hard `RuntimeError` if the context is not on `CUDA` (unless explicitly allowed)
    or if the precision property does not match `expected_precision`.
    """
    if hasattr(ctx, "context"):
        ctx = ctx.context
    prov = extract_openmm_context_provenance(ctx)
    plat_name = prov["platform_name"]

    if plat_name != "CUDA":
        if plat_name == "OpenCL" and allow_opencl_fallback:
            return prov
        if plat_name in ("CPU", "Reference") and allow_cpu_fallback:
            return prov
        raise RuntimeError(
            f"OpenMM Anti-Fallback Sensor tripped: expected platform 'CUDA', but context initialized on "
            f"'{plat_name}'. Provenance={json.dumps(prov, default=str)}. "
            f"Pass --allow-opencl-fallback (or allow_opencl_fallback=True) only for explicit non-CUDA debugging."
        )

    actual_prec = (prov.get("precision") or "").strip().lower()
    exp_prec = expected_precision.strip().lower()
    if actual_prec != exp_prec:
        raise RuntimeError(
            f"OpenMM Anti-Fallback Sensor tripped: expected CUDA Precision='{exp_prec}', "
            f"got '{actual_prec}'. Provenance={json.dumps(prov, default=str)}"
        )

    if prov.get("lib_openmm_cuda_path") is None:
        raise RuntimeError(
            f"OpenMM Anti-Fallback Sensor tripped: platform reported 'CUDA' but `libOpenMMCUDA.so` "
            f"could not be resolved on disk. Provenance={json.dumps(prov, default=str)}"
        )
    return prov


def require_openmm_cuda_context(
    system: Any,
    integrator: Any,
    expected_precision: str = "single",
    *,
    allow_opencl_fallback: bool = False,
    allow_cpu_fallback: bool = False,
    device_index: int | str | None = None,
    extra_properties: dict[str, str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Create an `openmm.Context` guaranteed to run on `CUDA` with `expected_precision` and return `(ctx, provenance)`."""
    import openmm as mm

    inv = get_openmm_platform_inventory()
    target_platform_name = "CUDA"
    if not inv["has_cuda_platform"]:
        if allow_opencl_fallback and "OpenCL" in inv["platforms"]:
            target_platform_name = "OpenCL"
        elif allow_cpu_fallback and "CPU" in inv["platforms"]:
            target_platform_name = "CPU"
        elif allow_cpu_fallback and "Reference" in inv["platforms"]:
            target_platform_name = "Reference"
        else:
            raise RuntimeError(
                f"OpenMM Anti-Fallback Sensor tripped: 'CUDA' platform is not registered in OpenMM! "
                f"Registered platforms={inv['platforms']}, lib_openmm_cuda_path={inv['lib_openmm_cuda_path']}, "
                f"plugin_load_failures={inv['plugin_load_failures']}, python={inv['python_executable']}. "
                f"Install `openmm[cuda12]` (`OpenMM-CUDA-12`) or pass `--allow-opencl-fallback`."
            )

    platform = mm.Platform.getPlatformByName(target_platform_name)
    props: dict[str, str] = {}
    if target_platform_name in ("CUDA", "OpenCL"):
        props["Precision"] = expected_precision.strip().lower()
        if device_index is not None:
            props["DeviceIndex"] = str(device_index)
    if extra_properties:
        props.update(extra_properties)

    ctx = mm.Context(system, integrator, platform, props) if props else mm.Context(system, integrator, platform)
    prov = verify_openmm_cuda_context(
        ctx,
        expected_precision=expected_precision,
        allow_opencl_fallback=allow_opencl_fallback,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    return ctx, prov


def query_gpu_compute_apps_memory_mb(pids: list[int] | None = None) -> dict[str, Any]:
    """Query `nvidia-smi --query-compute-apps=pid,used_memory` and sum GPU memory across target PIDs."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return {"total_used_memory_mb": 0.0, "per_pid_mb": {}}
        per_pid: dict[int, float] = {}
        pid_filter = set(pids) if pids is not None else None
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                pid_i = int(parts[0])
                mem_f = float(parts[1])
            except ValueError:
                continue
            if pid_filter is None or pid_i in pid_filter:
                per_pid[pid_i] = per_pid.get(pid_i, 0.0) + mem_f
        return {
            "total_used_memory_mb": float(sum(per_pid.values())),
            "per_pid_mb": {str(k): float(v) for k, v in per_pid.items()},
        }
    except Exception:
        return {"total_used_memory_mb": 0.0, "per_pid_mb": {}}


class CudaMpsServerContext:
    """Context manager that starts an isolated `nvidia-cuda-mps-control -d` daemon if not already running."""

    def __init__(self, job_tag: str | None = None, enabled: bool = True):
        self.enabled = bool(enabled)
        tag = job_tag or os.environ.get("SLURM_JOB_ID") or str(os.getpid())
        self.base_dir = Path(tempfile.gettempdir()) / f"mps_{tag}_{os.getpid()}"
        self.pipe_dir = self.base_dir / "pipe"
        self.log_dir = self.base_dir / "log"
        self.started_by_us = False
        self.prev_pipe_env: str | None = None
        self.prev_log_env: str | None = None

    def __enter__(self) -> dict[str, Any]:
        if not self.enabled or os.environ.get("PROLIX_DISABLE_MPS_DAEMON") == "1":
            return {"mps_active": is_cuda_mps_active(), "started_by_harness": False}
        if is_cuda_mps_active():
            return {
                "mps_active": True,
                "started_by_harness": False,
                "pipe_dir": os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps"),
                "log_dir": os.environ.get("CUDA_MPS_LOG_DIRECTORY", "/var/log/nvidia-mps"),
            }
        mps_bin = shutil.which("nvidia-cuda-mps-control")
        if not mps_bin:
            return {
                "mps_active": False,
                "started_by_harness": False,
                "error": "nvidia-cuda-mps-control binary not found in PATH",
            }
        self.pipe_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.prev_pipe_env = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
        self.prev_log_env = os.environ.get("CUDA_MPS_LOG_DIRECTORY")
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = str(self.pipe_dir)
        os.environ["CUDA_MPS_LOG_DIRECTORY"] = str(self.log_dir)
        try:
            proc = subprocess.run(
                [mps_bin, "-d"],
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.started_by_us = proc.returncode == 0
            time.sleep(0.1)
            if self.started_by_us:
                # Probe whether nvidia-cuda-mps-server can attach to the GPU within 6s
                # (can fail/hang if parent already holds a non-MPS context or on MIG slices).
                probe = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--check"],
                    env=os.environ.copy(),
                    capture_output=True,
                    text=True,
                    timeout=6,
                    check=False,
                )
                if probe.returncode != 0 or '"live_cuda_context_verified": true' not in probe.stdout:
                    self.__exit__(None, None, None)
                    self.started_by_us = False
                    return {
                        "mps_active": False,
                        "started_by_harness": False,
                        "fallback_reason": "mps_server_probe_failed_or_blocked_by_active_context",
                    }
            return {
                "mps_active": is_cuda_mps_active() or self.started_by_us,
                "started_by_harness": self.started_by_us,
                "pipe_dir": str(self.pipe_dir),
                "log_dir": str(self.log_dir),
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
        except Exception as exc:
            return {
                "mps_active": False,
                "started_by_harness": False,
                "error": str(exc),
            }

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.started_by_us:
            mps_bin = shutil.which("nvidia-cuda-mps-control")
            if mps_bin:
                try:
                    subprocess.run(
                        [mps_bin],
                        input="quit\n",
                        env=os.environ.copy(),
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                except Exception:
                    pass
        if self.prev_pipe_env is not None:
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = self.prev_pipe_env
        elif self.started_by_us:
            os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
        if self.prev_log_env is not None:
            os.environ["CUDA_MPS_LOG_DIRECTORY"] = self.prev_log_env
        elif self.started_by_us:
            os.environ.pop("CUDA_MPS_LOG_DIRECTORY", None)
        shutil.rmtree(self.base_dir, ignore_errors=True)


def _mps_openmm_worker(
    rank: int,
    system_xml_list: list[str],
    positions_nm_list: list[np.ndarray],
    precision: str,
    dt_fs: float,
    gamma_ps: float,
    temp_k: float,
    n_warmup: int,
    n_steps: int,
    n_trials: int,
    ready_timeout_s: float,
    allow_opencl_fallback: bool,
    allow_cpu_fallback: bool,
    ready_barrier: Any,
    start_barrier: Any,
    done_barrier: Any,
    out_queue: Any,
) -> None:
    """Worker process for concurrent OpenMM CUDA + MPS benchmarking."""
    try:
        import openmm as mm
        from openmm import unit

        sys_xml = system_xml_list[rank % len(system_xml_list)]
        pos_nm = positions_nm_list[rank % len(positions_nm_list)]
        system = mm.XmlSerializer.deserialize(sys_xml)
        integrator = mm.LangevinMiddleIntegrator(
            temp_k * unit.kelvin,
            gamma_ps / unit.picosecond,
            (dt_fs * 1e-3) * unit.picoseconds,
        )
        integrator.setRandomNumberSeed(1000 + rank)
        ctx, prov = require_openmm_cuda_context(
            system,
            integrator,
            expected_precision=precision,
            allow_opencl_fallback=allow_opencl_fallback,
            allow_cpu_fallback=allow_cpu_fallback,
        )
        ctx.setPositions(pos_nm * unit.nanometer)
        ctx.setVelocitiesToTemperature(temp_k * unit.kelvin, 2000 + rank)
        # Warmup & JIT / PME plan compilation BEFORE barrier synchronization;
        # flush GPU work via lightweight position read (no extra energy reduction).
        integrator.step(int(n_warmup))
        _ = ctx.getState(getPositions=True)

        step_timeout_s = max(60.0, float(ready_timeout_s))
        ready_barrier.wait(timeout=float(ready_timeout_s))
        elapsed_trials: list[float] = []
        for _ in range(max(1, int(n_trials))):
            start_barrier.wait(timeout=step_timeout_s)
            t0 = time.perf_counter()
            integrator.step(int(n_steps))
            # Lightweight device sync matching B=1 benchmark (no getEnergy=True reduction).
            _ = ctx.getState(getPositions=True)
            elapsed_trials.append(float(time.perf_counter() - t0))
            done_barrier.wait(timeout=step_timeout_s)

        del ctx, integrator
        out_queue.put(
            {
                "rank": rank,
                "pid": os.getpid(),
                "ok": True,
                "elapsed_s": float(statistics.median(elapsed_trials)),
                "elapsed_s_trials": elapsed_trials,
                "provenance": prov,
            }
        )
    except Exception as exc:
        try:
            ready_barrier.abort()
        except Exception:
            pass
        try:
            start_barrier.abort()
        except Exception:
            pass
        try:
            done_barrier.abort()
        except Exception:
            pass
        out_queue.put(
            {
                "rank": rank,
                "pid": os.getpid(),
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )


def run_openmm_cuda_mps_replicas(
    system_or_list: Any,
    positions_nm_or_list: Any,
    *,
    replicas_B: int | None = None,
    precision: str = "single",
    dt_fs: float = 2.0,
    gamma_ps: float = 1.0,
    temp_k: float = 300.0,
    n_warmup: int = 50,
    n_steps: int = 500,
    n_trials: int = 1,
    ready_timeout_s: float = 120.0,
    use_mps_daemon: bool = True,
    use_mps: bool | None = None,
    allow_opencl_fallback: bool = False,
    allow_cpu_fallback: bool = False,
) -> dict[str, Any]:
    """Run `B` synchronized concurrent OpenMM `CUDA` worker processes under NVIDIA `CUDA MPS`.

    Accepts either a single `(openmm.System, positions_nm)` (homogeneous `B` replicas)
    or lists `([System_0, ...], [pos_0, ...])` (heterogeneous congeneric or ragged screen).
    """
    import numpy as np
    import openmm as mm
    from openmm import unit

    if use_mps is not None:
        use_mps_daemon = bool(use_mps)
    if replicas_B is not None:
        B = int(replicas_B)
    elif isinstance(system_or_list, (list, tuple)):
        B = len(system_or_list)
    else:
        B = 1
    assert B >= 1, f"replicas_B must be >= 1, got {B}"

    sys_list = system_or_list if isinstance(system_or_list, (list, tuple)) else [system_or_list]
    pos_list_raw = (
        positions_nm_or_list
        if isinstance(positions_nm_or_list, (list, tuple))
        else [positions_nm_or_list]
    )

    xml_list: list[str] = []
    for s in sys_list:
        xml_list.append(s if isinstance(s, str) else mm.XmlSerializer.serialize(s))

    pos_nm_list: list[np.ndarray] = []
    for p in pos_list_raw:
        if hasattr(p, "value_in_unit"):
            pos_nm_list.append(np.asarray(p.value_in_unit(unit.nanometer), dtype=np.float32))
        else:
            pos_nm_list.append(np.asarray(p, dtype=np.float32))

    if os.environ.get("_OPENMM_MPS_COORDINATOR_SUBPROC") != "1":
        import pickle
        with tempfile.TemporaryDirectory(prefix="omm_mps_coord_") as td:
            in_pkl = Path(td) / "task.pkl"
            out_json = Path(td) / "result.json"
            in_pkl.write_bytes(
                pickle.dumps(
                    {
                        "xml_list": xml_list,
                        "pos_nm_list": pos_nm_list,
                        "replicas_B": B,
                        "precision": precision,
                        "dt_fs": float(dt_fs),
                        "gamma_ps": float(gamma_ps),
                        "temp_k": float(temp_k),
                        "n_warmup": int(n_warmup),
                        "n_steps": int(n_steps),
                        "n_trials": max(1, int(n_trials)),
                        "ready_timeout_s": float(ready_timeout_s),
                        "use_mps_daemon": bool(use_mps_daemon),
                        "allow_opencl_fallback": bool(allow_opencl_fallback),
                        "allow_cpu_fallback": bool(allow_cpu_fallback),
                    }
                )
            )
            env_sub = os.environ.copy()
            env_sub["_OPENMM_MPS_COORDINATOR_SUBPROC"] = "1"
            subproc_timeout_s = max(
                180.0,
                float(ready_timeout_s) + max(1, int(n_trials)) * max(60.0, float(ready_timeout_s)) + 60.0,
            )
            proc_c = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--mps-coordinator",
                    str(in_pkl),
                    str(out_json),
                ],
                env=env_sub,
                capture_output=True,
                text=True,
                timeout=subproc_timeout_s,
                check=False,
            )
            if out_json.exists():
                return json.loads(out_json.read_text())
            err_txt = (proc_c.stderr or proc_c.stdout or f"returncode={proc_c.returncode}").strip()
            if not allow_opencl_fallback and not allow_cpu_fallback and "Anti-Fallback Sensor" in err_txt:
                raise RuntimeError(err_txt)
            return {
                "available": False,
                "ok": False,
                "replicas_B": B,
                "precision": precision,
                "error": err_txt[-600:],
            }

    ctx_mp = mp.get_context("spawn")
    with CudaMpsServerContext(enabled=(use_mps_daemon and B > 1)) as mps_info:
        ready_barrier = ctx_mp.Barrier(B + 1)
        start_barrier = ctx_mp.Barrier(B + 1)
        done_barrier = ctx_mp.Barrier(B + 1)
        out_q = ctx_mp.Queue()

        eff_trials = max(1, int(n_trials))
        step_timeout_s = max(60.0, float(ready_timeout_s))
        procs = [
            ctx_mp.Process(
                target=_mps_openmm_worker,
                args=(
                    r,
                    xml_list,
                    pos_nm_list,
                    precision,
                    float(dt_fs),
                    float(gamma_ps),
                    float(temp_k),
                    int(n_warmup),
                    int(n_steps),
                    eff_trials,
                    float(ready_timeout_s),
                    bool(allow_opencl_fallback),
                    bool(allow_cpu_fallback),
                    ready_barrier,
                    start_barrier,
                    done_barrier,
                    out_q,
                ),
            )
            for r in range(B)
        ]
        for p in procs:
            p.start()

        worker_pids = [p.pid for p in procs if p.pid is not None]
        wall_trials_s: list[float] = []
        try:
            ready_barrier.wait(timeout=float(ready_timeout_s))
            mem_snapshot = query_gpu_compute_apps_memory_mb(worker_pids)
            for _ in range(eff_trials):
                start_barrier.wait(timeout=step_timeout_s)
                t0_wall = time.perf_counter()
                done_barrier.wait(timeout=step_timeout_s)
                wall_trials_s.append(float(time.perf_counter() - t0_wall))
        except Exception as bar_exc:
            mem_snapshot = query_gpu_compute_apps_memory_mb(worker_pids)
            for p in procs:
                if p.is_alive():
                    p.terminate()
            return {
                "available": False,
                "ok": False,
                "replicas_B": B,
                "precision": precision,
                "mps_info": mps_info,
                "gpu_memory_mb": mem_snapshot.get("total_used_memory_mb", 0.0),
                "ready_timeout_s": float(ready_timeout_s),
                "error": f"Barrier synchronization failed across B={B} OpenMM MPS workers: {bar_exc}",
            }

        results = []
        for _ in range(B):
            try:
                results.append(out_q.get(timeout=30))
            except Exception:
                break
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()

    failures = [r for r in results if not r.get("ok", False)]
    if failures or len(results) < B:
        err_msg = "; ".join(r.get("error", "unknown error") for r in failures) or "Incomplete worker results"
        if not allow_opencl_fallback and not allow_cpu_fallback and "Anti-Fallback Sensor" in err_msg:
            raise RuntimeError(err_msg)
        return {
            "available": False,
            "ok": False,
            "replicas_B": B,
            "precision": precision,
            "mps_info": mps_info,
            "gpu_memory_mb": mem_snapshot.get("total_used_memory_mb", 0.0),
            "error": err_msg,
        }

    eff_trials = len(wall_trials_s)
    eff_wall_trials_s: list[float] = []
    for t_idx in range(eff_trials):
        max_worker_t = max(
            float(r["elapsed_s_trials"][t_idx]) if "elapsed_s_trials" in r else float(r["elapsed_s"])
            for r in results
        )
        eff_wall_trials_s.append(max(float(wall_trials_s[t_idx]), max_worker_t))
    ms_batch_trials = [(w / n_steps) * 1000.0 for w in eff_wall_trials_s]
    q25_b, med_b, q75_b = np.percentile(np.asarray(ms_batch_trials, dtype=np.float64), [25.0, 50.0, 75.0])
    ms_per_step_batch = float(med_b)
    ms_per_step_batch_iqr = float(q75_b - q25_b)
    ms_per_step_per_rep = ms_per_step_batch / B
    ms_per_step_per_rep_iqr = ms_per_step_batch_iqr / B
    eff_wall_s = float(np.median(eff_wall_trials_s))
    ps_per_step = dt_fs * 1e-3
    ns_per_day_per_rep = ((86400.0 * 1000.0) / ms_per_step_batch) * (ps_per_step * 1e-3)
    aggregate_ns_per_day = ns_per_day_per_rep * B
    total_mem_mb = float(mem_snapshot.get("total_used_memory_mb", 0.0))

    return {
        "available": True,
        "ok": True,
        "replicas_B": B,
        "precision": precision,
        "n_steps": int(n_steps),
        "n_trials": int(eff_trials),
        "ready_timeout_s": float(ready_timeout_s),
        "dt_fs": float(dt_fs),
        "wall_elapsed_s": float(eff_wall_s),
        "ms_per_step_batch": float(ms_per_step_batch),
        "ms_per_step_batch_iqr": float(ms_per_step_batch_iqr),
        "ms_per_step_batch_trials": [float(x) for x in ms_batch_trials],
        "ms_per_step_per_replica": float(ms_per_step_per_rep),
        "ms_per_step_per_replica_iqr": float(ms_per_step_per_rep_iqr),
        "per_replica_ns_per_day": float(ns_per_day_per_rep),
        "aggregate_ns_per_day": float(aggregate_ns_per_day),
        "total_gpu_memory_mb": total_mem_mb,
        "memory_mb_per_replica": total_mem_mb / B if B > 0 else 0.0,
        "mps_info": mps_info,
        "provenance": results[0].get("provenance", {}),
    }


def resolve_git_provenance(repo_root: Path | None = None) -> tuple[str, bool]:
    """Return ``(git_sha, git_dirty)`` from live git, env vars, or ``.git_sha``."""
    root = repo_root or Path(__file__).resolve().parents[2]
    sha = ""
    dirty = False
    try:
        head_proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if head_proc.returncode == 0 and head_proc.stdout.strip():
            sha = head_proc.stdout.strip()
            stat_proc = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if stat_proc.returncode == 0:
                dirty = bool(stat_proc.stdout.strip())
    except Exception:
        sha = ""

    if not sha or sha == "unknown":
        for key in ("PROLIX_GIT_SHA", "XTRAX_GIT_SHA"):
            env_val = os.environ.get(key, "").strip()
            if env_val and env_val != "unknown":
                if env_val.endswith("-dirty"):
                    sha = env_val[: -len("-dirty")]
                    dirty = True
                else:
                    sha = env_val
                break

    if not sha or sha == "unknown":
        sha_file = root / ".git_sha"
        if sha_file.is_file():
            raw = sha_file.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
            if raw:
                cand = raw[0].strip()
                if cand.endswith("-dirty"):
                    sha = cand[: -len("-dirty")]
                    dirty = True
                elif cand:
                    sha = cand

    return (sha or "unknown"), bool(dirty)


def all_floats_finite(obj: Any) -> bool:
    """Recursively verify every nested float/real scalar is finite."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(all_floats_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(all_floats_finite(v) for v in obj)
    if hasattr(obj, "tolist"):
        return all_floats_finite(obj.tolist())
    return True


def resolve_openmm_platform_name(payload: dict[str, Any], *, cpu_smoke: bool = False) -> str:
    """Infer verified OpenMM platform string (``'CUDA'``, ``'OpenCL'``, ``'CPU'``, or ``'unknown'``)."""
    if cpu_smoke:
        return "CPU"
    inv = payload.get("openmm_inventory")
    if isinstance(inv, dict) and inv.get("has_cuda_platform"):
        return "CUDA"
    mps = payload.get("mps")
    if isinstance(mps, dict):
        b1 = mps.get("b1")
        if isinstance(b1, dict):
            for prec_entry in b1.values():
                if isinstance(prec_entry, dict):
                    prov = prec_entry.get("provenance")
                    if isinstance(prov, dict) and prov.get("platform_name"):
                        return str(prov["platform_name"])
    nve = payload.get("nve")
    if isinstance(nve, dict):
        prov = nve.get("openmm_double_force_provenance")
        if isinstance(prov, dict) and prov.get("platform_name"):
            return str(prov["platform_name"])
    omm_comp = payload.get("openmm_cuda_comparison")
    if isinstance(omm_comp, dict) and omm_comp.get("platform"):
        return str(omm_comp["platform"])
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify OpenMM CUDA platform & plugin installation and optionally auto-repair."
    )
    parser.add_argument("--check", action="store_true", help="Check OpenMM CUDA platform and exit.")
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Install/repair openmm[cuda12] if CUDA platform is missing.",
    )
    parser.add_argument("--allow-opencl-fallback", action="store_true")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--mps-coordinator", nargs=2, metavar=("IN_PKL", "OUT_JSON"))
    args = parser.parse_args()

    if args.mps_coordinator:
        import pickle
        in_p, out_p = Path(args.mps_coordinator[0]), Path(args.mps_coordinator[1])
        task = pickle.loads(in_p.read_bytes())
        os.environ["_OPENMM_MPS_COORDINATOR_SUBPROC"] = "1"
        res = run_openmm_cuda_mps_replicas(
            task["xml_list"],
            task["pos_nm_list"],
            replicas_B=task["replicas_B"],
            precision=task["precision"],
            dt_fs=task["dt_fs"],
            gamma_ps=task["gamma_ps"],
            temp_k=task["temp_k"],
            n_warmup=task["n_warmup"],
            n_steps=task["n_steps"],
            n_trials=task.get("n_trials", 1),
            ready_timeout_s=task.get("ready_timeout_s", 120.0),
            use_mps_daemon=task["use_mps_daemon"],
            allow_opencl_fallback=task["allow_opencl_fallback"],
            allow_cpu_fallback=task["allow_cpu_fallback"],
        )
        out_p.write_text(json.dumps(res, default=str))
        return

    inv = ensure_openmm_cuda_installed(auto_repair=args.repair)
    if args.check and inv.get("has_cuda_platform", False):
        try:
            import openmm as mm

            sys_2 = mm.System()
            sys_2.addParticle(12.0)
            sys_2.addParticle(12.0)
            nb = mm.NonbondedForce()
            nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
            nb.addParticle(0.1, 0.3, 0.5)
            nb.addParticle(-0.1, 0.3, 0.5)
            sys_2.addForce(nb)
            integ = mm.VerletIntegrator(0.001)
            ctx, prov = require_openmm_cuda_context(
                sys_2,
                integ,
                expected_precision="single",
                allow_opencl_fallback=args.allow_opencl_fallback,
                allow_cpu_fallback=args.allow_cpu_fallback,
            )
            ctx.setPositions([mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(0.5, 0.0, 0.0)])
            integ.step(1)
            del ctx, integ
            inv["live_cuda_context_verified"] = True
            inv["context_provenance"] = prov
        except Exception as exc:
            inv["live_cuda_context_verified"] = False
            inv["context_error"] = str(exc)
    print(json.dumps(inv, indent=2, default=str))
    if args.check and not inv.get("has_cuda_platform", False):
        if not (args.allow_opencl_fallback or args.allow_cpu_fallback):
            raise SystemExit(
                "ERROR: OpenMM CUDA platform is NOT available and neither --allow-opencl-fallback "
                "nor --allow-cpu-fallback was passed."
            )


if __name__ == "__main__":
    main()

