"""OpenMM CUDA worker of ``bench_dhfr_nve_drift.py`` (spec 261223_dhfr-nve-drift, FR-5, FR-6, FR-9).

Runs under ``scripts/slurm/openmm_cuda_python.sh``. It imports only OpenMM, NumPy and the CUDA
guard: the system arrives as XML and the state as arrays written by the parent. One process runs one
unit and writes ``<unit>.npz`` then ``<unit>.json`` (input and artifact sha256), both atomically.

    --probe            print the OpenMM version as JSON
    --job <job.json>   run one unit (mode ``traj`` or ``forces``)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("dhfr_drift_openmm")

GUARD = Path(__file__).resolve().with_name("openmm_cuda_guard.py")
N_ATOMS, N_CONSTRAINTS = 23558, 3 * 7023 + 1221
CUTOFF_NM, PME_ALPHA_PER_NM, PME_GRID = 0.9, 3.4, 60
CONSTRAINT_TOL = 1e-8


def _require(cond: Any, message: str) -> None:
    if not cond:
        raise RuntimeError(message)


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _save(out_dir: Path, name: str, input_sha: str, arrays: dict[str, Any]) -> None:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    _atomic_write(out_dir / f"{name}.npz", data)
    stamp = {"input_sha256": input_sha, "artifact_sha256": hashlib.sha256(data).hexdigest()}
    _atomic_write(out_dir / f"{name}.json", json.dumps(stamp).encode())


def _load_guard() -> Any:
    spec = importlib.util.spec_from_file_location("openmm_cuda_guard", GUARD)
    _require(spec is not None and spec.loader is not None, f"cannot load {GUARD}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _per_nm(value: Any) -> float:
    from openmm import unit

    return float(value.value_in_unit(unit.nanometer**-1) if unit.is_quantity(value) else value)


def check_system(system: Any) -> Any:
    """FR-6 settings assertions. Returns the NonbondedForce."""
    import openmm as mm
    from openmm import unit

    _require(system.getNumParticles() == N_ATOMS, f"particles {system.getNumParticles()}")
    _require(system.getNumConstraints() == N_CONSTRAINTS, f"constraints {system.getNumConstraints()}")
    forces = [system.getForce(i) for i in range(system.getNumForces())]
    _require(not any(isinstance(f, mm.CMMotionRemover) for f in forces), "CMMotionRemover present")
    nonbonded = [f for f in forces if isinstance(f, mm.NonbondedForce)]
    _require(len(nonbonded) == 1, f"{len(nonbonded)} NonbondedForce objects")
    nb = nonbonded[0]
    _require(nb.getNonbondedMethod() == mm.NonbondedForce.PME, "nonbonded method is not PME")
    cutoff = nb.getCutoffDistance().value_in_unit(unit.nanometer)
    _require(math.isclose(cutoff, CUTOFF_NM, abs_tol=1e-6), f"cutoff {cutoff} nm")
    _require(not nb.getUseSwitchingFunction(), "switching function is on")
    _require(not nb.getUseDispersionCorrection(), "dispersion correction is on")
    alpha, *grid = nb.getPMEParameters()
    _require(math.isclose(_per_nm(alpha), PME_ALPHA_PER_NM, abs_tol=1e-6), f"PME alpha {alpha}")
    _require(list(grid) == [PME_GRID] * 3, f"PME grid {grid}")
    return nb


def integrate(sample: Callable[[int], bool], n_samples: int, error_type: type[Exception]) -> bool:
    """Call ``sample(0..n_samples)``; False once the series is non-finite.

    Only a NaN error of ``error_type`` is a result. Any other one (device, driver) is re-raised, so
    no stamp is written and the unit runs again on resume (FR-9).
    """
    for k in range(n_samples + 1):
        try:
            if not sample(k):
                return False
        except error_type as exc:
            if not re.search(r"\bnan\b", str(exc), re.IGNORECASE):  # not "nanometer"
                raise
            logger.warning("non-finite at sample %d: %s", k, exc)
            return False
    return True


def run(job: dict[str, Any]) -> None:
    import openmm as mm
    from openmm import unit

    guard = _load_guard()
    xml = Path(job["xml"]).read_bytes()
    _require(hashlib.sha256(xml).hexdigest() == job["xml_sha256"], "system XML changed")
    system = mm.XmlSerializer.deserialize(xml.decode())
    nb = check_system(system)
    with np.load(job["inputs"]) as z:
        pos, vel = z["pos_nm"], z["vel_nm_ps"]  # (n_states, n_atoms, 3)
    precision = job["precision"]
    traj = job["mode"] == "traj"
    dt_fs = float(job.get("dt_fs", 1.0))
    integrator = mm.VerletIntegrator(dt_fs * unit.femtoseconds)
    integrator.setConstraintTolerance(CONSTRAINT_TOL)
    ctx, prov = guard.require_openmm_cuda_context(system, integrator, expected_precision=precision)
    in_ctx = nb.getPMEParametersInContext(ctx)
    _require(math.isclose(_per_nm(in_ctx[0]), PME_ALPHA_PER_NM, abs_tol=1e-6), f"context alpha {in_ctx}")
    _require(list(in_ctx[1:]) == [PME_GRID] * 3, f"context PME grid {in_ctx}")
    meta: dict[str, Any] = {
        "openmm_version": mm.__version__, "gpu": job["gpu"], "platform": ctx.getPlatform().getName(),
        "precision": precision, "assertions_ok": True, "provenance": prov,
    }  # fmt: skip
    out_dir, name = Path(job["out_dir"]), job["name"]
    if not traj:
        forces = []
        for p in pos:
            ctx.setPositions(p * unit.nanometer)
            f = ctx.getState(getForces=True).getForces(asNumpy=True)
            forces.append(f.value_in_unit(unit.kilocalories_per_mole / unit.angstrom))
        meta_json = np.array(json.dumps(meta, default=str))
        _save(out_dir, name, job["input_sha"], {"forces": np.asarray(forces), "meta": meta_json})
        return

    ctx.setPositions(pos[0] * unit.nanometer)
    ctx.setVelocities(vel[0] * (unit.nanometer / unit.picosecond))
    ctx.applyConstraints(CONSTRAINT_TOL)
    ctx.applyVelocityConstraints(CONSTRAINT_TOL)
    every = round(job["sample_fs"] / dt_fs)
    n_samples = max(2, round(job["ps"] * 1000.0 / job["sample_fs"]))
    scale = float(job["velocity_scale"])  # 1.0 for arm O; applied once per sample interval
    epot, ekin = [], []

    per_step = math.nan

    def sample(k: int) -> bool:
        nonlocal per_step
        t0 = time.perf_counter()
        if k:
            integrator.step(every)
            if scale != 1.0:
                v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
                ctx.setVelocities(v * scale)
        state = ctx.getState(getEnergy=True)
        epot.append(state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
        ekin.append(state.getKineticEnergy().value_in_unit(unit.kilocalories_per_mole))
        if k == 2:
            per_step = (time.perf_counter() - t0) / every
        return math.isfinite(epot[-1]) and math.isfinite(ekin[-1])

    ok = integrate(sample, n_samples, mm.OpenMMException)
    meta.update(s_per_step_total=per_step, truncated=not ok)
    e_pot, e_kin = np.asarray(epot)[:, None], np.asarray(ekin)[:, None]
    _save(out_dir, name, job["input_sha"], {
        "t_ps": np.arange(len(epot)) * job["sample_fs"] * 1e-3, "etot": e_pot + e_kin,
        "epot": e_pot, "ekin": e_kin, "finite": np.array([ok and len(epot) == n_samples + 1]),
        "meta": np.array(json.dumps(meta, default=str)),
    })  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe", action="store_true")
    group.add_argument("--job", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    if args.probe:
        import openmm as mm

        sys.stdout.write(json.dumps({"openmm_version": mm.__version__}) + "\n")
        return 0
    run(json.loads(args.job.read_text()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
