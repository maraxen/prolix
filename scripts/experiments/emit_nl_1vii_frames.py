#!/usr/bin/env python3
"""Produce the 1vii frame set for the parity ladder (spec 261223 FR-3).

Protocol (values marked J are judgement): the full 1vii system with bonds from
``data/pdb/1VII.pdb`` by the recipe of ``nl_omm_parity._emit_1vii_gold`` in the fixed Modeller box;
energy minimisation; OpenMM CUDA (mixed, checked by ``openmm_cuda_guard``), Langevin middle
integrator, 300 K, friction 1/ps, seed 261223, 2 fs, HBonds constraints and rigid water, PME with
the gold's alpha, cutoff and switch on 64^3, no dispersion correction. 100 ps discarded (J), then
20 frames 10 ps apart (J). Every frame's nonbonded energy is rebuilt from the stored arrays on
OpenMM Reference and must match the source system within 0.01 kcal/mol (backlog 5055).

The built system and initial positions are stored in ``--work`` and reused on resume. Each frame
is written as it is produced; a rerun reuses frames whose stamp matches the stored build and
artifact sha256, and restarts from the last one's positions and velocities (the thermostat
random stream is then new; this is recorded). Needs only NumPy, OpenMM and the ff19SB XML path::

    bash scripts/slurm/openmm_cuda_python.sh scripts/experiments/emit_nl_1vii_frames.py \
      --ff19sb <protein.ff19SB.xml> --work <dir> --out <result.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "scripts" / "validation"))
sys.path.insert(0, str(_REPO / "scripts" / "benchmarks"))

import _parity_adapters as adapters  # noqa: E402

log = logging.getLogger("emit_nl_1vii_frames")

ORACLE_DIR = _REPO / "data" / "oracles" / "openmm_8.3.1"
GOLD = ORACLE_DIR / "nl_1vii.json"
TARGET = ORACLE_DIR / "nl_1vii_frames.npz"
MANIFEST = ORACLE_DIR / "MANIFEST"
PDB = _REPO / "data" / "pdb" / "1VII.pdb"

PROTOCOL = {
    "temperature_K": 300.0,
    "friction_per_ps": 1.0,
    "seed": 261223,
    "timestep_fs": 2.0,
    "discard_steps": 50_000,
    "steps_between_frames": 5_000,
    "n_frames": 20,
    "grid": 64,
    "padding_nm": 0.8,
}
REBUILD_TOL_KCAL = 0.01


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def update_manifest(manifest: Path, name: str, digest: str) -> None:
    lines = [x for x in manifest.read_text().splitlines() if x.split()[:1] != [name]]
    write_text_atomic(manifest, "\n".join([*lines, f"{name}  {digest}"]) + "\n")


def build_system(ff19sb: Path, gold: dict):
    """(system, modeller) with bonds, PME on 64^3, nonbonded in force group 0."""
    import openmm as mm
    from openmm import app, unit

    pdb = app.PDBFile(str(PDB))
    forcefield = app.ForceField(str(ff19sb), "amber14/tip3p.xml")
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(forcefield)
    modeller.addSolvent(forcefield, padding=PROTOCOL["padding_nm"] * unit.nanometer, model="tip3p")
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=gold["cutoff_angstrom"] / 10.0 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
    )
    alpha_nm = gold["pme_alpha_per_angstrom"] * 10.0
    grid = PROTOCOL["grid"]
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setPMEParameters(alpha_nm, grid, grid, grid)
            force.setUseDispersionCorrection(False)
            force.setUseSwitchingFunction(True)
            force.setSwitchingDistance(gold["switch_distance_angstrom"] / 10.0 * unit.nanometer)
            force.setForceGroup(0)
        else:
            force.setForceGroup(1)
    return system, modeller


def read_parameters(system) -> dict:
    """Particle parameters and exceptions; trusted only through the rebuild check."""
    import openmm as mm
    from openmm import unit

    (nb,) = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    particles = []
    for i in range(system.getNumParticles()):
        q, sig, eps = nb.getParticleParameters(i)
        particles.append(
            (
                q.value_in_unit(unit.elementary_charge),
                sig.value_in_unit(unit.angstrom),
                eps.value_in_unit(unit.kilocalories_per_mole),
            )
        )
    exceptions = []
    for k in range(nb.getNumExceptions()):
        i, j, qq, sig, eps = nb.getExceptionParameters(k)
        exceptions.append(
            (
                int(i),
                int(j),
                qq.value_in_unit(unit.elementary_charge**2),
                sig.value_in_unit(unit.angstrom),
                eps.value_in_unit(unit.kilocalories_per_mole),
            )
        )
    q, sig, eps = np.array(particles).T
    return {"charges": q, "sigmas": sig, "epsilons": eps, "exceptions": np.array(exceptions)}


def build_or_load(work: Path, ff19sb: Path, gold: dict):
    """(system, positions nm, box A, key). The first build is stored and reused on resume.

    ``addHydrogens`` and ``addSolvent`` are not guaranteed to repeat, so a rebuild on a requeued
    job could splice frames of two different systems.
    """
    import openmm as mm
    from openmm import unit

    inputs = [PROTOCOL, sha256_file(Path(__file__)), sha256_file(ff19sb), sha256_file(PDB),
              sha256_file(GOLD), mm.version.version]  # fmt: skip
    build_key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
    xml, initial = work / "system.xml", work / "initial.npz"
    stamp = work / "build.done.json"

    def shas() -> dict:
        return {"input_sha256": build_key, "system_sha256": sha256_file(xml),
                "initial_sha256": sha256_file(initial)}  # fmt: skip

    if not (stamp.is_file() and xml.is_file() and initial.is_file()
            and json.loads(stamp.read_text()) == shas()):  # fmt: skip
        system, modeller = build_system(ff19sb, gold)
        vectors = modeller.topology.getPeriodicBoxVectors()
        write_text_atomic(xml, mm.XmlSerializer.serialize(system))
        adapters.save_npz(
            initial,
            {
                "positions_nm": np.array(modeller.positions.value_in_unit(unit.nanometer)),
                "box_A": np.array([vectors[d][d].value_in_unit(unit.angstrom) for d in range(3)]),
            },
        )
        write_text_atomic(stamp, json.dumps(shas()))
    stored = adapters.load_npz(initial)
    system = mm.XmlSerializer.deserialize(xml.read_text())
    key = hashlib.sha256(json.dumps(shas(), sort_keys=True).encode()).hexdigest()
    return system, stored["positions_nm"], stored["box_A"], key


def load_reusable(work: Path, key: str) -> list[dict]:
    """Contiguous frames whose stamp matches the protocol key and artifact sha256."""
    frames = []
    for k in range(int(PROTOCOL["n_frames"])):
        path, stamp = work / f"frame_{k:02d}.npz", work / f"frame_{k:02d}.done.json"
        if not (path.is_file() and stamp.is_file()):
            break
        info = json.loads(stamp.read_text())
        if info["input_sha256"] != key or info["artifact_sha256"] != sha256_file(path):
            break
        frames.append(adapters.load_npz(path))
    return frames


def emit(ff19sb: Path, work: Path) -> dict:
    import openmm as mm
    from openmm import unit
    from openmm_cuda_guard import require_openmm_cuda_context

    gold = json.loads(GOLD.read_text())
    system, initial_nm, box, key = build_or_load(work, ff19sb, gold)
    params = read_parameters(system)

    integrator = mm.LangevinMiddleIntegrator(
        PROTOCOL["temperature_K"] * unit.kelvin,
        PROTOCOL["friction_per_ps"] / unit.picosecond,
        PROTOCOL["timestep_fs"] * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(PROTOCOL["seed"])
    context, provenance = require_openmm_cuda_context(system, integrator, expected_precision="mixed")

    frames = load_reusable(work, key)
    reused = len(frames)
    if reused:
        last = frames[-1]
        context.setPositions(last["positions"] / 10.0 * unit.nanometer)
        context.setVelocities(last["velocities_nm_ps"] * unit.nanometer / unit.picosecond)
    else:
        context.setPositions(initial_nm * unit.nanometer)
        mm.LocalEnergyMinimizer.minimize(context)
        context.setVelocitiesToTemperature(
            PROTOCOL["temperature_K"] * unit.kelvin, PROTOCOL["seed"]
        )
        integrator.step(PROTOCOL["discard_steps"])

    for k in range(reused, int(PROTOCOL["n_frames"])):
        integrator.step(PROTOCOL["steps_between_frames"])
        state = context.getState(getPositions=True, getVelocities=True)
        frame = {
            "positions": np.array(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)),
            "velocities_nm_ps": np.array(
                state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
            ),
        }
        path = work / f"frame_{k:02d}.npz"
        adapters.save_npz(path, frame)
        write_text_atomic(
            work / f"frame_{k:02d}.done.json",
            json.dumps({"input_sha256": key, "artifact_sha256": sha256_file(path)}),
        )
        frames.append(frame)
        log.info("frame %d written", k)

    source = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    positions = np.stack([f["positions"] for f in frames])
    worst = 0.0
    for k, pos in enumerate(positions):
        source.setPositions(pos / 10.0 * unit.nanometer)
        e_source = (
            source.getState(getEnergy=True, groups={0})
            .getPotentialEnergy()
            .value_in_unit(unit.kilocalories_per_mole)
        )
        inputs = {
            "positions": pos, "box": box, **params, "alpha": gold["pme_alpha_per_angstrom"],
            "cutoff": gold["cutoff_angstrom"], "switch": gold["switch_distance_angstrom"],
            "grid": PROTOCOL["grid"],
        }  # fmt: skip
        diff = adapters.run_openmm(inputs)["E_total"] - e_source
        worst = max(worst, abs(diff))
        if not abs(diff) <= REBUILD_TOL_KCAL:
            raise RuntimeError(f"frame {k}: rebuild from stored arrays misses by {diff} kcal/mol")

    meta = {
        "protocol": PROTOCOL,
        "frames_reused": reused,
        "openmm_version": mm.version.version,
        "provenance": provenance,
        "rebuild_max_abs_kcal": worst,
    }
    adapters.save_npz(
        TARGET,
        {
            "positions": positions, "box": box, **params,
            "alpha": gold["pme_alpha_per_angstrom"], "cutoff": gold["cutoff_angstrom"],
            "switch": gold["switch_distance_angstrom"],
            "meta": json.dumps(meta, default=str),
        },
    )  # fmt: skip
    digest = sha256_file(TARGET)
    update_manifest(MANIFEST, TARGET.name, digest)
    return {
        "run_complete": 1,
        "n_frames": len(positions),
        "frames_reused": reused,
        "rebuild_max_abs_kcal": worst,
        "frames_sha256": digest,
    }


def run_under_openmm(interpreter: str, script: str, argv: list[str]) -> int:
    """Re-run this script under the OpenMM interpreter.

    ``bth`` binds a sidecar only to ``python <script>``, so the job starts in the project
    interpreter, which has no CUDA OpenMM, and hands over here.
    """
    index = argv.index("--openmm-python")
    rest = argv[:index] + argv[index + 2 :]
    return subprocess.call([interpreter, script, *rest])  # noqa: S603


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ff19sb", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--openmm-python", help="interpreter or wrapper with OpenMM 8.3.1")
    args = ap.parse_args()
    if args.openmm_python:
        return run_under_openmm(args.openmm_python, str(Path(__file__).resolve()), sys.argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    failed = {"run_complete": 0, "n_frames": 0, "rebuild_max_abs_kcal": -9999.0}
    write_text_atomic(args.out, json.dumps({**failed, "error": "not finished"}) + "\n")
    try:
        row = emit(args.ff19sb, args.work)
    except Exception as exc:
        write_text_atomic(args.out, json.dumps({**failed, "error": str(exc)}) + "\n")
        log.exception("emit failed")
        return 2
    write_text_atomic(args.out, json.dumps(row, indent=2) + "\n")
    log.info("%s", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
