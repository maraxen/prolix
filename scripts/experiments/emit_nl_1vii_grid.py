#!/usr/bin/env python3
"""Emit the 64^3 OpenMM 8.3.1 Reference gold for 1vii from the arrays of the 32^3 gold (FR-8).

Positions, box, charges, LJ parameters and exceptions are copied unchanged; only the PME grid
changes. The Modeller path is not re-run and exceptions are written, never read back. Before
anything is written, the rebuilt system at 32^3 must reproduce the old energy and forces.

Needs only NumPy and OpenMM 8.3.1 (run through ``scripts/slurm/openmm_cuda_python.sh``; the
platform used is Reference)::

    bash scripts/slurm/openmm_cuda_python.sh scripts/experiments/emit_nl_1vii_grid.py \
      --out outputs/parity_ladder/emit_g64.json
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

import _parity_adapters as adapters  # noqa: E402

log = logging.getLogger("emit_nl_1vii_grid")

ORACLE_DIR = _REPO / "data" / "oracles" / "openmm_8.3.1"
SOURCE = ORACLE_DIR / "nl_1vii.json"
TARGET = ORACLE_DIR / "nl_1vii_g64.json"
MANIFEST = ORACLE_DIR / "MANIFEST"
OPENMM_VERSION = "8.3.1"
GRID = 64
REBUILD_ENERGY_TOL_KCAL = 0.01
# Judgement: a rebuild check on identical inputs, not a parity gate.
REBUILD_FORCE_TOL = 0.01
CHANGED_KEYS = ("energy_kcal", "forces_kcal_mol_A", "pme_grid_points")
ADDED_KEYS = ("source_gold_sha256", "context_pme_grid")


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


def emit() -> dict:
    rec = json.loads(SOURCE.read_text())
    old = adapters.run_openmm(adapters.inputs_from_record(rec, int(rec["pme_grid_points"])))
    if old["openmm_version"] != OPENMM_VERSION and not old["openmm_version"].startswith(
        OPENMM_VERSION + "."
    ):
        raise RuntimeError(f"OpenMM {OPENMM_VERSION} required, got {old['openmm_version']}")
    d_energy = old["E_total"] - rec["energy_kcal"]
    d_force = float(np.abs(old["F_total"] - np.asarray(rec["forces_kcal_mol_A"])).max())
    if not (abs(d_energy) <= REBUILD_ENERGY_TOL_KCAL and d_force <= REBUILD_FORCE_TOL):
        raise RuntimeError(f"32^3 rebuild misses the old gold: dE={d_energy}, max dF={d_force}")

    new = adapters.run_openmm(adapters.inputs_from_record(rec, GRID))
    if new["platform"] != "Reference" or list(new["ctx_grid"]) != [GRID] * 3:
        raise RuntimeError(f"context is {new['platform']} with grid {new['ctx_grid']}")
    out = {
        **rec,
        "energy_kcal": new["E_total"],
        "forces_kcal_mol_A": new["F_total"].tolist(),
        "pme_grid_points": GRID,
        "source_gold_sha256": sha256_file(SOURCE),
        "context_pme_grid": [int(x) for x in new["ctx_grid"]],
    }
    write_text_atomic(TARGET, json.dumps(out) + "\n")
    digest = sha256_file(TARGET)
    update_manifest(MANIFEST, TARGET.name, digest)
    return {
        "run_complete": 1,
        "rebuild_delta_e_kcal": d_energy,
        "rebuild_max_force_diff": d_force,
        "energy_g64_kcal": new["E_total"],
        "context_grid": GRID,
        "gold_sha256": digest,
        "openmm_version": new["openmm_version"],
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
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--openmm-python", help="interpreter or wrapper with OpenMM 8.3.1")
    args = ap.parse_args()
    if args.openmm_python:
        return run_under_openmm(args.openmm_python, str(Path(__file__).resolve()), sys.argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    failed = {"run_complete": 0, "rebuild_delta_e_kcal": -9999.0, "error": "not finished"}
    write_text_atomic(args.out, json.dumps(failed) + "\n")
    try:
        row = emit()
    except Exception as exc:
        write_text_atomic(args.out, json.dumps({**failed, "error": str(exc)}) + "\n")
        log.exception("emit failed")
        return 2
    write_text_atomic(args.out, json.dumps(row, indent=2) + "\n")
    log.info("%s", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
