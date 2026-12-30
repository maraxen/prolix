"""Source of the Tier D ``flat_bottom_force_rel_l2_group_query`` error (limit 1e-6). Diagnostic only.

Evaluates force groups 1 (harmonic) and 2 (flat-bottom) on the frame the gate run used, and crosses
Prolix precision with two OpenMM references: the CUDA-double forces saved by that run (fixtures) and
the Reference platform evaluated here. No CUDA context is created. CPU is sufficient.

    JAX_PLATFORMS=cpu python scripts/experiments/diag_flat_bottom_precision.py --out <out.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tierd_restraints_1a977326"
FIXTURE_SHA256 = {
    "frame.in.npz": "1860f94eaf2f6cb6fa885e83975c4c645387ab348ceff6e83b9bdb25d083a9ae",
    "cuda_double_group1.out.npz": "50cb6285bc4d34e1fc42b8290a1008f8a921c4dbc7baa0187c875cf277d8a6a0",
    "cuda_double_group2.out.npz": "e394f6db1ba5d8034239f4febc5417cfa53698fddf5581ee3497e528db2b1f69",
    "system.xml": "0369d5638d66dc34aa08c30290ec43b0a94c45fbe789631ba868f889b76586f4",
}
GROUPS = {"harmonic": 1, "flat": 2}
# Anchor shift of the must-fail control, along x, on every restrained particle.
ANCHOR_SHIFT_NM = 1e-6

logger = logging.getLogger("diag_flat_bottom_precision")


def rel_l2(value: np.ndarray, reference: np.ndarray) -> float:
    """The gate's metric: ||value - reference|| / ||reference||.

    Args:
        value: forces compared.
        reference: forces compared against.

    Returns:
        Relative L2 difference.
    """
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def f32(x: Any) -> np.ndarray:
    """Round to float32, returned as float64.

    Args:
        x: array-like.

    Returns:
        The rounded values.
    """
    return np.asarray(np.asarray(x, dtype=np.float32), dtype=np.float64)


def mixed_positions_nm(pos_nm: np.ndarray) -> np.ndarray:
    """Positions as the mixed path hands them to Lepton: float32 Angstrom times float32 0.1.

    Args:
        pos_nm: positions in nm.

    Returns:
        Rounded positions in nm, float64.
    """
    pos_a = np.asarray(pos_nm * 10.0, dtype=np.float32)
    return np.asarray(pos_a * np.float32(0.1), dtype=np.float64)


def modified_system(xml: str, *, shift_nm: float = 0.0, params_f32: bool = False) -> Any:
    """A copy of the system with shifted anchors, or with float32-rounded restraint parameters.

    Args:
        xml: serialized system.
        shift_nm: x shift of every anchor.
        params_f32: round anchors and global parameters to float32.

    Returns:
        The modified ``openmm.System``.
    """
    import openmm as mm

    system = mm.XmlSerializer.deserialize(xml)
    n_modified = 0
    for force in system.getForces():
        if not isinstance(force, mm.CustomExternalForce):
            continue
        for i in range(force.getNumParticles()):
            atom, params = force.getParticleParameters(i)
            anchors = [float(v) for v in params]
            anchors[0] += shift_nm
            if params_f32:
                anchors = [float(np.float32(v)) for v in anchors]
            force.setParticleParameters(i, atom, anchors)
            n_modified += 1
        if params_f32:
            for i in range(force.getNumGlobalParameters()):
                value = float(np.float32(force.getGlobalParameterDefaultValue(i)))
                force.setGlobalParameterDefaultValue(i, value)
    if n_modified != 20:
        raise RuntimeError(f"expected 20 restrained particles, modified {n_modified}")
    return system


def reference_forces(system: Any, pos_nm: np.ndarray) -> dict[str, np.ndarray]:
    """Group forces (kJ/mol/nm) on the OpenMM Reference platform.

    Args:
        system: ``openmm.System``.
        pos_nm: positions in nm.

    Returns:
        Forces keyed by group label.
    """
    import openmm as mm
    from openmm import unit

    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(pos_nm)
    out = {}
    for label, group in GROUPS.items():
        st = ctx.getState(getForces=True, groups={group})
        forces = st.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer)
        out[label] = np.asarray(forces, dtype=np.float64)
    return out


def prolix_forces(
    system: Any, pos_nm: np.ndarray, precision: str
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Group forces from ``ProlixContext`` configured as the Tier D harness configures it.

    Args:
        system: ``openmm.System``.
        pos_nm: positions in nm.
        precision: Prolix precision mode.

    Returns:
        Forces keyed by group label, and what was observed about the context.
    """
    import openmm as mm
    from openmm import unit

    from prolix.openmm import ProlixContext, ProlixOpenMMConfig

    integ = mm.LangevinMiddleIntegrator(
        300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    cfg = ProlixOpenMMConfig(precision=precision, virtual_site_mode="auto")
    ctx = ProlixContext(system, integ, config=cfg)
    ctx.setPositions(pos_nm * unit.nanometer)
    out = {}
    for label, group in GROUPS.items():
        st = ctx.getState(getForces=True, groups={group})
        forces = st.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer)
        out[label] = np.asarray(forces, dtype=np.float64)
    info = {
        "precision": precision,
        "positions_dtype": str(ctx._positions.dtype),
        "mixed_precision": bool(ctx._mixed_precision),
        "n_custom_forces": len(ctx._custom_forces),
        "n_position_restraints": len(ctx._position_restraints),
    }
    return out, info


def main() -> int:
    """Run every arm and write one flat JSON record.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    got = {n: hashlib.sha256((FIXTURES / n).read_bytes()).hexdigest() for n in FIXTURE_SHA256}
    fixtures_ok = got == FIXTURE_SHA256

    import jax
    import openmm as mm

    jax.config.update("jax_enable_x64", True)
    xml = (FIXTURES / "system.xml").read_text()
    with np.load(FIXTURES / "frame.in.npz") as z:
        pos = np.asarray(z["pos_0"], dtype=np.float64)
    cuda = {}
    for label, group in GROUPS.items():
        with np.load(FIXTURES / f"cuda_double_group{group}.out.npz") as z:
            cuda[label] = np.asarray(z["f_0"], dtype=np.float64)

    system = mm.XmlSerializer.deserialize(xml)
    ref = reference_forces(system, pos)
    ref_f32params = reference_forces(modified_system(xml, params_f32=True), pos)
    ref_f32pos = reference_forces(system, mixed_positions_nm(pos))
    mixed, mixed_info = prolix_forces(system, pos, "mixed")
    logger.info("mixed: %s", mixed_info)
    double, double_info = prolix_forces(system, pos, "double")
    logger.info("double: %s", double_info)
    double_f32pos, _ = prolix_forces(system, mixed_positions_nm(pos), "double")
    shifted, _ = prolix_forces(modified_system(xml, shift_nm=ANCHOR_SHIFT_NM), pos, "double")

    result: dict[str, Any] = {
        "fixtures_ok": fixtures_ok,
        "jax_backend": jax.default_backend(),
        "openmm_version": mm.version.version,
        "source_sha": os.environ.get("PROLIX_GIT_SHA", "unknown"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "mixed_info": mixed_info,
        "double_info": double_info,
    }
    for label in GROUPS:
        result |= {
            f"{label}_mixed_vs_cuda": rel_l2(mixed[label], cuda[label]),
            f"{label}_double_vs_cuda": rel_l2(double[label], cuda[label]),
            f"{label}_mixed_vs_ref": rel_l2(mixed[label], ref[label]),
            f"{label}_double_vs_ref": rel_l2(double[label], ref[label]),
            # ||(double at rounded positions) - mixed|| in units of the mixed error itself.
            f"{label}_f32pos_residual_frac": float(
                np.linalg.norm(double_f32pos[label] - mixed[label])
                / np.linalg.norm(mixed[label] - ref[label])
            ),
            f"{label}_double_f32pos_vs_ref": rel_l2(double_f32pos[label], ref[label]),
            f"{label}_reference_f32pos_vs_ref": rel_l2(ref_f32pos[label], ref[label]),
            f"{label}_ref_vs_cuda": rel_l2(ref[label], cuda[label]),
            f"{label}_ref_f32params_vs_cuda": rel_l2(ref_f32params[label], cuda[label]),
            f"{label}_negctl_shift_vs_ref": rel_l2(shifted[label], ref[label]),
        }

    text = json.dumps(result, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    results_path = os.environ.get("BTH_RESULTS_PATH")
    if results_path:
        Path(results_path).write_text(text)
    logger.info("%s", text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
