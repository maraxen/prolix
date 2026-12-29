"""Does PME interpolation order (Prolix 4, OpenMM 5) explain the Tier D triclinic force error?

Evaluates the frame saved by job 34474468 (Tier D run 1a977326) on the Prolix fast path and on
OpenMM CUDA double, and compares the force difference, as a vector, with ``F4 - F5`` from a NumPy
smooth PME reference that imports neither engine. OpenMM's reciprocal forces are also queried in
their own force group, which measures the order OpenMM actually used.

Diagnostic only: changes no gate, threshold or default. One short GPU unit, so there is no resume
path; a preempted job is simply run again.

Modes: ``--self-test`` (NumPy only), ``--openmm-worker`` (internal, OpenMM interpreter), default.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in ("src", "scripts/validation", "scripts/benchmarks"):
    sys.path.insert(0, str(ROOT / _p))

from _ewald_reference import bspline, spline_moduli, spme_reciprocal  # noqa: E402

logger = logging.getLogger("triclinic_pme_order")

ONE_4PI_EPS0 = 138.935456  # kJ nm / (mol e^2), OpenMM's value
RUN_FORCE_REL_L2 = 0.0009867841134799222  # Tier D row.json, triclinic_box force_rel_l2
# Files of the saved frame (sha256 of the pulled copies of job 34474468's outputs).
FRAME = {
    "system": "system_22580942099536.xml",
    "positions": "ref_22580942098576_1.in.npz",
    "forces": "ref_22580942098576_1.out.npz",
}
FRAME_SHA256 = {
    "system": "36992a86afeea03aab0c1e9b773584ef7a0ebb91b9e9a3bf235962f98c1378c1",
    "positions": "097127a57a5c2cc5a8a8724a5f86d8ee30a76181256d8e01e839cebd540ba8a9",
    "forces": "cd2eaaf53c667d7013669e56d82e1da1d26921396d320b210719242be6ac435e",
}


def recip(pos, q, box, alpha, dims, order):
    """Smooth PME reciprocal energy and forces in a general box (rows of ``box`` are vectors, nm)."""
    inv = np.linalg.inv(box)
    dims = np.array(dims)
    u = ((pos @ inv) % 1.0) * dims
    base = np.floor(u).astype(np.int64)
    w, dw, idx = [], [], []
    for a in range(3):
        x = (u[:, a] - base[:, a])[:, None] + np.arange(order)
        w.append(bspline(order, x))
        dw.append(bspline(order - 1, x) - bspline(order - 1, x - 1.0))
        idx.append((base[:, a, None] - np.arange(order)) % dims[a])
    flat = (idx[0][:, :, None, None] * dims[1] + idx[1][:, None, :, None]) * dims[2]
    flat = flat + idx[2][:, None, None, :]

    def outer(a, b, c):
        return a[:, :, None, None] * b[:, None, :, None] * c[:, None, None, :]

    grid = np.bincount(
        flat.ravel(), (q[:, None, None, None] * outer(*w)).ravel(), minlength=dims.prod()
    ).reshape(dims)
    freq = [np.fft.fftfreq(k, 1.0 / k) for k in dims]
    m = np.stack(np.meshgrid(*freq, indexing="ij"), -1) @ inv.T
    m2 = (m**2).sum(-1)
    m2[0, 0, 0] = 1.0
    green = np.exp(-(np.pi**2) * m2 / alpha**2) / m2
    green[0, 0, 0] = 0.0
    mods = [spline_moduli(int(k), order) for k in dims]
    green /= mods[0][:, None, None] * mods[1][None, :, None] * mods[2][None, None, :]
    green *= ONE_4PI_EPS0 / (np.pi * abs(np.linalg.det(box)))
    phi = np.real(np.fft.ifftn(green * np.fft.fftn(grid))) * dims.prod()
    local = phi.ravel()[flat]
    grad = np.stack(
        [
            (local * outer(*parts)).sum((1, 2, 3)) * dims[a]
            for a, parts in enumerate(((dw[0], w[1], w[2]), (w[0], dw[1], w[2]), (w[0], w[1], dw[2])))
        ],
        axis=-1,
    )
    return 0.5 * float((grid * phi).sum()), -q[:, None] * (grad @ inv.T)


def exact_recip_forces(pos, q, box, alpha, nmax):
    """Direct reciprocal-lattice sum in a general box."""
    inv = np.linalg.inv(box)
    n = np.arange(-nmax, nmax + 1)
    m = np.stack(np.meshgrid(n, n, n, indexing="ij"), -1).reshape(-1, 3)
    m = m[np.any(m != 0, axis=1)] @ inv.T
    m2 = (m**2).sum(1)
    amp = np.exp(-(np.pi**2) * m2 / alpha**2) / m2
    phase = np.exp(2j * np.pi * (pos @ m.T))  # (N, M)
    structure = q @ phase
    imag = np.imag(phase * np.conj(structure))  # (N, M)
    pref = ONE_4PI_EPS0 / (np.pi * abs(np.linalg.det(box)))
    return pref * 2.0 * np.pi * q[:, None] * ((imag * amp) @ m)


def rel(a, ref):
    return float(np.linalg.norm(a) / np.linalg.norm(ref))


def self_test() -> dict[str, float]:
    """Reference checked against an independent orthorhombic SPME and a triclinic k-sum."""
    rng = np.random.default_rng(261228)
    n, length, alpha, k = 30, 1.5, 3.4, 16
    frac = rng.random((n, 3))
    q = rng.standard_normal(n)
    q -= q.mean()
    cube = np.eye(3) * length
    out = {}
    for order in (4, 5):
        mine = recip(frac * length, q, cube, alpha, (k, k, k), order)[1]
        # _ewald_reference works in A, kcal/mol.
        other = spme_reciprocal(
            frac * length * 10, q, np.full(3, length * 10), alpha / 10, k, order
        )[1] * 41.84
        out[f"ortho_order{order}_rel"] = rel(mine - other, other)
    skew = np.array([[1.5, 0, 0], [0.2, 1.5, 0], [0.75, 0.75, 1.06]])
    pos = frac @ skew
    exact = exact_recip_forces(pos, q, skew, alpha, 14)
    out["triclinic_converged_rel"] = rel(recip(pos, q, skew, alpha, (64, 64, 64), 6)[1] - exact, exact)
    four = recip(pos, q, skew, alpha, (k, k, k), 4)[1]
    five = recip(pos, q, skew, alpha, (k, k, k), 5)[1]
    out["negative_control_order4_vs_5_rel"] = rel(four - five, exact)
    ok = (
        out["ortho_order4_rel"] < 1e-6
        and out["ortho_order5_rel"] < 1e-6
        and out["triclinic_converged_rel"] < 1e-5
        and out["negative_control_order4_vs_5_rel"] > 1e-5
    )
    out["ok"] = bool(ok)
    return out


def openmm_worker(frame_dir: Path, out_path: Path) -> None:
    """Total forces, reciprocal-group forces and the PME parameters in the CUDA double context."""
    import openmm as mm
    from openmm import unit
    from openmm_cuda_guard import require_openmm_cuda_context

    force_unit = unit.kilojoules_per_mole / unit.nanometer
    xml = (frame_dir / FRAME["system"]).read_text()
    with np.load(frame_dir / FRAME["positions"]) as z:
        pos = z["pos_0"]

    def evaluate(split: bool):
        system = mm.XmlSerializer.deserialize(xml)
        nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        if split:
            nb.setReciprocalSpaceForceGroup(1)
        integrator = mm.VerletIntegrator(0.001)
        ctx, prov = require_openmm_cuda_context(system, integrator, expected_precision="double")
        ctx.setPositions(pos)

        def forces(**kwargs):
            _keep = (system, integrator)  # the C++ Context does not own them
            st = ctx.getState(getForces=True, **kwargs)
            return np.asarray(st.getForces(asNumpy=True).value_in_unit(force_unit))

        alpha, *dims = nb.getPMEParametersInContext(ctx)
        alpha = alpha.value_in_unit(unit.nanometer**-1) if unit.is_quantity(alpha) else alpha
        return ctx, nb, forces, float(alpha), dims, prov

    *_, forces, alpha, dims, prov = evaluate(False)
    total = forces()
    *_, split_forces, _, _, _ = evaluate(True)
    reciprocal = split_forces(groups={1})
    direct = split_forces(groups={0})
    np.savez(out_path, total=total, reciprocal=reciprocal, direct=direct)
    info = {"alpha_nm": alpha, "dims": [int(d) for d in dims], "openmm_version": mm.version.version,
            "provenance": prov}  # fmt: skip
    out_path.with_suffix(".json").write_text(json.dumps(info, default=str))


def prolix_forces(system, pos, order: int):
    """Fast-path total forces from a mixed ProlixContext, plus what it actually ran."""
    from _tier_d_ood_regimes import Probe, make_context, state_arrays
    from openmm import unit

    probe = Probe()
    ctx = probe.attach(make_context(system, pos, pme_order=order), patch_ffi=False)
    ctx.setVelocitiesToTemperature(300.0 * unit.kelvin, 42)
    before = probe.calls["jit_energy_and_forces"]
    _, forces = state_arrays(ctx)
    info = {
        "fast_path": probe.calls["jit_energy_and_forces"] > before,
        "pme_order": int(ctx._config.pme_order),
        "dims": [int(d) for d in ctx._converted_system.pme_grid_dims],
        "alpha_nm": float(ctx._effective_pme_alpha()) * 10.0,
    }
    return forces, info


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args: argparse.Namespace) -> dict:
    hashes = {key: sha256(args.frame_dir / name) for key, name in FRAME.items()}
    hashes_ok = hashes == FRAME_SHA256
    reference_checks = self_test()

    worker_out = args.out.with_name(args.out.stem + "_openmm.npz")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [args.openmm_python, str(Path(__file__).resolve()), "--openmm-worker",
         "--frame-dir", str(args.frame_dir), "--out", str(worker_out)],
        check=True,
    )  # fmt: skip
    omm_info = json.loads(worker_out.with_suffix(".json").read_text())
    with np.load(worker_out) as z:
        f_omm, f_omm_rec, f_omm_dir = z["total"], z["reciprocal"], z["direct"]
    with np.load(args.frame_dir / FRAME["forces"]) as z:
        f_saved = z["f_0"]
    with np.load(args.frame_dir / FRAME["positions"]) as z:
        pos = z["pos_0"]

    import jax
    import openmm as mm

    system = mm.XmlSerializer.deserialize((args.frame_dir / FRAME["system"]).read_text())
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    charges = np.array(
        [nb.getParticleParameters(i)[0]._value for i in range(nb.getNumParticles())]
    )
    box = np.array([v._value for v in system.getDefaultPeriodicBoxVectors()], dtype=np.float64)
    alpha, dims = omm_info["alpha_nm"], omm_info["dims"]
    f4 = recip(pos, charges, box, alpha, dims, 4)[1]
    f5 = recip(pos, charges, box, alpha, dims, 5)[1]

    p4, info4 = prolix_forces(system, pos, 4)
    p3, info3 = prolix_forces(system, pos, 3)
    try:
        from prolix.openmm import ProlixOpenMMConfig

        ProlixOpenMMConfig(pme_order=5)
        order5 = "accepted"
    except ValueError as exc:
        order5 = f"rejected: {exc}"

    model = f4 - f5
    diff = p4 - f_omm
    perm = np.random.default_rng(1).permutation(len(model))
    result = {
        "observed_force_rel_l2": rel(diff, f_omm),
        "model_rel": rel(model, f_omm),
        "residual_vec_rel": rel(diff - model, f_omm),
        "control_signflip_rel": rel(diff + model, f_omm),
        "control_permuted_rel": rel(diff - model[perm], f_omm),
        "control_order3_rel": rel((p3 - f_omm) - model, f_omm),
        "order3_force_rel_l2": rel(p3 - f_omm, f_omm),
        "omm_recip_vs_f5_rel": rel(f_omm_rec - f5, f_omm),
        "omm_recip_vs_f4_rel": rel(f_omm_rec - f4, f_omm),
        "prolix_recip_vs_f4_rel": rel((p4 - f_omm_dir) - f4, f_omm),
        "prolix_recip_vs_f5_rel": rel((p4 - f_omm_dir) - f5, f_omm),
        "omm_split_sum_rel": rel(f_omm_dir + f_omm_rec - f_omm, f_omm),
        "omm_repro_rel": rel(f_omm - f_saved, f_saved),
        "hashes_ok": hashes_ok,
        "fast_path": bool(info4["fast_path"] and info3["fast_path"]),
        "grid_match": info4["dims"] == dims and info3["dims"] == dims,
        "alpha_rel_diff": abs(info4["alpha_nm"] - alpha) / alpha,
        "orders_as_requested": info4["pme_order"] == 4 and info3["pme_order"] == 3,
        "reference_self_test_ok": reference_checks["ok"],
        "jax_backend": jax.default_backend(),
        "grid": "x".join(map(str, dims)),
        "alpha_nm": alpha,
        "prolix_order5": order5,
        "openmm_version": omm_info["openmm_version"],
    }
    result["observed_vs_run_rel"] = abs(result["observed_force_rel_l2"] / RUN_FORCE_REL_L2 - 1.0)
    result["controls_failed"] = all(
        result[k] >= 5e-4
        for k in ("control_signflip_rel", "control_permuted_rel", "control_order3_rel")
    )
    result["valid"] = bool(
        result["hashes_ok"]
        and result["fast_path"]
        and result["jax_backend"] == "gpu"
        and result["grid_match"]
        and result["alpha_rel_diff"] < 1e-6
        and result["orders_as_requested"]
        and result["reference_self_test_ok"]
        and result["omm_repro_rel"] < 1e-8
        and result["omm_split_sum_rel"] < 1e-8
        and result["observed_vs_run_rel"] < 0.01
        and result["controls_failed"]
    )
    np.savez(
        args.out.with_name(args.out.stem + "_forces.npz"),
        prolix_order4=p4, prolix_order3=p3, openmm=f_omm, openmm_recip=f_omm_rec,
        openmm_direct=f_omm_dir, ref_order4=f4, ref_order5=f5,
    )  # fmt: skip
    result_detail = {**result, "frame_sha256": hashes, "reference_self_test": reference_checks,
                     "openmm_provenance": omm_info["provenance"]}  # fmt: skip
    args.out.write_text(json.dumps(result_detail, indent=1, default=str))
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--openmm-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--frame-dir", type=Path)
    ap.add_argument("--openmm-python")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.self_test:
        checks = self_test()
        logger.info("%s", checks)
        return 0 if checks["ok"] else 1
    if args.openmm_worker:
        openmm_worker(args.frame_dir, args.out)
        return 0
    result = run(args)
    logger.info("%s", json.dumps(result, indent=1, default=str))
    results_path = os.environ.get("BTH_RESULTS_PATH")
    if results_path:
        Path(results_path).write_text(json.dumps(result, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
