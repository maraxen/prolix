#!/usr/bin/env python3
"""Per-term decomposition of the 1vii NL energy residual against OpenMM (backlog 5703, 5020).

Compares the Prolix neighbor-list path (CPU, pure-JAX chunked kernels, float64) with OpenMM
8.3.1 Reference on the vendored ``nl_1vii.json`` gold, term by term:

* ``lj_direct``      switched LJ pairs (exceptions excluded)
* ``coulomb_direct`` erfc pairs **plus** the -erf exclusion term (both engines put it in the
                     direct part)
* ``reciprocal``     PME mesh + self energy + neutralising background
* ``exceptions``     1-4 LJ + bare Coulomb

No dispersion tail on either side and no hand-set offset anywhere. The OpenMM System is rebuilt
from the gold arrays and must reproduce the gold energy before any term is read.

The production bundle stores positions and parameters in float32 even with x64 enabled, so the
gated numbers are float32 (the path pinned by the strict xfail). A float64 re-evaluation of the same
terms from the gold arrays is recorded as a diagnostic and gates nothing.

Exit status: 0 gate met (parity or localized), 1 complete but not localized, 2 incomplete or a
control failed. ``--out`` holds ``run_complete = 0`` until the run finishes.

Self-test (pure NumPy, no JAX/OpenMM/prolix)::

    python3 scripts/experiments/nl_1vii_term_decomp.py --self-test

Run (cluster; see scripts/slurm/nl_1vii_term_decomp.slurm)::

    bth run --output-paths "$OUT" -- uv run --no-sync python \\
      scripts/experiments/nl_1vii_term_decomp.py --out "$OUT"
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger("nl_1vii_term_decomp")

_REPO = Path(__file__).resolve().parents[2]
_EXP = Path(__file__).resolve().parent
_GOLD = _REPO / "data" / "oracles" / "openmm_8.3.1" / "nl_1vii.json"

TERMS = ("lj_direct", "coulomb_direct", "reciprocal", "exceptions")

# Gate (5020 D3). Fixed before the run; mirrored in the sidecar.
PARITY_TOL_KCAL = 0.1
LOCALIZE_SHARE = 0.8
# Controls, kcal/mol.
ORACLE_REBUILD_TOL = 0.01
# float32 production total: one ulp at 1.5e5 kcal/mol (reciprocal + self) is 0.016.
CLOSURE_TOL = 0.05
OMM_CLOSURE_TOL = 0.01
EXCEPTION_CHECK_TOL = 0.01

SWITCH_WIDTH_A = 1.0
FINE_GRID = 64
_KJ_PER_KCAL = 4.184
# Numeric placeholder for a value that was never computed; every such row has run_complete = 0.
MISSING = -9999.0


def evaluate_gate(
    prolix_terms: dict[str, float],
    prolix_total: float,
    omm_terms: dict[str, float],
    omm_total: float,
    gold_energy: float,
    extra_controls: dict[str, bool],
) -> dict:
    """Turn raw term energies (kcal/mol) into the result row. Pure; used by run and self-test.

    ``prolix_total`` must come from ``energy_fn_from_bundle`` itself, not from summing terms.
    ``dominant_share`` = max|d_i| / sum|d_i|, so cancelling terms cannot inflate it.
    """
    numbers = [prolix_total, omm_total, gold_energy]
    complete = set(prolix_terms) == set(TERMS) and set(omm_terms) == set(TERMS)
    if complete:
        numbers += [prolix_terms[t] for t in TERMS] + [omm_terms[t] for t in TERMS]
    if not complete or not all(math.isfinite(float(x)) for x in numbers):
        return incomplete_row("missing or non-finite term energy")

    deltas = {t: float(prolix_terms[t]) - float(omm_terms[t]) for t in TERMS}
    delta_e = float(prolix_total) - float(gold_energy)
    abs_sum = sum(abs(d) for d in deltas.values())
    dominant = max(TERMS, key=lambda t: abs(deltas[t]))
    share = abs(deltas[dominant]) / abs_sum if abs_sum > 0.0 else 0.0

    prolix_closure = float(prolix_total) - sum(float(prolix_terms[t]) for t in TERMS)
    omm_closure = float(omm_total) - sum(float(omm_terms[t]) for t in TERMS)
    rebuild = float(omm_total) - float(gold_energy)
    controls = {
        "control_prolix_closure": abs(prolix_closure) <= CLOSURE_TOL,
        "control_openmm_closure": abs(omm_closure) <= OMM_CLOSURE_TOL,
        "control_oracle_rebuild": abs(rebuild) <= ORACLE_REBUILD_TOL,
        **{k: bool(v) for k, v in extra_controls.items()},
    }
    controls_ok = all(controls.values())

    if not controls_ok:
        verdict = "invalid"
    elif abs(delta_e) <= PARITY_TOL_KCAL:
        verdict = "parity"
    elif share >= LOCALIZE_SHARE:
        verdict = "localized"
    else:
        verdict = "not_localized"

    row: dict = {
        "run_complete": 1,
        "controls_ok": int(controls_ok),
        "verdict": verdict,
        "error": "",
        "delta_e_kcal": delta_e,
        "abs_delta_e_kcal": abs(delta_e),
        "dominant_term": dominant,
        "dominant_share": share,
        "max_abs_term_delta_kcal": abs(deltas[dominant]),
        "e_prolix_kcal": float(prolix_total),
        "e_openmm_rebuilt_kcal": float(omm_total),
        "e_gold_kcal": float(gold_energy),
        "prolix_closure_kcal": prolix_closure,
        "openmm_closure_kcal": omm_closure,
        "oracle_rebuild_kcal": rebuild,
    }
    for t in TERMS:
        row[f"prolix_{t}_kcal"] = float(prolix_terms[t])
        row[f"openmm_{t}_kcal"] = float(omm_terms[t])
        row[f"delta_{t}_kcal"] = deltas[t]
    row.update({k: int(v) for k, v in controls.items()})
    return row


def incomplete_row(reason: str) -> dict:
    """Row for a run that did not finish; run_complete = 0 keeps it out of every passing outcome."""
    return {
        "run_complete": 0,
        "controls_ok": 0,
        "verdict": "incomplete",
        "error": reason,
        "delta_e_kcal": MISSING,
        "abs_delta_e_kcal": MISSING,
        "dominant_term": "",
        "dominant_share": MISSING,
    }


def write_json_atomic(path: Path, row: dict) -> None:
    """Write via a per-process temporary file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def exit_code(row: dict) -> int:
    """0 gate met, 1 not localized, 2 incomplete or invalid."""
    return {"parity": 0, "localized": 0, "not_localized": 1}.get(row["verdict"], 2)


def pair_distances(pos: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Plain (non-periodic) distances of (i, j) pairs."""
    return np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)


def exceptions_energy_numpy(rec: dict, coulomb_constant: float) -> float:
    """1-4 energy straight from the gold exception list (no PBC, as OpenMM does by default)."""
    exc = np.asarray(rec["omm_exceptions"], dtype=np.float64)
    exc = exc[(exc[:, 2] != 0.0) | (exc[:, 4] != 0.0)]
    pos = np.asarray(rec["positions_A"], dtype=np.float64)
    r = pair_distances(pos, exc[:, :2].astype(np.int64))
    sr6 = (exc[:, 3] / r) ** 6
    return float(np.sum(4.0 * exc[:, 4] * (sr6**2 - sr6) + coulomb_constant * exc[:, 2] / r))


def openmm_terms(rec: dict, grid: int) -> tuple[dict[str, float], float, dict]:
    """Evaluate the four terms from four OpenMM Reference systems built from the gold arrays.

    Exceptions are only ever written, never read back: ``getNumExceptions`` /
    ``getExceptionParameters`` returned garbage and once segfaulted on Engaging (backlog 5055),
    which also rules out ``prolix.profiling.tier_a`` here. Each system is independent, so
    ``full == sum of terms`` is a real closure check.
    """
    import openmm as mm
    from openmm import unit

    kcal = unit.kilocalories_per_mole
    box_nm = [float(x) / 10.0 for x in rec["box_A"]]
    positions_nm = np.asarray(rec["positions_A"], dtype=np.float64) / 10.0
    platforms: set[str] = set()

    def energies(*, charges: bool, lj: bool, exceptions: bool) -> tuple[float, float]:
        """(direct-space, reciprocal-space) energy with the named parts switched on."""
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(
            mm.Vec3(box_nm[0], 0, 0), mm.Vec3(0, box_nm[1], 0), mm.Vec3(0, 0, box_nm[2])
        )
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setCutoffDistance(float(rec["cutoff_angstrom"]) / 10.0)
        nb.setUseSwitchingFunction(True)
        nb.setSwitchingDistance(float(rec["switch_distance_angstrom"]) / 10.0)
        nb.setUseDispersionCorrection(False)
        nb.setPMEParameters(float(rec["pme_alpha_per_angstrom"]) * 10.0, grid, grid, grid)
        nb.setForceGroup(0)
        nb.setReciprocalSpaceForceGroup(1)
        for q, sig_a, eps in zip(
            rec["charges"], rec["sigmas_A"], rec["epsilons_kcal"], strict=True
        ):
            system.addParticle(1.0)
            nb.addParticle(
                q if charges else 0.0, sig_a / 10.0, eps * _KJ_PER_KCAL if lj else 0.0
            )
        for i, j, qq, sig_a, eps in rec["omm_exceptions"]:
            nb.addException(
                int(i),
                int(j),
                qq if exceptions else 0.0,
                sig_a / 10.0,
                eps * _KJ_PER_KCAL if exceptions else 0.0,
            )
        system.addForce(nb)
        context = mm.Context(
            system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
        )
        context.setPositions(positions_nm * unit.nanometer)
        platforms.add(context.getPlatform().getName())
        direct, recip = (
            context.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(kcal)
            for g in (0, 1)
        )
        return float(direct), float(recip)

    full = sum(energies(charges=True, lj=True, exceptions=True))
    lj_only = sum(energies(charges=False, lj=True, exceptions=False))
    coul_direct, coul_recip = energies(charges=True, lj=False, exceptions=False)
    exc_only = sum(energies(charges=False, lj=False, exceptions=True))
    terms = {
        "lj_direct": lj_only,
        "coulomb_direct": coul_direct,
        "reciprocal": coul_recip,
        "exceptions": exc_only,
    }
    info = {"openmm_version": mm.version.version, "openmm_platform": ",".join(sorted(platforms))}
    return terms, full, info


def prolix_terms(rec: dict) -> tuple[dict[str, float], float, dict[str, bool], dict]:
    """Term energies from the same kernels ``single_padded_energy`` calls on the CPU NL path."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    if str(_EXP) not in sys.path:
        sys.path.insert(0, str(_EXP))
    from nl_omm_parity import _bundle_from_1vii_gold

    from prolix.api.bundle_md import (
        displacement_fn_for_bundle,
        energy_fn_from_bundle,
        physics_system_from_bundle,
    )
    from prolix.batched_energy import _exception_energy_masked
    from prolix.constants import COULOMB_CONSTANT
    from prolix.pallas_kernels import resolve_pallas_mode
    from prolix.physics import neighbor_list as nl
    from prolix.physics.optimization import chunked_coulomb_energy_nl, chunked_lj_energy_nl
    from prolix.physics.pbc import create_periodic_space
    from prolix.physics.pme import (
        compute_pme_grid_dims,
        make_spme_energy_fn,
        spme_background_energy,
    )

    if resolve_pallas_mode(use_pallas=None)[0]:
        raise RuntimeError("Pallas is enabled; this decomposition mirrors the non-Pallas NL path")
    if os.environ.get("PROLIX_PME_GRID_POINTS", "").strip():
        raise RuntimeError("PROLIX_PME_GRID_POINTS overrides the PME grid; unset it")

    grid = int(rec["pme_grid_points"])
    bundle = _bundle_from_1vii_gold(rec)
    r = bundle.positions

    displacement_nl, _ = create_periodic_space(jnp.diag(bundle.box))
    neighbor_fn = nl.make_neighbor_list_fn(
        displacement_nl, jnp.diag(bundle.box), float(bundle.cutoff_distance)
    )
    nbr = neighbor_fn.update(r, neighbor_fn.allocate(r))
    if bool(nbr.did_buffer_overflow):
        raise RuntimeError("neighbor list overflow")

    energy_fn = energy_fn_from_bundle(
        bundle,
        include_nonbonded=True,
        lj_switch_width=SWITCH_WIDTH_A,
        pme_grid_points=grid,
        use_dispersion_correction=False,
    )
    total = float(energy_fn(r, neighbor=nbr))

    s = physics_system_from_bundle(
        bundle, r, pme_grid_points=grid, build_dense_exclusions=False
    )
    disp, _ = displacement_fn_for_bundle(bundle)
    n = len(s.atom_mask)
    raw = nbr.idx
    clean = jnp.where(raw == -1, n, raw & ((1 << 29) - 1))
    valid = (
        (raw != -1)
        & (clean < n)
        & s.atom_mask[:, None]
        & s.atom_mask[jnp.minimum(clean, n - 1)]
    )
    clean = jnp.where(valid, clean, n)

    def reciprocal(sys_, points: int, *, pin: bool) -> tuple[float, tuple[int, int, int]]:
        """Mesh + self + background.

        ``pin=False`` derives the grid from a spacing, as single_padded_energy does. With a
        float64 box that round trip can ceil past ``points``, so diagnostics pin the grid.
        """
        box_np = np.asarray(sys_.box_size, dtype=np.float64)
        diag = np.diag(box_np) if box_np.ndim == 2 else box_np
        spacing = float(np.mean(diag)) / points
        fn = make_spme_energy_fn(
            box_size=sys_.box_size,
            alpha=float(sys_.pme_alpha),
            grid_spacing=spacing,
            grid_dims=(points,) * 3 if pin else None,
            n_atoms=n,
        )
        e = fn(sys_.positions, sys_.charges, sys_.atom_mask) + spme_background_energy(
            sys_.charges, sys_.atom_mask, sys_.pme_alpha, sys_.box_size
        )
        dims = (points,) * 3 if pin else compute_pme_grid_dims(sys_.box_size, spacing)
        return float(e), dims

    def evaluate(sys_, displacement, *, pin: bool) -> dict[str, float]:
        """The four terms for one PhysicsSystem."""
        x = sys_.positions
        cutoff = float(sys_.nonbonded_cutoff)
        log.info("direct LJ (%s)", x.dtype)
        e_lj = chunked_lj_energy_nl(
            x, sys_.sigmas, sys_.epsilons, sys_.excl_indices, sys_.excl_scales_vdw,
            clean, displacement, cutoff, 128, SWITCH_WIDTH_A,
        )
        log.info("direct Coulomb")
        e_coul = chunked_coulomb_energy_nl(
            x, sys_.charges, sys_.excl_indices, sys_.excl_scales_elec,
            clean, displacement, float(sys_.pme_alpha), COULOMB_CONSTANT, cutoff, 128,
        )
        log.info("reciprocal and exceptions")
        e_exc = _exception_energy_masked(
            x,
            sys_.exception_pairs,
            sys_.exception_sigmas,
            sys_.exception_epsilons,
            sys_.exception_chargeprods,
            sys_.exception_mask,
            displacement,
            soft_core_lambda=jnp.array(1.0),
            softcore_alpha=float(getattr(sys_, "softcore_alpha", 0.5)),
            softcore_exponent=int(getattr(sys_, "softcore_exponent", 2)),
        )
        return {
            "lj_direct": float(e_lj),
            "coulomb_direct": float(e_coul),
            "reciprocal": reciprocal(sys_, grid, pin=pin)[0],
            "exceptions": float(e_exc),
        }

    terms = evaluate(s, disp, pin=False)
    dims = reciprocal(s, grid, pin=False)[1]
    e_recip_fine, dims_fine = reciprocal(s, FINE_GRID, pin=True)

    # float64 diagnostic: same kernels and neighbor list, arrays taken straight from the gold.
    f64 = functools.partial(jnp.asarray, dtype=jnp.float64)
    exc = [e for e in rec["omm_exceptions"] if e[2] != 0.0 or e[4] != 0.0]
    if len(exc) != s.exception_pairs.shape[0] or n != int(rec["n_atoms"]):
        raise RuntimeError("bundle is padded or reordered; float64 substitution would misalign")
    box64 = np.asarray(rec["box_A"], dtype=np.float64)
    s64 = s.replace(
        positions=f64(rec["positions_A"]),
        charges=f64(rec["charges"]),
        sigmas=f64(rec["sigmas_A"]),
        epsilons=f64(rec["epsilons_kcal"]),
        box_size=box64,
        pme_alpha=float(rec["pme_alpha_per_angstrom"]),
        excl_scales_vdw=s.excl_scales_vdw.astype(jnp.float64),
        excl_scales_elec=s.excl_scales_elec.astype(jnp.float64),
        exception_sigmas=f64([e[3] for e in exc]),
        exception_epsilons=f64([e[4] for e in exc]),
        exception_chargeprods=f64([e[2] for e in exc]),
        exception_mask=jnp.ones(len(exc), dtype=bool),
        exception_pairs=jnp.asarray([[e[0], e[1]] for e in exc], dtype=jnp.int32),
    )
    disp64, _ = create_periodic_space(jnp.asarray(box64))
    terms64 = evaluate(s64, disp64, pin=True)

    controls = {
        "control_pme_grid": tuple(dims) == (grid,) * 3,
        "control_pme_settings": (
            abs(float(s.pme_alpha) - float(rec["pme_alpha_per_angstrom"])) < 1e-6
            and abs(float(s.nonbonded_cutoff) - float(rec["cutoff_angstrom"])) < 1e-6
        ),
    }
    info = {
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "nl_capacity": int(nbr.idx.shape[1]),
        "production_positions_dtype": str(r.dtype),
        **{f"prolix_f64_{k}_kcal": v for k, v in terms64.items()},
        "prolix_pme_grid": "x".join(str(d) for d in dims),
        "prolix_pme_order": 4,
        "prolix_fine_grid": "x".join(str(d) for d in dims_fine),
        "prolix_reciprocal_fine_grid_kcal": e_recip_fine,
    }
    return terms, total, controls, info


def provenance() -> dict:
    def git(*args: str) -> str:
        out = subprocess.run(  # noqa: S603
            ["git", "-C", str(_REPO), *args],  # noqa: S607
            capture_output=True, text=True, check=False,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"

    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty_src": int(bool(git("status", "--porcelain", "--", "src", "scripts"))),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }


def run(gold: Path) -> dict:
    from prolix.constants import COULOMB_CONSTANT

    raw = gold.read_bytes()
    rec = json.loads(raw)
    p_terms, p_total, p_controls, p_info = prolix_terms(rec)
    o_terms, o_total, o_info = openmm_terms(rec, int(rec["pme_grid_points"]))
    o_fine, _, _ = openmm_terms(rec, FINE_GRID)

    exc_np = exceptions_energy_numpy(rec, COULOMB_CONSTANT)
    excepted = np.asarray(rec["omm_exceptions"], dtype=np.float64)[:, :2].astype(np.int64)
    beyond = int(
        np.sum(
            pair_distances(np.asarray(rec["positions_A"], dtype=np.float64), excepted)
            >= float(rec["cutoff_angstrom"])
        )
    )
    controls = {
        **p_controls,
        "control_openmm_reference": o_info["openmm_platform"] == "Reference",
        "control_exceptions_numpy": abs(exc_np - o_terms["exceptions"]) <= EXCEPTION_CHECK_TOL,
    }
    row = evaluate_gate(p_terms, p_total, o_terms, o_total, float(rec["energy_kcal"]), controls)
    # Diagnostics only; none of these enter the gate or correct any term.
    row.update(p_info)
    row.update(o_info)
    for t in TERMS:
        row[f"delta_f64_{t}_kcal"] = p_info[f"prolix_f64_{t}_kcal"] - o_terms[t]
    row["delta_e_f64_kcal"] = sum(p_info[f"prolix_f64_{t}_kcal"] for t in TERMS) - float(
        rec["energy_kcal"]
    )
    row.update(
        {
            "openmm_reciprocal_fine_grid_kcal": o_fine["reciprocal"],
            "delta_reciprocal_fine_grid_kcal": (
                p_info["prolix_reciprocal_fine_grid_kcal"] - o_fine["reciprocal"]
            ),
            "exceptions_numpy_kcal": exc_np,
            "n_excepted_pairs_beyond_cutoff": beyond,
            "oracle_sha256": hashlib.sha256(raw).hexdigest(),
        }
    )
    return row


def self_test() -> int:
    """Synthetic cases through ``evaluate_gate``; the last ones are negative controls."""
    omm = {"lj_direct": 1500.0, "coulomb_direct": -9000.0,
           "reciprocal": -156000.0, "exceptions": 2000.0}
    total = sum(omm.values())

    def case(shift: dict[str, float], *, total_only: float = 0.0, ctl: bool = True,
             terms: dict[str, float] | None = None) -> dict:
        p = {t: omm[t] + shift.get(t, 0.0) for t in TERMS} if terms is None else terms
        return evaluate_gate(p, sum(p.values()) + total_only, omm, total, total, {"x": ctl})

    checks: list[tuple[str, bool]] = []
    checks.append(("exact parity", case({})["verdict"] == "parity"))
    for t in TERMS:
        row = case({t: -8.0, TERMS[(TERMS.index(t) + 1) % 4]: 0.5})
        checks.append((f"localizes {t}",
                       row["verdict"] == "localized" and row["dominant_term"] == t))
    spread = case(dict.fromkeys(TERMS, -2.0))
    checks.append(("spread residual fails", spread["verdict"] == "not_localized"))
    cancel = case({"coulomb_direct": 100.0, "reciprocal": -92.0})
    checks.append(("cancelling terms fail", cancel["verdict"] == "not_localized"))
    offset = case({"reciprocal": -8.0}, total_only=156.8)
    checks.append(("NEG offset on total fails closure",
                   offset["verdict"] == "invalid" and not offset["control_prolix_closure"]))
    checks.append(("NEG failed control blocks parity",
                   case({}, ctl=False)["verdict"] == "invalid"))
    nan = case({"reciprocal": float("nan")})
    checks.append(("NEG NaN is incomplete", nan["run_complete"] == 0 and exit_code(nan) == 2))
    short = case({}, terms={t: omm[t] for t in TERMS[:3]})
    checks.append(("NEG missing term is incomplete", short["run_complete"] == 0))
    bad_gold = evaluate_gate(omm, total, omm, total, total + 1.0, {})
    checks.append(("NEG oracle not reproduced is invalid", bad_gold["verdict"] == "invalid"))

    exc_rec = {"positions_A": [[0, 0, 0], [2.0, 0, 0], [0, 3.0, 0]],
               "omm_exceptions": [[0, 1, 0.5, 2.0, 0.1], [0, 2, 0.0, 10.0, 0.0]]}
    checks.append(("exception oracle",
                   abs(exceptions_energy_numpy(exc_rec, 100.0) - 25.0) < 1e-12))

    for name, ok in checks:
        log.info("%s: %s", "ok" if ok else "FAIL", name)
    return 0 if all(ok for _, ok in checks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gold", type=Path, default=_GOLD)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.self_test:
        return self_test()
    if args.out is None:
        ap.error("--out is required")

    write_json_atomic(args.out, incomplete_row("started, not finished"))
    try:
        row = {**run(args.gold), **provenance()}
    except Exception as exc:
        write_json_atomic(args.out, incomplete_row(f"{type(exc).__name__}: {exc}"))
        log.exception("run failed")
        return 2
    write_json_atomic(args.out, row)
    log.info("verdict=%s dE=%s dominant=%s share=%s", row["verdict"],
             row["delta_e_kcal"], row["dominant_term"], row["dominant_share"])
    return exit_code(row)


if __name__ == "__main__":
    raise SystemExit(main())
