#!/usr/bin/env python3
"""Pre-registered TIP3P NPT liquid density: Prolix (ProlixSimulation) vs OpenMM CUDA.

The independent unit is the build (one starting configuration, shared by both engines; each engine
draws its own velocity and noise seeds). The estimate is the mean over builds of
``density_prolix - density_openmm``; its standard error is the paired delete-one-build jackknife and
the 90% interval (t, K-1 df) must lie inside +/-0.005 g/cm3 for "equivalent" (spec
.praxia/docs/specs/261222_tier-c-statistics-tooling.md, D1-D4 and FR-3). Sidecar:
bench_tip3p_npt_density.bth.toml.

Units, each in its own process with a timeout, stamped and sha256-checked on resume:
    prolix/build_KK   runs in this interpreter
    openmm/build_KK   runs in --openmm-python (needs OpenMM CUDA; imports no jax or prolix)
    xeval/build_KK    OpenMM energy of the Prolix final configuration (settings-match check)

Modes:
    --self-test   synthetic controls and resume logic; NumPy only
    --smoke       one build per engine at production size, short stages; projects wall time
    (default)     the registered run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "validation"))
sys.path.insert(0, str(HERE))

import equilibrate_prolix as eq  # noqa: E402  (NumPy + stdlib at import)

logger = logging.getLogger("bench_tip3p_npt_density")

MARGIN_G_CM3 = 0.005
MIN_BUILDS = 6
MIN_FRAMES_PER_G = 20
EQUIL_DISCARD_PS = 200.0
PRODUCTION_PS = 1000.0
# Volume gates, per build: a stuck or barely moving barostat must not read as agreement.
SD_RATIO_BAND = (0.5, 2.0)  # density sd, Prolix over OpenMM
MIN_MOVED_FRACTION = 0.5  # consecutive samples (10 MC attempts apart) with a changed volume
MOVE_REL_TOL = 1e-6
ENERGY_TOL_KJ_PER_WATER = 0.1
# Gross-failure gate only: the two engines' kinetic-temperature estimators differ by design.
TEMPERATURE_TOL_K = 10.0
MISSING = -9999.0
# Two-sided 90% interval: t quantile 0.95 at K-1 degrees of freedom.
T95 = {
    1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860,
    9: 1.833, 10: 1.812, 11: 1.796, 12: 1.782, 13: 1.771, 14: 1.761, 15: 1.753,
}


# ----------------------------------------------------------------------------
# Statistics (NumPy)
# ----------------------------------------------------------------------------
def statistical_inefficiency(series: list[np.ndarray]) -> float:
    """Pooled g over builds, each about its own mean; initial positive sequence truncation."""
    centred = [np.asarray(x, dtype=np.float64) - np.mean(x) for x in series]
    var = sum(float(np.dot(x, x)) for x in centred) / sum(len(x) for x in centred)
    if not var > 0.0:
        return 1.0
    g = 1.0
    for lag in range(1, min(len(x) for x in centred) - 1):
        num = sum(float(np.dot(x[:-lag], x[lag:])) for x in centred)
        rho = num / sum(len(x) - lag for x in centred) / var
        if rho <= 0.0:
            break
        g += 2.0 * rho
    return max(g, 1.0)


def moved_fraction(series: np.ndarray) -> float:
    """Fraction of consecutive samples whose density (hence volume) changed."""
    x = np.asarray(series, dtype=np.float64)
    if len(x) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(x)) > MOVE_REL_TOL * np.abs(x[:-1])))


def compare_densities(
    ref: dict[int, np.ndarray],
    test: dict[int, np.ndarray],
    expected_frames: int,
    margin: float = MARGIN_G_CM3,
) -> dict[str, Any]:
    """Equivalence of mean density, test minus ref, paired by build (FR-3 verdict rules)."""
    if set(ref) != set(test):
        raise ValueError("ref and test must hold the same build ids")
    ids = sorted(ref)
    for i in ids:
        if not (np.all(np.isfinite(ref[i])) and np.all(np.isfinite(test[i]))):
            raise ValueError(f"non-finite density series in build {i}")
    k = len(ids)
    res: dict[str, Any] = {
        "n_builds": k,
        "estimate": MISSING,
        "se": MISSING,
        "ci90_lo": MISSING,
        "ci90_hi": MISSING,
        "g_frames": MISSING,
        "verdict": "descriptive_only",
        "sampling_ok": False,
        "per_build_diff": [],
        "length_ok": False,
        "barostat_moves_ok": False,
        "volume_gate_ok": False,
        "per_build_sd_ratio": [],
        "min_moved_fraction": 0.0,
    }
    if k == 0 or any(len(x) < 2 for i in ids for x in (ref[i], test[i])):
        res["verdict"] = "invalid"
        return res
    res["length_ok"] = all(len(x) == expected_frames for i in ids for x in (ref[i], test[i]))
    res["min_moved_fraction"] = min(moved_fraction(x) for i in ids for x in (ref[i], test[i]))
    res["barostat_moves_ok"] = res["min_moved_fraction"] >= MIN_MOVED_FRACTION
    ratios = []
    for i in ids:
        sd_ref = float(np.std(ref[i]))
        ratios.append(float(np.std(test[i])) / sd_ref if sd_ref > 0.0 else 0.0)
    res["per_build_sd_ratio"] = ratios
    res["volume_gate_ok"] = res["barostat_moves_ok"] and all(
        SD_RATIO_BAND[0] <= r <= SD_RATIO_BAND[1] for r in ratios
    )
    d = np.array([np.mean(test[i]) - np.mean(ref[i]) for i in ids])
    res["estimate"] = float(d.mean())
    res["per_build_diff"] = d.tolist()
    valid = res["length_ok"] and res["volume_gate_ok"]
    if not valid:
        res["verdict"] = "invalid"
    if k < 2:
        return res
    loo = (d.sum() - d) / (k - 1)
    se = math.sqrt((k - 1) / k * float(np.sum((loo - loo.mean()) ** 2)))
    half = T95[min(k - 1, max(T95))] * se
    g = max(
        statistical_inefficiency([ref[i] for i in ids]),
        statistical_inefficiency([test[i] for i in ids]),
    )
    shortest = min(min(len(ref[i]), len(test[i])) for i in ids)
    res.update(
        se=se,
        ci90_lo=res["estimate"] - half,
        ci90_hi=res["estimate"] + half,
        g_frames=g,
        sampling_ok=bool(shortest >= MIN_FRAMES_PER_G * g),
    )
    if not valid or k < MIN_BUILDS or not res["sampling_ok"]:
        return res
    lo, hi = res["ci90_lo"], res["ci90_hi"]
    if lo > -margin and hi < margin:
        res["verdict"] = "equivalent"
    elif lo > margin or hi < -margin:
        res["verdict"] = "different"
    else:
        res["verdict"] = "inconclusive"
    return res


def _synthetic(
    k: int, shift: float, build_noise: float, seed: int, n: int = 2000
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """AR(1) density series (phi 0.9, sd 0.009) with a known engine shift and per-build noise."""
    rng = np.random.default_rng(seed)
    out: list[dict[int, np.ndarray]] = [{}, {}]
    shared = 0.986 + rng.normal(0.0, 0.001, size=k)
    for engine in (0, 1):
        for b in range(k):
            e = rng.normal(0.0, 0.009 * math.sqrt(1 - 0.81), size=n)
            x = np.empty(n)
            x[0] = rng.normal(0.0, 0.009)
            for t in range(1, n):
                x[t] = 0.9 * x[t - 1] + e[t]
            offset = rng.normal(0.0, build_noise) + (shift if engine else 0.0)
            out[engine][b] = x + shared[b] + offset
    return out[0], out[1]


def final_verdict(density_verdict: str, gates: dict[str, bool]) -> str:
    """Any failed validity gate voids the density verdict."""
    return density_verdict if gates and all(gates.values()) else "invalid"


def synthetic_controls() -> dict[str, bool]:
    """Verdict logic on data with known answers. Every entry must be True."""

    def verdict(k: int, shift: float, noise: float, seed: int, n: int = 2000) -> str:
        return compare_densities(*_synthetic(k, shift, noise, seed, n), n)["verdict"]

    ref, good = _synthetic(8, 0.0, 0.0005, 40)
    rng = np.random.default_rng(41)

    def broken(make: Any, frames: int = 2000) -> str:
        test = {b: make(b) for b in ref}
        return compare_densities(ref, test, frames)["verdict"]

    def constant(value: float) -> Any:
        return lambda b: np.full(2000, value)

    return {
        # Frozen or barely moving volume, at the start density and at the right answer.
        "frozen_at_start_not_equivalent": broken(constant(0.95)) == "invalid",
        "frozen_at_answer_not_equivalent": all(
            broken(constant(v)) == "invalid" for v in (0.984375, 0.985, 0.986)
        ),
        "frozen_at_ref_mean_not_equivalent": broken(lambda b: np.full(2000, ref[b].mean()))
        == "invalid",
        "jitter_not_equivalent": broken(lambda b: ref[b].mean() + rng.normal(0, 1e-4, 2000))
        == "invalid",
        "rarely_moving_not_equivalent": broken(lambda b: np.repeat(good[b][::20], 20))
        == "invalid",
        "frozen_reference_not_equivalent": compare_densities(
            {b: np.full(2000, 0.985) for b in ref}, good, 2000
        )["verdict"]
        == "invalid",
        "blown_up_not_equivalent": broken(lambda b: good[b] - np.linspace(0.0, 0.5, 2000))
        != "equivalent",
        "short_trace_not_equivalent": broken(lambda b: good[b][:1500]) == "invalid",
        "empty_trace_not_equivalent": broken(lambda b: good[b][:0]) == "invalid",
        "failed_gate_voids_verdict": final_verdict("equivalent", {"a": True, "b": False})
        == "invalid"
        and final_verdict("equivalent", {"a": True}) == "equivalent",
        "zero_shift_is_equivalent": verdict(8, 0.0, 0.0005, 1) == "equivalent",
        "plus_0017_is_different": verdict(8, 0.017, 0.0005, 2) == "different",
        "minus_0017_is_different": verdict(8, -0.017, 0.0005, 3) == "different",
        "wide_noise_is_inconclusive": verdict(8, 0.0, 0.02, 4) == "inconclusive",
        "outside_margin_not_equivalent": all(
            verdict(8, 0.0065, 0.0005, s) != "equivalent" for s in range(10, 30)
        ),
        "five_builds_descriptive": verdict(5, 0.0, 0.0005, 5) == "descriptive_only",
        "short_runs_descriptive": verdict(8, 0.0, 0.0005, 6, n=60) == "descriptive_only",
    }


# ----------------------------------------------------------------------------
# OpenMM workers (run in --openmm-python: openmm + numpy only)
# ----------------------------------------------------------------------------
def openmm_unit_extra(openmm_python: str) -> dict[str, Any]:
    import subprocess

    probe = subprocess.run(
        [openmm_python, "-c", "import openmm,numpy;print(openmm.__version__, numpy.__version__)"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {
        "openmm_python": openmm_python,
        "versions": probe,
        "worker": eq.sha256_file(Path(__file__).resolve()),
    }


def openmm_settings(context: Any, system: Any, protocol: eq.Protocol) -> dict[str, Any]:
    import openmm as mm
    from openmm import unit

    out: dict[str, Any] = {
        "n_particles": system.getNumParticles(),
        "n_waters": system.getNumParticles() // 3,
        "n_dof": 3 * system.getNumParticles() - system.getNumConstraints() - 3,
        "temperature_k": float(
            context.getIntegrator().getTemperature().value_in_unit(unit.kelvin)
        ),
        "dt_fs": float(context.getIntegrator().getStepSize().value_in_unit(unit.femtoseconds)),
        "friction_ps": float(
            context.getIntegrator().getFriction().value_in_unit(unit.picosecond**-1)
        ),
        "precision": context.getPlatform().getPropertyValue(context, "Precision"),
        "cmm_frequency": 0,
    }
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            try:
                alpha, nx, ny, nz = force.getPMEParametersInContext(context)
                out["pme_readback"] = "context"
            except mm.OpenMMException:
                # The CPU platform cannot report them; CUDA can.
                alpha, nx, ny, nz = force.getPMEParameters()
                out["pme_readback"] = "system"
            alpha = alpha.value_in_unit(unit.nanometer**-1) if hasattr(alpha, "unit") else alpha
            out.update(
                cutoff_nm=round(force.getCutoffDistance().value_in_unit(unit.nanometer), 6),
                pme_alpha_nm=round(float(alpha), 6),
                pme_grid=[int(nx), int(ny), int(nz)],
                dispersion_correction=bool(force.getUseDispersionCorrection()),
                switching_width_nm=0.0 if not force.getUseSwitchingFunction() else 1.0,
            )
        elif isinstance(force, mm.CMMotionRemover):
            out["cmm_frequency"] = force.getFrequency()
        elif isinstance(force, mm.MonteCarloBarostat):
            out.update(
                barostat_pressure_bar=force.getDefaultPressure().value_in_unit(unit.bar),
                barostat_temperature_k=force.getDefaultTemperature().value_in_unit(unit.kelvin),
                barostat_frequency=force.getFrequency(),
            )
    return out


def run_openmm_unit(out_dir: Path, protocol: eq.Protocol, build: int, base_seed: int) -> None:
    from openmm_cuda_guard import require_openmm_cuda_context

    in_dir = out_dir / "inputs" / f"build_{build:02d}"
    unit_dir = out_dir / "openmm" / f"build_{build:02d}"
    input_sha = eq.unit_input_sha(
        "openmm", protocol, build, base_seed, in_dir, openmm_unit_extra(sys.executable)
    )
    if eq.unit_is_complete(unit_dir, input_sha):
        logger.info("openmm build %d: complete, reusing %s", build, unit_dir)
        return
    xml, pos, edge = eq.load_inputs(in_dir)
    topology = eq.water_topology(protocol.n_waters, edge)
    seeds = {
        stage: eq.derive_seed(base_seed, "openmm", build, stage)
        for stage in ("nvt", "npt", "velocities")
    }
    settings: dict[str, Any] = {}
    provenance: list[dict[str, Any]] = []

    class _Sim:
        """openmm.app.Simulation surface over a guard-created CUDA context."""

        def __init__(self, with_barostat: bool, seed: int) -> None:
            self.topology = topology
            self.system = eq.system_for_stage(xml, protocol, with_barostat, seed)
            self.integrator = eq.make_integrator(protocol, seed)
            self.context, prov = require_openmm_cuda_context(
                self.system, self.integrator, expected_precision=protocol.precision
            )
            provenance.append(prov)
            if with_barostat:
                settings.update(openmm_settings(self.context, self.system, protocol))

        def minimizeEnergy(self) -> None:
            import openmm as mm

            mm.LocalEnergyMinimizer.minimize(self.context)

        def step(self, n: int) -> None:
            self.integrator.step(n)

    trace, final, timing = eq.run_stages(_Sim, protocol, pos, seeds)
    meta = {
        "engine": "openmm",
        "build": build,
        "seeds": seeds,
        "settings": settings,
        "timing": timing,
        "platform": provenance[-1],
        "git_sha": eq.git_sha(),
    }
    eq.save_unit_outputs(unit_dir, trace, final, meta)
    eq.stamp_unit(unit_dir, input_sha, eq.UNIT_ARTIFACTS)


def run_xeval_unit(out_dir: Path, protocol: eq.Protocol, build: int, base_seed: int) -> None:
    """OpenMM potential energy of the Prolix final positions and box."""
    from openmm_cuda_guard import require_openmm_cuda_context

    in_dir = out_dir / "inputs" / f"build_{build:02d}"
    prolix_final = out_dir / "prolix" / f"build_{build:02d}" / "final.npz"
    unit_dir = out_dir / "xeval" / f"build_{build:02d}"
    extra = openmm_unit_extra(sys.executable) | {"prolix_final": eq.sha256_file(prolix_final)}
    input_sha = eq.unit_input_sha("xeval", protocol, build, base_seed, in_dir, extra)
    if eq.unit_is_complete(unit_dir, input_sha):
        return
    xml, _, _ = eq.load_inputs(in_dir)
    system = eq.system_for_stage(xml, protocol, False, 1)
    context, prov = require_openmm_cuda_context(
        system, eq.make_integrator(protocol, 1), expected_precision=protocol.precision
    )
    with np.load(prolix_final) as z:
        pos, box, pe_prolix = z["positions_nm"], z["box_nm"], float(z["pe_kj"])
    eq.set_configuration(context, pos, box)
    pe_openmm = eq.read_state(context, protocol)["pe_kj"]
    eq.write_json_atomic(
        unit_dir / "energy.json",
        {
            "pe_prolix_kj": pe_prolix,
            "pe_openmm_kj": pe_openmm,
            "abs_diff_kj_per_water": abs(pe_prolix - pe_openmm) / protocol.n_waters,
            "platform": prov,
        },
    )
    eq.stamp_unit(unit_dir, input_sha, ("energy.json",))


# ----------------------------------------------------------------------------
# Orchestration and analysis
# ----------------------------------------------------------------------------
def unit_command(
    worker: str, python: str, args: argparse.Namespace, protocol: eq.Protocol, build: int
) -> list[str]:
    return [
        python, str(Path(__file__).resolve()),
        "--worker", worker, "--build", str(build),
        "--unit-dir", str(args.unit_dir), "--seed", str(args.seed),
        "--n-waters", str(protocol.n_waters), "--nvt-ps", str(protocol.nvt_ps),
        "--npt-ps", str(protocol.npt_ps), "--sample-ps", str(protocol.sample_ps),
    ]  # fmt: skip


def run_units(args: argparse.Namespace, protocol: eq.Protocol, builds: range) -> list[str]:
    failed: list[str] = []
    for build in builds:
        eq.prepare_inputs(args.unit_dir, protocol, build, args.seed)
        # Analysis skips any build with a failed unit, so outputs left by an earlier run are
        # never read after a failed re-run.
        for worker, python in (
            ("prolix", sys.executable),
            ("openmm", args.openmm_python),
            ("xeval", args.openmm_python),
        ):
            label = f"{worker}/build_{build:02d}"
            if worker == "xeval" and f"prolix/build_{build:02d}" in failed:
                failed.append(label)
                continue
            cmd = unit_command(worker, python, args, protocol, build)
            if not eq.run_subprocess_unit(cmd, args.unit_timeout_s, label):
                failed.append(label)
    return failed


SETTING_KEYS = (
    "n_particles", "n_waters", "n_dof", "cutoff_nm", "pme_alpha_nm", "pme_grid",
    "dispersion_correction", "switching_width_nm", "cmm_frequency", "temperature_k",
    "dt_fs", "friction_ps",
    "barostat_pressure_bar", "barostat_temperature_k", "barostat_frequency", "precision",
)  # fmt: skip


def settings_mismatches(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    out = []
    for key in SETTING_KEYS:
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            out.append(f"{key}: unread")
        elif isinstance(va, float) or isinstance(vb, float):
            if not math.isclose(float(va), float(vb), rel_tol=1e-4, abs_tol=1e-6):
                out.append(f"{key}: {va} != {vb}")
        elif va != vb:
            out.append(f"{key}: {va} != {vb}")
    return out


def analyse(
    args: argparse.Namespace, protocol: eq.Protocol, builds: range, failed: list[str], smoke: bool
) -> dict[str, Any]:
    dens: dict[str, dict[int, np.ndarray]] = {"openmm": {}, "prolix": {}}
    temps: dict[str, list[float]] = {"openmm": [], "prolix": []}
    mismatches: list[str] = []
    energy_diffs: list[float] = []
    platforms: list[dict[str, Any]] = []
    boxes: dict[str, dict[str, list[list[float]]]] = {"openmm": {}, "prolix": {}}
    ms_per_step: dict[str, list[float]] = {"openmm": [], "prolix": []}
    steady_compiles = 0
    discard_ps = 0.0 if smoke else EQUIL_DISCARD_PS
    complete = []
    for build in builds:
        name = f"build_{build:02d}"
        if any(f.endswith(name) for f in failed):
            continue
        complete.append(build)
        metas = {}
        for engine in ("openmm", "prolix"):
            unit_dir = args.unit_dir / engine / name
            metas[engine] = json.loads((unit_dir / "meta.json").read_text())
            with np.load(unit_dir / "trace.npz") as z:
                keep = z["time_ps"] > discard_ps + 1e-9
                dens[engine][build] = z["density_g_cm3"][keep]
                temps[engine].append(float(np.mean(z["temperature_k"][keep])))
            with np.load(unit_dir / "final.npz") as z:
                boxes[engine][name] = z["box_nm"].tolist()
            ms_per_step[engine].append(metas[engine]["timing"]["npt_ms_per_step"])
        mismatches += [
            f"{name} {m}"
            for m in settings_mismatches(metas["openmm"]["settings"], metas["prolix"]["settings"])
        ]
        platforms.append(metas["openmm"]["platform"])
        steady_compiles += metas["prolix"].get("steady_state_compiles", 0)
        xe = json.loads((args.unit_dir / "xeval" / name / "energy.json").read_text())
        energy_diffs.append(xe["abs_diff_kj_per_water"])
        platforms.append(xe["platform"])

    chunk = protocol.sample_steps
    expected_frames = (
        protocol.steps(protocol.npt_ps) // chunk - protocol.steps(discard_ps) // chunk
    )
    stats = compare_densities(dens["openmm"], dens["prolix"], expected_frames)
    controls = synthetic_controls()

    def mean_or_missing(x: list[float]) -> float:
        return float(np.mean(x)) if x else MISSING

    def per_engine_density(engine: str) -> float:
        return mean_or_missing([float(np.mean(v)) for v in dens[engine].values()])

    cuda_ok = bool(platforms) and all(p.get("platform_name") == "CUDA" for p in platforms)
    t_openmm = mean_or_missing(temps["openmm"])
    t_prolix = mean_or_missing(temps["prolix"])
    max_diff = max(energy_diffs) if energy_diffs else -MISSING
    # Per build, so that one bad build cannot hide in the average.
    temperature_ok = bool(complete) and all(
        abs(t - protocol.temperature_k) <= TEMPERATURE_TOL_K for v in temps.values() for t in v
    )
    settings_match = bool(complete) and not mismatches
    energy_ok = bool(energy_diffs) and max_diff <= ENERGY_TOL_KJ_PER_WATER
    gates = {
        "registered_run": not smoke,
        "all_builds_complete": not failed and len(complete) == len(builds),
        "controls_ok": all(controls.values()),
        "settings_match": settings_match,
        "cuda_provenance_ok": cuda_ok,
        "energy_parity_ok": energy_ok,
        "temperature_ok": temperature_ok,
    }
    return {
        "schema_version": "tip3p_npt_density/1",
        "git_sha": eq.git_sha(),
        "smoke": smoke,
        "n_waters": protocol.n_waters,
        "margin_g_cm3": MARGIN_G_CM3,
        "verdict": final_verdict(stats["verdict"], gates),
        "density_verdict": stats["verdict"],
        "length_ok": stats["length_ok"],
        "expected_frames": expected_frames,
        "barostat_moves_ok": stats["barostat_moves_ok"],
        "volume_gate_ok": stats["volume_gate_ok"],
        "per_build_sd_ratio": stats["per_build_sd_ratio"],
        "min_moved_fraction": stats["min_moved_fraction"],
        "n_builds": stats["n_builds"],
        "n_failed_units": len(failed),
        "failed_units": failed,
        "estimate_g_cm3": stats["estimate"],
        "se_g_cm3": stats["se"],
        "ci90_lo": stats["ci90_lo"],
        "ci90_hi": stats["ci90_hi"],
        "g_frames": stats["g_frames"],
        "per_build_diff": stats["per_build_diff"],
        "sampling_ok": stats["sampling_ok"],
        "density_openmm": per_engine_density("openmm"),
        "density_prolix": per_engine_density("prolix"),
        "temperature_openmm_k": t_openmm,
        "temperature_prolix_k": t_prolix,
        "temperature_ok": temperature_ok,
        "controls_ok": all(controls.values()),
        "controls": controls,
        "settings_match": settings_match,
        "settings_mismatches": mismatches,
        "cuda_provenance_ok": cuda_ok,
        "max_energy_diff_kj_per_water": max_diff,
        "energy_parity_ok": energy_ok,
        "prolix_steady_state_compiles": steady_compiles,
        "openmm_ms_per_step": mean_or_missing(ms_per_step["openmm"]),
        "prolix_ms_per_step": mean_or_missing(ms_per_step["prolix"]),
        "production_ps": protocol.npt_ps - discard_ps,
        "discard_ps": discard_ps,
        "protocol": dataclasses.asdict(protocol),
        "final_boxes_nm": boxes,
        "unmatched_by_design": [
            "PME spline order: Prolix 4, OpenMM 5 (both on the same 64^3 grid)",
            "integrator: Prolix BAOAB, OpenMM LangevinMiddle",
            "kinetic temperature: Prolix uses on-step velocities, OpenMM its stored "
            "LangevinMiddle velocities; a few K offset at dt 2 fs is expected (unmeasured)",
            "water constraints: both rigid; algorithm and tolerance differ or are unconfirmed "
            "(Prolix SETTLE variant, debt 4071 open; OpenMM built-in)",
            "minimiser: Prolix jaxopt L-BFGS with constraint penalty, OpenMM LocalEnergyMinimizer",
            "MC barostat: Prolix proposes dV proportional to V with N in the acceptance "
            "(estimated 1.5 bar bias at 895 waters); OpenMM proposes symmetric dV",
            "noise and velocity streams are independent between engines",
        ],
    }


def project_wall_hours(args: argparse.Namespace, smoke_result: dict[str, Any]) -> dict[str, float]:
    """Project the registered run from the smoke timings (compile + per-step cost)."""
    full = full_protocol(args)
    steps = full.steps(full.nvt_ps) + full.steps(full.npt_ps)
    per_unit: dict[str, float] = {}
    for engine in ("openmm", "prolix"):
        meta = json.loads((args.unit_dir / engine / "build_00" / "meta.json").read_text())
        t = meta["timing"]
        short_steps = meta_short_steps(args)
        overhead = max(
            0.0,
            t["minimise_s"] + t["nvt_s"] + t["npt_s"]
            - short_steps * smoke_result[f"{engine}_ms_per_step"] / 1000.0,
        )
        per_unit[engine] = overhead + steps * smoke_result[f"{engine}_ms_per_step"] / 1000.0
    return {
        "openmm_unit_s": per_unit["openmm"],
        "prolix_unit_s": per_unit["prolix"],
        "total_h": args.n_builds * sum(per_unit.values()) / 3600.0,
    }


SMOKE_NVT_PS = 2.0
SMOKE_NPT_PS = 10.0


def meta_short_steps(args: argparse.Namespace) -> int:
    p = full_protocol(args)
    return p.steps(SMOKE_NVT_PS) + p.steps(SMOKE_NPT_PS)


def full_protocol(args: argparse.Namespace) -> eq.Protocol:
    return eq.Protocol(
        n_waters=args.n_waters, nvt_ps=args.nvt_ps, npt_ps=args.npt_ps, sample_ps=args.sample_ps
    )


def self_test() -> int:
    controls = synthetic_controls()
    for name, ok in controls.items():
        logger.info("control %-32s %s", name, "ok" if ok else "FAILED")
    checks = dict(controls)

    pos, edge = eq.water_box(895, 0.985, 7)
    mol = pos.reshape(-1, 3, 3)
    checks["rigid_geometry"] = bool(
        np.allclose(np.linalg.norm(mol[:, 1] - mol[:, 0], axis=1), eq.R_OH_NM)
        and np.allclose(np.linalg.norm(mol[:, 2] - mol[:, 0], axis=1), eq.R_OH_NM)
        and 2.9 < edge < 3.1
    )
    checks["builds_differ"] = not np.allclose(pos, eq.water_box(895, 0.985, 8)[0])
    checks["build_reproducible"] = np.array_equal(pos, eq.water_box(895, 0.985, 7)[0])
    seeds = {eq.derive_seed(1, e, b, s) for e in "ab" for b in range(8) for s in "xyz"}
    checks["seeds_distinct"] = len(seeds) == 48

    with tempfile.TemporaryDirectory() as tmp:
        unit = Path(tmp)
        (unit / "a.bin").write_bytes(b"abc")
        checks["no_stamp_not_reused"] = not eq.unit_is_complete(unit, "x")
        eq.stamp_unit(unit, "x", ("a.bin",))
        checks["stamp_reused"] = eq.unit_is_complete(unit, "x")
        checks["input_change_not_reused"] = not eq.unit_is_complete(unit, "y")
        (unit / "a.bin").write_bytes(b"abd")
        checks["artifact_change_not_reused"] = not eq.unit_is_complete(unit, "x")

    base = dict.fromkeys(SETTING_KEYS, 1)
    checks["settings_equal"] = not settings_mismatches(base, dict(base))
    checks["settings_differ_detected"] = bool(settings_mismatches(base, base | {"cutoff_nm": 2}))
    checks["settings_unread_detected"] = bool(settings_mismatches({}, {}))
    checks["no_jax_or_openmm_imported"] = "jax" not in sys.modules and "openmm" not in sys.modules

    bad = [k for k, v in checks.items() if not v]
    logger.info("self-test: %d checks, failed: %s", len(checks), bad or "none")
    return 1 if bad else 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", choices=("prolix", "openmm", "xeval"), help=argparse.SUPPRESS)
    parser.add_argument("--build", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--unit-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--openmm-python",
        default=os.environ.get("PROLIX_OPENMM_PYTHON"),
        help="interpreter with OpenMM CUDA (or env PROLIX_OPENMM_PYTHON); required",
    )
    parser.add_argument("--job-limit-h", type=float, default=12.0)
    eq.add_protocol_args(parser, npt_ps=EQUIL_DISCARD_PS + PRODUCTION_PS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.self_test:
        return self_test()
    if args.unit_dir is None:
        raise SystemExit("--unit-dir is required")

    if args.worker:
        protocol = full_protocol(args)
        runner = {
            "prolix": eq.run_prolix_unit,
            "openmm": run_openmm_unit,
            "xeval": run_xeval_unit,
        }[args.worker]
        runner(args.unit_dir, protocol, args.build, args.seed)
        return 0

    if args.out is None:
        raise SystemExit("--out is required")
    if not args.openmm_python:
        raise SystemExit("set --openmm-python or PROLIX_OPENMM_PYTHON (needs OpenMM CUDA)")

    if args.smoke:
        protocol = dataclasses.replace(
            full_protocol(args), nvt_ps=SMOKE_NVT_PS, npt_ps=SMOKE_NPT_PS
        )
        builds = range(1)
    else:
        protocol = full_protocol(args)
        builds = range(args.n_builds)

    failed = run_units(args, protocol, builds)
    result = analyse(args, protocol, builds, failed, args.smoke)

    rc = 0
    if args.smoke:
        # The sd ratio is not meaningful over 10 ps of relaxation; accepted moves are.
        gates = [
            "controls_ok", "settings_match", "cuda_provenance_ok", "energy_parity_ok",
            "barostat_moves_ok", "length_ok",
        ]  # fmt: skip
        bad = [g for g in gates if not result[g]]
        if failed or bad:
            logger.error("smoke failed: units=%s gates=%s", failed, bad)
            rc = 1
        else:
            projection = project_wall_hours(args, result)
            result["projection"] = projection
            logger.info("projection: %s", projection)
            slowest = max(projection["openmm_unit_s"], projection["prolix_unit_s"])
            if slowest > 0.8 * args.unit_timeout_s or projection["total_h"] > 0.8 * args.job_limit_h:
                logger.error("projected wall time does not fit (unit timeout or job limit)")
                rc = 1
    elif failed:
        rc = 1

    eq.write_json_atomic(args.out, result)
    results_path = os.environ.get("BTH_RESULTS_PATH")
    if results_path and not args.smoke:
        eq.write_json_atomic(Path(results_path), result)
    logger.info(
        "verdict=%s estimate=%s ci90=[%s, %s] settings_match=%s",
        result["verdict"],
        result["estimate_g_cm3"],
        result["ci90_lo"],
        result["ci90_hi"],
        result["settings_match"],
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
