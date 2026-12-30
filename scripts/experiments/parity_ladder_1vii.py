#!/usr/bin/env python3
"""Parity diagnostic ladder for the solvated 1vii PME system (spec 261223 FR-2, FR-6, FR-7).

Every (engine, configuration, grid) is one unit: its own process and timeout, an input npz, an
output npz and a completion stamp. A rerun reuses a unit only when the input, code and artifact
sha256 all match; reused units are listed in the detail JSON. A failed unit leaves its rows
``not_measured``, which is ``fail`` for a gated row, never a pass.

``--out`` is the flat result row the sidecar is evaluated on; ``<out>.detail.json`` holds every
row, verdict, report-only value and the list of unmeasured metrics.

Self-test (NumPy only, toy system)::

    python3 scripts/experiments/parity_ladder_1vii.py --self-test

Run (cluster; see scripts/slurm/parity_ladder_1vii.slurm)::

    bth run --output-paths "$OUT" -- uv run --no-sync python \
      scripts/experiments/parity_ladder_1vii.py --openmm-python <wrapper> --out "$OUT"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "scripts" / "validation"))

import _ewald_reference as ref  # noqa: E402
import _parity_adapters as adapters  # noqa: E402
import _parity_ladder as ladder  # noqa: E402

log = logging.getLogger("parity_ladder_1vii")

ORACLE_DIR = _REPO / "data" / "oracles" / "openmm_8.3.1"
GOLDS = {32: ORACLE_DIR / "nl_1vii.json", 64: ORACLE_DIR / "nl_1vii_g64.json"}
FRAMES = ORACLE_DIR / "nl_1vii_frames.npz"
MANIFEST = ORACLE_DIR / "MANIFEST"
SIDECAR = Path(__file__).with_suffix(".bth.toml")
ADAPTERS = _REPO / "scripts" / "validation" / "_parity_adapters.py"

VOLUME_HALF_STEP = 1e-3  # dV = 2e-3 V, central
CHARGE_SCALE = 1.01
CONTROL_ATOM = 409  # solute atom of largest |q| in nl_1vii.json
SWEEP_GRIDS = (32, 48, 64, 96)
SWEEP_ALPHAS = (0.30, 0.34, 0.40)
TIMEOUT_S = {"prolix": 5400, "openmm": 1800, "reference4": 1800, "reference5": 1800,
             "exact": 3600}  # fmt: skip
ENGINES = ("prolix", "openmm", "reference4", "reference5")
MISSING = -9999.0
WAITING = {
    "NVE drift, energy fluctuation ratio": "needs trajectories with a bonded Prolix system",
    "temperature split, density, g_OO, D, kappa_T, eps_0": "1vii is not a Tier C target (OQ5)",
    "protein RMSD, RMSF, Ramachandran, Ala2 PMF": "needs ns-scale trajectories (OQ5)",
    "pressure limit, per-axis volume derivative, pressure against X": "no derived limit yet",
}


def control_atom(inputs: dict) -> int:
    solute = adapters.atom_classes(inputs["charges"], inputs["exceptions"])["solute"]
    return int(np.argmax(np.where(solute, np.abs(inputs["charges"]), -1.0)))


def build_units(records: dict[int, dict | None], frames: dict | None) -> dict:
    """``{unit name: (engine, inputs)}``. ``records[32]`` supplies the static arrays."""
    base = records[32]
    units: dict = {}
    for grid in (32, 64):
        inputs = adapters.inputs_from_record(base, grid)
        for engine in ENGINES:
            units[f"g{grid}.{engine}"] = (engine, inputs)
    at64 = adapters.inputs_from_record(base, 64)
    units["g64.exact"] = ("exact", at64)
    for tag, sign in (("vm", -1.0), ("vp", 1.0)):
        scaled = adapters.scale_volume(at64, 1.0 + sign * VOLUME_HALF_STEP)
        for engine in ENGINES:
            units[f"{tag}.{engine}"] = (engine, scaled)
    charges = at64["charges"].copy()
    charges[control_atom(at64)] *= CHARGE_SCALE
    units["charge.prolix"] = ("prolix", {**at64, "charges": charges})

    if frames is not None:
        for k, positions in enumerate(frames["positions"]):
            inputs = {key: frames[key] for key in adapters.INPUT_KEYS if key in frames}
            inputs.update(positions=positions, grid=64)
            for engine in (*ENGINES, "exact"):
                units[f"f{k:02d}.{engine}"] = (engine, inputs)
            solute = adapters.atom_classes(inputs["charges"], inputs["exceptions"])["solute"]
            for group, keep in (("solute", solute), ("rest", ~solute)):
                for engine in ("prolix", "openmm"):
                    units[f"f{k:02d}.{engine}_{group}"] = (engine, adapters.keep_only(inputs, keep))
    return units


# --------------------------------------------------------------------------- unit execution
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs_sha(inputs: dict) -> str:
    digest = hashlib.sha256()
    for key in adapters.INPUT_KEYS:
        value = np.ascontiguousarray(inputs[key])
        digest.update(f"{key}{value.dtype}{value.shape}".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def code_sha(engine: str, openmm_python: str) -> str:
    files = [ADAPTERS, Path(ref.__file__)]
    if engine == "prolix":
        files += sorted((_REPO / "src" / "prolix").rglob("*.py"))
        files.append(_REPO / "scripts" / "experiments" / "nl_omm_parity.py")
    digest = hashlib.sha256()
    for path in files:
        digest.update(sha256_file(path).encode())
    if engine == "openmm":
        digest.update(openmm_python.encode())
    return digest.hexdigest()


class Runner:
    def __init__(self, work: Path, openmm_python: str) -> None:
        self.work = work
        self.openmm_python = openmm_python
        self.reused: list[str] = []
        self.failed: dict[str, str] = {}
        self._code: dict[str, str] = {}

    def run(self, name: str, engine: str, inputs: dict) -> dict | None:
        inp, out = self.work / f"{name}.in.npz", self.work / f"{name}.out.npz"
        stamp = self.work / f"{name}.done.json"
        fd = engine == "prolix" and name in ("g32.prolix", "g64.prolix")
        code = self._code.setdefault(engine, code_sha(engine, self.openmm_python))
        key = {"input_sha256": inputs_sha(inputs), "code_sha256": code,
               "engine": engine, "finite_difference": fd}  # fmt: skip
        if stamp.is_file() and out.is_file():
            info = json.loads(stamp.read_text())
            if info == {**key, "artifact_sha256": sha256_file(out)}:
                self.reused.append(name)
                return adapters.load_npz(out)
        adapters.save_npz(inp, inputs)
        stamp.unlink(missing_ok=True)
        python = self.openmm_python if engine == "openmm" else sys.executable
        cmd = [python, str(ADAPTERS), "--engine", engine, "--in", str(inp), "--out", str(out)]
        if fd:
            cmd.append("--finite-difference")
        log.info("unit %s", name)
        try:
            subprocess.run(cmd, check=True, timeout=TIMEOUT_S[engine])  # noqa: S603
        except (subprocess.SubprocessError, OSError) as exc:
            self.failed[name] = f"{type(exc).__name__}: {exc}"
            log.error("unit %s failed: %s", name, self.failed[name])
            return None
        write_json_atomic(stamp, {**key, "artifact_sha256": sha256_file(out)})
        return adapters.load_npz(out)


# --------------------------------------------------------------------------- assembly
def _terms(unit: dict, tag: str = "") -> dict:
    return {t: (float(unit[f"E{tag}_{t}"]), unit[f"F{tag}_{t}"]) for t in ladder.TERMS}


def sample_from(results: dict, prefix: str, exact_name: str) -> dict:
    """Engine-tagged sample of one configuration; a missing unit leaves its tags out."""
    sample: dict = {}
    p = results.get(f"{prefix}.prolix")
    if p is not None:
        sample["P32"] = _terms(p, "32")
        sample["P64"] = _terms(p, "64")
        sample["P32T"] = {"total": (float(p["E32_total"]), p["F32_total"])}
    o = results.get(f"{prefix}.openmm")
    if o is not None:
        sample["O"] = _terms(o)
        sample["OT"] = {"total": (float(o["E_total"]), o["F_total"])}
    for tag, name in (("M4", f"{prefix}.reference4"), ("M5", f"{prefix}.reference5"),
                      ("X", exact_name)):  # fmt: skip
        if results.get(name) is not None:
            sample[tag] = _terms(results[name])
    return sample


def protocol_differences(inputs: dict, openmm_unit: dict) -> dict:
    """Step 1 on the alpha and grid read from the OpenMM context."""
    from prolix.profiling.parity import BaselineParityDeclaration, diff_baseline_parity

    def declaration(engine: str, alpha: float, grid, order: int, precision: str):
        return BaselineParityDeclaration(
            reference_engine=engine, cutoff_a=float(inputs["cutoff"]),
            switch_distance_a=float(inputs["switch"]), pme_alpha_inv_a=alpha,
            pme_grid=(int(grid[0]), int(grid[1]), int(grid[2])), pme_order=order,
            constraints="none",
            precision=precision,
        )  # fmt: skip

    ours = declaration("prolix", float(inputs["alpha"]), [inputs["grid"]] * 3, 4, "single")
    theirs = declaration(
        "openmm", float(openmm_unit["ctx_alpha"]), openmm_unit["ctx_grid"], 5, "double"
    )
    return ladder.undeclared_differences(diff_baseline_parity(ours, theirs))


def checks_for(results: dict, sample: dict, prefix: str, record: dict | None, *, static: bool):
    p, o = results.get(f"{prefix}.prolix"), results.get(f"{prefix}.openmm")
    rebuild = None
    if o is not None and record is not None:
        rebuild = float(o["E_total"]) - float(record["energy_kcal"])
    fd = None if p is None or "fd_relative_error" not in p else float(p["fd_relative_error"])
    dtype = None if p is None else str(p["production_dtype"])
    return ladder.measurement_checks(
        sample,
        rebuild_delta=rebuild,
        nl_missing_pairs=None if p is None else int(p["nl_missing_pairs"]),
        fd_relative_error=fd,
        production_dtype=dtype,
        static=static,
    )


def pressures(results: dict, units: dict) -> dict:
    """Isotropic pressure from the volume derivative (report only)."""
    out = {}
    if "vm.prolix" not in units:
        return out
    v_minus, v_plus = (float(np.prod(units[f"{t}.prolix"][1]["box"])) for t in ("vm", "vp"))
    for engine, label in (("prolix", "P"), ("openmm", "O"), ("reference4", "M4"),
                          ("reference5", "M5")):  # fmt: skip
        found = (results.get(f"{t}.{engine}") for t in ("vm", "vp"))
        ends = [e for e in found if e is not None]
        if len(ends) != 2:
            continue
        tag = "64" if engine == "prolix" else ""
        energies = [sum(float(e[f"E{tag}_{t}"]) for t in ladder.TERMS) for e in ends]
        out[label] = ladder.pressure_bar(*energies, v_minus, v_plus)
    for a, b in (("P", "O"), ("P", "M4"), ("O", "M5")):
        if a in out and b in out:
            out[f"{a}_minus_{b}"] = out[a] - out[b]
    return out


def interaction_report(results: dict, n_frames: int) -> dict:
    """SD over frames of the P - O difference in solute-water and solute-solute energies."""
    diffs: dict[str, list[float]] = {"solute_solvent": [], "solute_solute": []}
    for k in range(n_frames):
        values = {}
        for engine, key in (("prolix", "E32_total"), ("openmm", "E_total")):
            parts = [results.get(f"f{k:02d}.{engine}{s}") for s in ("", "_solute", "_rest")]
            done = [x for x in parts if x is not None]
            if len(done) != len(parts):
                return {"not_measured": f"group units missing at frame {k}"}
            full, solute, rest = (float(x[key]) for x in done)
            values[engine] = (full - solute - rest, solute)
        for i, name in enumerate(diffs):
            diffs[name].append(values["prolix"][i] - values["openmm"][i])
    return {f"sd_{name}_kcal": float(np.std(v, ddof=1)) for name, v in diffs.items() if len(v) > 1}


def assemble(
    results: dict, units: dict, records: dict, *, protocol_diffs: dict, reference_ok: bool
) -> tuple[dict, dict]:
    """(flat result row, detail). Pure apart from the inputs given."""
    inputs64 = units["g64.prolix"][1]
    classes = adapters.atom_classes(inputs64["charges"], inputs64["exceptions"])
    samples = {g: sample_from(results, f"g{g}", "g64.exact") for g in (32, 64)}
    static = {g: ladder.evaluate_rows(ladder.STATIC_ROWS, samples[g], classes) for g in (32, 64)}
    checks = {f"g{g}": checks_for(results, samples[g], f"g{g}", records[g], static=True)
              for g in (32, 64)}  # fmt: skip

    n_frames = sum(1 for name in units if name.startswith("f") and name.endswith(".exact"))
    frame_samples = [sample_from(results, f"f{k:02d}", f"f{k:02d}.exact") for k in range(n_frames)]
    # The frame system is built separately (FR-3) and need not match the gold atom for atom.
    frame_classes = classes
    if n_frames:
        first = units["f00.prolix"][1]
        frame_classes = adapters.atom_classes(first["charges"], first["exceptions"])
    frame_rows, frame_report, worst = ladder.frame_metrics(frame_samples or None, frame_classes)
    for k, sample in enumerate(frame_samples):
        checks[f"f{k:02d}"] = checks_for(results, sample, f"f{k:02d}", None, static=False)
    measurement_ok = all(all(c.values()) for c in checks.values())
    protocol_ok = not protocol_diffs

    rows = {**static[64], **frame_rows}
    flags = {"protocol_ok": protocol_ok, "reference_ok": reference_ok}
    by_name = {r.name: r for r in (*ladder.STATIC_ROWS, *ladder.FRAME_FORCE_ROWS)}
    verdicts = {}
    for name, record in rows.items():
        if record["status"] != "fail":
            continue
        sample, masks = samples[64], classes
        if name in worst:
            sample, masks = frame_samples[worst[name]], frame_classes
        evidence = ladder.gather_evidence(
            by_name[name], sample, masks, measurement_ok=measurement_ok, **flags
        )
        verdicts[name] = ladder.verdict(evidence)

    # Controls, each judged on one named row of the real arrays.
    def control(name: str, sample: dict, check_key: str, *, use_force: bool) -> str:
        row = by_name[name]
        if row.a not in sample or row.b not in sample:
            return "not_measured"
        if abs(ladder.row_value(row, sample, classes)) <= row.limit:
            return "row_passed"
        return ladder.verdict(ladder.gather_evidence(
            row, sample, classes, measurement_ok=all(checks[check_key].values()),
            use_force=use_force, **flags,
        ))  # fmt: skip

    control_g32 = control("E_total_P_O", samples[32], "g32", use_force=False)
    charged = dict(samples[64])
    if results.get("charge.prolix") is not None:
        charged["P64"] = _terms(results["charge.prolix"], "64")
        control_charge = control("E_total_P64_M4", charged, "g64", use_force=True)
    else:
        control_charge = "not_measured"
    controls_ok = control_g32 == "discretisation" and control_charge == "prolix_defect"
    outcome = ladder.run_outcome(
        rows, verdicts, controls_ok=controls_ok, measurement_ok=measurement_ok,
        n_frames=n_frames, **flags,
    )  # fmt: skip
    dtypes = sorted(
        {str(u["production_dtype"]) for u in results.values()
         if u is not None and "production_dtype" in u}
    )  # fmt: skip

    failed = [n for n in ladder.GATED_ROWS if rows[n]["status"] == "fail"]
    unmeasured = sum(rows[n]["status"] == "not_measured" for n in ladder.GATED_ROWS)
    values = {
        f"row_{n}": MISSING if rows[n]["value"] is None else rows[n]["value"]
        for n in ladder.GATED_ROWS
    }
    flat = {
        "run_complete": 1,
        "outcome": outcome,
        "controls_ok": int(controls_ok),
        "measurement_ok": int(measurement_ok),
        "protocol_ok": int(protocol_ok),
        "reference_ok": int(reference_ok),
        "control_g32_verdict": control_g32,
        "control_charge_verdict": control_charge,
        "control_atom": control_atom(inputs64),
        "n_frames": n_frames,
        "production_dtype": ",".join(dtypes),
        "n_gated_not_measured": unmeasured,
        "n_failed": len(failed),
        "n_undiagnosed": sum(verdicts[n] in ladder.NOT_DIAGNOSED for n in failed),
        "verdicts": ";".join(f"{n}={v}" for n, v in verdicts.items()),
        **values,
    }
    distributions = {}
    for g, sample in samples.items():
        for a, b in (("P32T", "X"), ("OT", "X"), ("P32T", "OT")):
            if a in sample and b in sample:
                distributions[f"g{g}_{a}_{b}"] = ladder.force_distribution(
                    ladder.energy_forces(sample, a)[1], ladder.energy_forces(sample, b)[1], classes
                )
    not_measured = dict(WAITING)
    not_measured.update(
        {n: "engine output missing" for n, r in rows.items() if r["status"] == "not_measured"}
    )
    detail = {
        "rows_g64_and_frames": rows,
        "rows_g32_recorded_only": static[32],
        "verdicts": verdicts,
        "measurement_checks": checks,
        "protocol_differences": {k: [str(x) for x in v] for k, v in protocol_diffs.items()},
        "worst_frames": worst,
        "force_distributions": distributions,
        "frames": frame_report,
        "interaction": interaction_report(results, n_frames) if n_frames else {},
        "pressure_bar": pressures(results, units),
        "not_measured": not_measured,
    }
    return flat, detail


def sweep(runner: Runner, units: dict, verdicts: dict) -> list[dict]:
    """Step 5: grid and alpha sweep of an engine that misses M, against M at the same settings."""
    engines = []
    if "prolix_defect" in verdicts.values():
        engines.append(("prolix", "reference4", "64"))
    if "openmm_disagrees" in verdicts.values():
        engines.append(("openmm", "reference5", ""))
    out = []
    for engine, matched, tag in engines:
        base = units[f"g64.{engine}"][1]
        classes = adapters.atom_classes(base["charges"], base["exceptions"])
        for grid in SWEEP_GRIDS:
            for alpha in SWEEP_ALPHAS:
                inputs = {**base, "grid": grid, "alpha": alpha}
                a = runner.run(f"sweep.{grid}.{alpha}.{engine}", engine, inputs)
                b = runner.run(f"sweep.{grid}.{alpha}.{matched}", matched, inputs)
                if a is None or b is None:
                    continue
                entry = {"engine": engine, "grid": grid, "alpha": alpha}
                for term in ladder.TERMS:
                    diff = a[f"F{tag}_{term}"] - b[f"F_{term}"]
                    entry[f"dE_{term}"] = float(a[f"E{tag}_{term}"]) - float(b[f"E_{term}"])
                    for cls, mask in classes.items():
                        entry[f"rms_dF_{term}_{cls}"] = float(np.sqrt(np.mean(diff[mask] ** 2)))
                out.append(entry)
    return out


# --------------------------------------------------------------------------- entry points
def write_json_atomic(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(row, indent=2, allow_nan=False, default=lambda o: o.item()) + "\n"
    )
    os.replace(tmp, path)


def incomplete_row(reason: str) -> dict:
    return {"run_complete": 0, "outcome": "fail", "controls_ok": 0, "measurement_ok": 0,
            "reference_ok": 0, "protocol_ok": 0, "n_frames": 0, "production_dtype": "",
            "control_g32_verdict": "not_measured", "control_charge_verdict": "not_measured",
            "n_gated_not_measured": len(ladder.GATED_ROWS), "n_failed": 0, "n_undiagnosed": 0,
            "error": reason, **{f"row_{n}": MISSING for n in ladder.GATED_ROWS}}  # fmt: skip


def verified(path: Path) -> bool:
    """True when the file exists and matches its MANIFEST line."""
    if not path.is_file():
        return False
    lines = dict(x.split() for x in MANIFEST.read_text().splitlines() if len(x.split()) == 2)
    if lines.get(path.name) != sha256_file(path):
        raise RuntimeError(f"{path.name} does not match its MANIFEST sha256")
    return True


def provenance() -> dict:
    def git(*args: str) -> str:
        out = subprocess.run(  # noqa: S603
            ["git", "-C", str(_REPO), *args],  # noqa: S607
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        return out.stdout.strip() if out.returncode == 0 else "unknown"

    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty_src": int(bool(git("status", "--porcelain", "--", "src", "scripts"))),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }


def run(work: Path, openmm_python: str) -> tuple[dict, dict]:
    reference_controls, control_values = ref.reference_controls()
    records = {g: json.loads(p.read_text()) if verified(p) else None for g, p in GOLDS.items()}
    if records[32] is None:
        raise RuntimeError("the 32^3 gold is required")
    frames = adapters.load_npz(FRAMES) if verified(FRAMES) else None
    units = build_units(records, frames)
    runner = Runner(work, openmm_python)
    results = {name: runner.run(name, engine, inp) for name, (engine, inp) in units.items()}

    protocol_diffs: dict = {}
    for name, (engine, inputs) in units.items():
        unit = results[name]
        if engine == "openmm" and name.split(".")[1] == "openmm" and unit is not None:
            protocol_diffs.update(protocol_differences(inputs, unit))
    flat, detail = assemble(
        results, units, records,
        protocol_diffs=protocol_diffs, reference_ok=all(reference_controls.values()),
    )  # fmt: skip
    detail["sweep"] = sweep(runner, units, detail["verdicts"])
    detail["reference_controls"] = {"passed": reference_controls, "values": control_values}
    detail["units_reused"] = runner.reused
    detail["units_failed"] = runner.failed
    detail["gold_sha256"] = {p.name: sha256_file(p) for p in (*GOLDS.values(), FRAMES)
                             if p.is_file()}  # fmt: skip
    return flat, detail


def preflight() -> int:
    """Refuse to start hours of units while a cluster-made artifact is missing or unverified."""
    missing = [p.name for p in (*GOLDS.values(), FRAMES) if not verified(p)]
    for name in missing:
        log.error("missing artifact: %s", name)
    return 1 if missing else 0


def sidecar_matches_rows() -> list[str]:
    """The registered pass condition must carry every gated row with the code's limit."""
    if not SIDECAR.is_file():
        return ["sidecar missing"]
    condition = tomllib.loads(SIDECAR.read_text())["outcomes"]["pass"]["condition"]
    limits = {r.name: r.limit for r in (*ladder.STATIC_ROWS, *ladder.FRAME_FORCE_ROWS) if r.gated}
    return [n for n, v in limits.items() if f"abs(row_{n}) <= {v} AND" not in condition]


def self_test() -> int:
    """Toy system end to end with NumPy stand-ins for the engines, plus the sidecar limits."""
    toy = ref.toy_system()
    charges = toy.charges.copy()
    charges[:3] *= 0.9  # one molecule that is not water, so it is classed as solute
    toy = ref.System(toy.positions, toy.box, charges, toy.sigmas, toy.epsilons, toy.exceptions,
                     alpha=toy.alpha, cutoff=toy.cutoff, switch=toy.switch)  # fmt: skip
    record = {
        "positions_A": toy.positions, "box_A": toy.box, "charges": toy.charges,
        "sigmas_A": toy.sigmas, "epsilons_kcal": toy.epsilons, "omm_exceptions": toy.exceptions,
        "pme_alpha_per_angstrom": toy.alpha, "cutoff_angstrom": toy.cutoff,
        "switch_distance_angstrom": toy.switch, "energy_kcal": 0.0,
    }  # fmt: skip
    # Assembly only: no scaled-volume, charge-control or frame units.
    inputs = adapters.inputs_from_record(record, 24)
    m4, m5 = (adapters.run_reference(inputs, f"reference{o}") for o in (4, 5))
    total = sum(float(m4[f"E_{t}"]) for t in ladder.TERMS)
    forces = sum(m4[f"F_{t}"] for t in ladder.TERMS)
    fake_p = {"E32_total": total, "F32_total": forces, "nl_missing_pairs": 0,
              "fd_relative_error": 0.0, "production_dtype": "float32"}  # fmt: skip
    for tag in ("32", "64"):
        fake_p.update({f"{k[0]}{tag}{k[1:]}": v for k, v in m4.items()})
    fake_o = {**m5, "E_total": sum(float(m5[f"E_{t}"]) for t in ladder.TERMS),
              "F_total": sum(m5[f"F_{t}"] for t in ladder.TERMS)}  # fmt: skip
    units = {"g64.prolix": ("prolix", inputs)}
    results = {}
    for g in (32, 64):
        results.update({f"g{g}.prolix": fake_p, f"g{g}.openmm": fake_o,
                        f"g{g}.reference4": m4, f"g{g}.reference5": m5})  # fmt: skip
    results["g64.exact"] = adapters.run_reference(inputs, "exact")
    gold = {"energy_kcal": fake_o["E_total"]}
    flat, detail = assemble(
        results, units, {32: gold, 64: gold}, protocol_diffs={}, reference_ok=True
    )
    bad = ladder.self_test()
    json.dumps([flat, detail], allow_nan=False, default=lambda o: o.item())
    if not (flat["outcome"] == "fail" and flat["n_gated_not_measured"] == 3):
        bad.append("no frames must be fail with the frame rows not measured")
    if not (flat["measurement_ok"] == 1 and flat["control_charge_verdict"] == "not_measured"):
        bad.append("assembled checks")
    if detail["rows_g64_and_frames"]["E_total_P_X"]["status"] == "not_measured":
        bad.append("static rows not assembled")
    # Two frames of a system with a different atom count from the static one.
    other = ref.toy_system(n_mol=12)
    frame_inputs = {**inputs, "positions": other.positions, "charges": other.charges,
                    "sigmas": other.sigmas, "epsilons": other.epsilons,
                    "exceptions": other.exceptions, "box": other.box}  # fmt: skip
    o4, o5 = (adapters.run_reference(frame_inputs, f"reference{n}") for n in (4, 5))
    frame_p = {"E32_total": sum(float(o4[f"E_{t}"]) for t in ladder.TERMS),
               "F32_total": sum(o4[f"F_{t}"] for t in ladder.TERMS),
               "nl_missing_pairs": 0, "production_dtype": "float32"}  # fmt: skip
    for tag in ("32", "64"):
        frame_p.update({f"{k[0]}{tag}{k[1:]}": v for k, v in o4.items()})
    frame_o = {**o5, "E_total": sum(float(o5[f"E_{t}"]) for t in ladder.TERMS),
               "F_total": sum(o5[f"F_{t}"] for t in ladder.TERMS)}  # fmt: skip
    for k in range(2):
        units.update({f"f{k:02d}.prolix": ("prolix", frame_inputs),
                      f"f{k:02d}.exact": ("exact", frame_inputs)})  # fmt: skip
        results.update({f"f{k:02d}.prolix": frame_p, f"f{k:02d}.openmm": frame_o,
                        f"f{k:02d}.reference4": o4, f"f{k:02d}.reference5": o5,
                        f"f{k:02d}.exact": adapters.run_reference(frame_inputs, "exact")})  # fmt: skip
    framed, framed_detail = assemble(
        results, units, {32: gold, 64: gold}, protocol_diffs={}, reference_ok=True
    )
    json.dumps([framed, framed_detail], allow_nan=False, default=lambda o: o.item())
    if not (framed["n_frames"] == 2 and framed["n_gated_not_measured"] == 0):
        bad.append("frames with another atom count not assembled")
    schema = tomllib.loads(SIDECAR.read_text())["result_schema"]
    for label, row in (("incomplete", incomplete_row("x")), ("assembled", framed)):
        bad += [f"{label} row lacks {key}" for key in schema if key not in row]
    bad += [f"sidecar limit: {n}" for n in sidecar_matches_rows()]
    for item in bad:
        log.error("FAIL %s", item)
    log.info("self-test: %s", "ok" if not bad else f"{len(bad)} failed")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--units", type=Path, default=None, help="unit store (default: beside --out)")
    ap.add_argument("--openmm-python", default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.self_test:
        return self_test()
    if args.preflight:
        return preflight()
    if args.out is None or args.openmm_python is None:
        ap.error("--out and --openmm-python are required")
    write_json_atomic(args.out, incomplete_row("started, not finished"))
    work = args.units or args.out.parent / "units"
    try:
        flat, detail = run(work, args.openmm_python)
    except Exception as exc:
        write_json_atomic(args.out, incomplete_row(f"{type(exc).__name__}: {exc}"))
        log.exception("run failed")
        return 2
    write_json_atomic(args.out.with_suffix(".detail.json"), {**detail, **provenance()})
    write_json_atomic(args.out, {**flat, **provenance()})
    log.info("outcome=%s verdicts=%s", flat["outcome"], flat["verdicts"])
    return {"pass": 0, "diagnosed": 0}.get(flat["outcome"], 2 if not flat["controls_ok"] else 1)


if __name__ == "__main__":
    raise SystemExit(main())
