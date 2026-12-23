"""Tier D held-out/OOD fast-path activation harness (backlog 7245, spec 261211 section 3.4).

Runs the 8 OOD regimes, one subprocess each, and writes ``fast_path_activation_manifest.json``.
A regime counts as activated only if the persistent Morton ``jit_step`` was actually called on a GPU
with compiled (not interpreted) kernels; configuration alone never counts. A regime that falls back,
errors, times out or is skipped is recorded as such.

Imports at module top are NumPy and the standard library only, so ``--self-test`` and the OpenMM
reference worker run without JAX or Prolix. JAX/Prolix code is in ``_tier_d_ood_regimes.py``.

    python scripts/validation/validate_tier_d_ood.py --self-test
    python scripts/validation/validate_tier_d_ood.py --cpu-smoke --out-dir outputs/tier_d_ood_cpu
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

import equilibrate_prolix as eq  # noqa: E402  (NumPy + stdlib at import)

logger = logging.getLogger("validate_tier_d_ood")

SCHEMA_VERSION = "tier_d_ood.v1"
MANIFEST_NAME = "fast_path_activation_manifest.json"
# Step-0 relative E/F limit, triclinic and large-box regimes (decision D-08; spec 3.4 says 1e-4).
STEP0_EF_REL_LIMIT = 5e-4

# The 8 regimes of spec 3.4. ``expected_status`` is what the spec states; None where it states none.
REGIMES: dict[str, dict[str, Any]] = {
    "npt_barostat": {"expected_status": "activated", "expected_reason": None},
    "triclinic_box": {"expected_status": "declared_fallback", "expected_reason": "triclinic_box"},
    "tip4pew_vsite": {"expected_status": None, "expected_reason": None},
    "cmap": {"expected_status": "activated", "expected_reason": None},
    "restraints": {"expected_status": "activated", "expected_reason": None},
    "large_box": {"expected_status": "activated", "expected_reason": None},
    "softcore_lambda": {"expected_status": None, "expected_reason": None},
    "checkpoint_resume": {"expected_status": None, "expected_reason": None},
}
# Live negative controls of the activation detector; neither may ever come out as activated.
CONTROLS = ("control_forced_jax", "control_pallas_interpret")
STATUSES = ("activated", "declared_fallback", "silent_fallback", "error", "skipped", "not_run")


# ----------------------------------------------------------------------------
# Pure classification (no JAX)
# ----------------------------------------------------------------------------
def classify(obs: dict[str, Any]) -> dict[str, Any]:
    """Turn what was observed in a regime into its status.

    Args:
        obs: ``error`` (str or None), ``skipped`` (str or None), ``n_jit_step_calls``,
            ``jax_backend``, ``interpret``, ``declared_reason`` (a reason Prolix itself emitted),
            ``configured_engine``.

    Returns:
        ``status``, ``fast_path_active``, ``fallback_reason``, ``fallback_reason_source``.
    """
    reason: str | None = None
    source: str | None = None
    if obs.get("error"):
        status, reason, source = "error", str(obs["error"]), "exception"
    elif obs.get("skipped"):
        status, reason, source = "skipped", str(obs["skipped"]), "harness"
    elif "n_jit_step_calls" not in obs:
        status = "not_run"
    elif (
        int(obs["n_jit_step_calls"]) > 0
        and obs.get("jax_backend") == "gpu"
        and obs.get("interpret") is False
    ):
        status = "activated"
    elif obs.get("declared_reason"):
        status, reason, source = "declared_fallback", str(obs["declared_reason"]), "prolix"
    else:
        status, source = "silent_fallback", "harness_inferred"
        if obs.get("jax_backend") != "gpu":
            reason = f"jax_backend={obs.get('jax_backend')}"
        elif obs.get("interpret") is not False:
            reason = "pallas_interpret"
        else:
            reason = f"no_jit_step_calls(configured={obs.get('configured_engine')})"
    return {
        "status": status,
        "fast_path_active": status == "activated",
        "fallback_reason": reason,
        "fallback_reason_source": source,
    }


def evaluate_check(check: dict[str, Any]) -> bool | None:
    """True/False, or None when unmeasured or when the spec gives no threshold."""
    value, op, thr = check.get("value"), check.get("op"), check.get("threshold")
    if check.get("non_finite"):
        return False
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if thr is None:
        return None
    if op == "<":
        return bool(value < thr)
    if op == "<=":
        return bool(value <= thr)
    if op == "==":
        return bool(value == thr)
    raise ValueError(f"unknown op {op!r}")


def combine(results: list[bool | None]) -> bool | None:
    """Any False wins; else any None (or nothing measured) gives None; else True."""
    if any(r is False for r in results):
        return False
    if not results or any(r is None for r in results):
        return None
    return True


def sanitize(obj: Any) -> tuple[Any, bool]:
    """Replace non-finite floats with None; return (clean object, all_finite)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None, False
    if isinstance(obj, dict):
        pairs = {k: sanitize(v) for k, v in obj.items()}
        return {k: p[0] for k, p in pairs.items()}, all(p[1] for p in pairs.values())
    if isinstance(obj, (list, tuple)):
        items = [sanitize(v) for v in obj]
        return [i[0] for i in items], all(i[1] for i in items)
    return obj, True


def build_row(regime: str, obs: dict[str, Any]) -> dict[str, Any]:
    """One manifest row from the raw observations of one regime."""
    spec = REGIMES.get(regime, {"expected_status": None, "expected_reason": None})
    cls = classify(obs)
    checks = copy.deepcopy(obs.get("checks", []))
    for c in checks:
        c["pass"] = evaluate_check(c)
        # Parity measured off the fast path says nothing about an activated fast path.
        if cls["fast_path_active"] and c.get("path") == "host" and c["pass"] is True:
            c["pass"] = None
            c["note"] = "measured on the host path, not the fast path"
    completed = cls["status"] in ("activated", "declared_fallback", "silent_fallback")

    def group(kind: str) -> bool | None:
        res = [c["pass"] for c in checks if c.get("kind") == kind]
        if not completed:
            return False if any(r is False for r in res) else None
        return combine(res)

    expected = spec["expected_status"]
    met: bool | None = None
    if expected is not None and cls["status"] not in ("skipped", "not_run"):
        met = cls["status"] == expected and (
            spec["expected_reason"] is None or cls["fallback_reason"] == spec["expected_reason"]
        )
    row = {
        "regime": regime,
        **cls,
        "engine_selected": obs.get("engine_selected"),
        "backend_selected": obs.get("backend_selected"),
        "step0_parity_pass": group("step0"),
        "traj_continuity_pass": group("continuity"),
        "regime_checks_pass": group("regime"),
        "expected_status": expected,
        "expected_reason": spec["expected_reason"],
        "expectation_met": met,
        "checks": checks,
    }
    for key in (
        "configured_engine", "front_end", "jax_backend", "interpret", "n_jit_step_calls",
        "n_jit_eval_calls", "n_atoms", "system", "system_is_stand_in", "metrics", "traceback",
    ):  # fmt: skip
        row[key] = obs.get(key)
    clean, finite = sanitize(row)
    clean["all_finite"] = finite
    return clean


def control_held(name: str, row: dict[str, Any]) -> bool:
    """A live control holds only if it failed to activate for the intended reason."""
    if row["status"] not in ("declared_fallback", "silent_fallback"):
        return False
    calls = row.get("n_jit_step_calls")
    if name == "control_pallas_interpret":  # the runner must really have stepped, interpreted
        return bool(calls) and row.get("interpret") is True
    return calls == 0  # forced jax: the Morton step runner must never be called


def build_manifest(
    rows: dict[str, dict[str, Any]],
    controls: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    synthetic: dict[str, bool],
) -> dict[str, Any]:
    """Assemble the manifest: all 8 regimes always present, plus flat scalars for bathos SQL."""
    full = {name: rows.get(name) or build_row(name, {}) for name in REGIMES}
    status_n = {s: sum(r["status"] == s for r in full.values()) for s in STATUSES}
    checks = [c for r in full.values() for c in r["checks"]]
    live = {name: name in controls and control_held(name, controls[name]) for name in CONTROLS}
    n_failed = sum(c["pass"] is False for c in checks)
    n_unmeasured = sum(c["pass"] is None for c in checks)
    n_unexpected = sum(r["expectation_met"] is False for r in full.values())
    n_completed = status_n["activated"] + status_n["declared_fallback"] + status_n["silent_fallback"]
    n_stand_in = sum(bool(r.get("system_is_stand_in")) for r in full.values())
    # A silent fallback is tolerated only where the spec states that expectation, which it never does.
    tier_d_pass = bool(
        n_completed == len(REGIMES)
        and status_n["silent_fallback"] == 0
        and n_unexpected == 0
        and checks
        and n_failed == 0
        and n_unmeasured == 0
        and n_stand_in == 0
        and all(r["all_finite"] for r in full.values())
        and all(live.values())
        and all(synthetic.values())
    )
    return {
        "schema_version": SCHEMA_VERSION,
        **meta,
        "n_regimes": len(full),
        "manifest_complete": set(full) == set(REGIMES),
        **{f"n_{s}": n for s, n in status_n.items()},
        "n_completed": n_completed,
        "n_checks": len(checks),
        "n_checks_failed": n_failed,
        "n_checks_unmeasured": n_unmeasured,
        "n_expectation_unmet": n_unexpected,
        "n_stand_in": n_stand_in,
        "all_finite": all(r["all_finite"] for r in full.values()),
        "live_controls_held": all(live.values()),
        "synthetic_controls_held": all(synthetic.values()),
        "controls_held": all(live.values()) and all(synthetic.values()),
        "tier_d_pass": tier_d_pass,
        "live_controls": live,
        "synthetic_controls": synthetic,
        "regimes": full,
        "control_rows": controls,
    }


def synthetic_controls() -> dict[str, bool]:
    """Classifier and manifest logic on inputs with known answers. Every entry must be True."""
    good = {
        "n_jit_step_calls": 3, "jax_backend": "gpu", "interpret": False,
        "configured_engine": "morton_tile_pairs",
    }  # fmt: skip
    ok_check = {"name": "e", "kind": "step0", "value": 1e-6, "op": "<", "threshold": STEP0_EF_REL_LIMIT}

    def naive_trusts_config(obs: dict[str, Any]) -> bool:
        return obs.get("configured_engine") == "morton_tile_pairs"

    never_stepped = {**good, "n_jit_step_calls": 0}
    cases = {
        "positive_activated": classify(good)["fast_path_active"],
        # Negative control: Morton configured, never stepped. A config-trusting detector is wrong.
        "configured_not_executed_is_silent": classify(never_stepped)["status"] == "silent_fallback"
        and not classify(never_stepped)["fast_path_active"],
        "naive_detector_is_caught": naive_trusts_config(never_stepped)
        != classify(never_stepped)["fast_path_active"],
        "interpret_not_active": not classify({**good, "interpret": True})["fast_path_active"],
        "unknown_interpret_not_active": not classify({**good, "interpret": None})["fast_path_active"],
        "cpu_not_active": not classify({**good, "jax_backend": "cpu"})["fast_path_active"],
        "declared_reason_kept": classify({**never_stepped, "declared_reason": "x"})["status"]
        == "declared_fallback",
        "error_beats_calls": classify({**good, "error": "boom"})["status"] == "error",
        "skipped_not_active": classify({**good, "skipped": "no gpu"})["status"] == "skipped",
        "empty_is_not_run": classify({})["status"] == "not_run",
        "nan_check_fails": evaluate_check({**ok_check, "value": float("nan")}) is False,
        "no_threshold_is_null": evaluate_check({**ok_check, "threshold": None}) is None,
        "unmeasured_is_null": evaluate_check({**ok_check, "value": None}) is None,
        "over_threshold_fails": evaluate_check({**ok_check, "value": 1e-3}) is False,
        # Pin the D-08 limit from both sides: one fails on a revert to 1e-4, one on loosening.
        "below_d08_limit_passes": evaluate_check({**ok_check, "value": 4.41e-4}) is True,
        "above_d08_limit_fails": evaluate_check({**ok_check, "value": 6e-4}) is False,
        "no_checks_is_null": build_row("cmap", good)["step0_parity_pass"] is None,
        "host_parity_not_credited": build_row(
            "cmap", {**good, "checks": [{**ok_check, "path": "host"}]}
        )["step0_parity_pass"]
        is None,
        "error_row_never_passes": build_row(
            "cmap", {"error": "boom", "checks": [ok_check]}
        )["step0_parity_pass"]
        is None,
    }

    def manifest(overrides: dict[str, dict[str, Any]], drop: str | None = None) -> dict[str, Any]:
        rows = {}
        for name, spec in REGIMES.items():
            obs = {**good, "checks": [ok_check]}
            if spec["expected_status"] == "declared_fallback":
                obs = {**never_stepped, "declared_reason": "triclinic_box", "checks": [ok_check]}
            rows[name] = build_row(name, {**obs, **overrides.get(name, {})})
        if drop:
            del rows[drop]
        ctl = {
            "control_forced_jax": build_row("control_forced_jax", never_stepped),
            "control_pallas_interpret": build_row(
                "control_pallas_interpret", {**good, "interpret": True}
            ),
        }
        return build_manifest(rows, ctl, {}, {"x": True})

    missing = manifest({}, drop="large_box")
    cases["interpret_control_that_never_stepped_is_not_held"] = not control_held(
        "control_pallas_interpret", build_row("control_pallas_interpret", never_stepped)
    )
    cases["forced_jax_control_that_stepped_is_not_held"] = not control_held(
        "control_forced_jax", build_row("control_forced_jax", {**good, "interpret": True})
    )
    cases["all_good_passes"] = manifest({})["tier_d_pass"]
    cases["missing_regime_is_not_run"] = (
        missing["n_regimes"] == 8
        and missing["regimes"]["large_box"]["status"] == "not_run"
        and not missing["tier_d_pass"]
    )
    for label, override in (
        ("silent", {"n_jit_step_calls": 0}),
        ("error", {"error": "timeout after 1 s"}),
        ("skipped", {"skipped": "x"}),
        ("nan_metric", {"metrics": {"rho": float("nan")}}),
        ("stand_in", {"system_is_stand_in": True}),
    ):
        cases[f"{label}_blocks_pass"] = not manifest({"restraints": override})["tier_d_pass"]
    cases["skipped_is_not_an_unmet_expectation"] = (
        manifest({"restraints": {"skipped": "x"}})["n_expectation_unmet"] == 0
    )
    return {k: bool(v) for k, v in cases.items()}


# ----------------------------------------------------------------------------
# OpenMM reference worker (separate interpreter; NumPy + OpenMM only)
# ----------------------------------------------------------------------------
def openmm_worker(request_path: Path) -> int:
    """Evaluate states or run short MD with OpenMM, for the reference side of each parity check."""
    import numpy as np
    import openmm as mm
    from openmm import unit
    from openmm_cuda_guard import extract_openmm_context_provenance, require_openmm_cuda_context

    req = json.loads(request_path.read_text())
    system = mm.XmlSerializer.deserialize(Path(req["system_xml"]).read_text())
    with np.load(req["states"]) as z:
        arrays = {k: z[k] for k in z.files}
    if req["op"] == "md":
        integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    else:
        integ = mm.VerletIntegrator(0.001)
    if req["cpu_smoke"]:
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
        prov = extract_openmm_context_provenance(ctx)
    else:
        ctx, prov = require_openmm_cuda_context(system, integ, expected_precision="double")

    def set_state(i: int) -> None:
        if f"box_{i}" in arrays:
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in arrays[f"box_{i}"]])
        for name, value in req["params"].get(str(i), {}).items():
            ctx.setParameter(name, value)
        ctx.setPositions(arrays[f"pos_{i}"])
        ctx.computeVirtualSites()

    out: dict[str, Any] = {}
    kj = unit.kilojoules_per_mole
    if req["op"] == "eval":
        for i in range(req["n_states"]):
            set_state(i)
            groups = req["groups"].get(str(i))
            kwargs = {} if groups is None else {"groups": set(groups)}
            st = ctx.getState(getEnergy=True, getForces=True, **kwargs)
            out[f"e_{i}"] = st.getPotentialEnergy().value_in_unit(kj)
            out[f"f_{i}"] = st.getForces(asNumpy=True).value_in_unit(kj / unit.nanometer)
    elif req["op"] == "minimize":
        set_state(0)
        mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=req["iterations"])
        st = ctx.getState(getPositions=True)
        out["pos_0"] = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    elif req["op"] == "md":
        set_state(0)
        ctx.setVelocitiesToTemperature(300.0, 42)
        integ.step(req["steps"])
        st = ctx.getState(getEnergy=True)
        out["pe"] = st.getPotentialEnergy().value_in_unit(kj)
        out["ke"] = st.getKineticEnergy().value_in_unit(kj)
    else:
        raise ValueError(f"unknown op {req['op']!r}")
    eq.write_npz_atomic(Path(req["out"]), **out)
    Path(req["out"] + ".prov.json").write_text(json.dumps(prov, default=str))
    return 0


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def unit_input_sha(args: argparse.Namespace, name: str) -> str:
    """Everything that can change a regime's row."""
    return eq.sha256_json(
        {
            "schema": SCHEMA_VERSION,
            "regime": name,
            "cpu_smoke": args.cpu_smoke,
            "openmm_python": args.openmm_python,
            "src": eq.source_tree_sha256(),
            "scripts": [
                eq.sha256_file(HERE / f)
                for f in ("validate_tier_d_ood.py", "_tier_d_ood_regimes.py")
            ],
            "data": [
                eq.sha256_file(ROOT / "data" / "pdb" / f)
                for f in ("dhfr_jac_benchmark.pdb", "dhfr_jac_benchmark_system.xml", "1UAO_solvated_tip3p.pdb")
            ],
            "versions": eq.package_versions(("jax", "jaxlib", "openmm", "numpy")),
            "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("PROLIX_")
                    or k in ("XLA_FLAGS", "JAX_PLATFORMS")},
        }
    )  # fmt: skip


def run_unit(args: argparse.Namespace, name: str) -> dict[str, Any]:
    """Run (or reuse) one regime in its own process; always returns a row."""
    unit_dir = args.out_dir / "units" / name
    unit_dir.mkdir(parents=True, exist_ok=True)
    input_sha = unit_input_sha(args, name)
    row_path = unit_dir / "row.json"
    if eq.unit_is_complete(unit_dir, input_sha):
        row = json.loads(row_path.read_text())
        row["reused_from"] = str(row_path)
        logger.info("%s: reused %s", name, row_path)
        return row
    row_path.unlink(missing_ok=True)
    (unit_dir / "done.json").unlink(missing_ok=True)
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--worker", name,
        "--out-dir", str(args.out_dir), "--openmm-python", args.openmm_python,
    ]  # fmt: skip
    if args.cpu_smoke:
        cmd.append("--cpu-smoke")
    failure = None
    try:
        with (unit_dir / "log.txt").open("w") as log:
            proc = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.unit_timeout_s, check=False
            )
        if proc.returncode != 0:
            failure = f"worker exit code {proc.returncode} (see {unit_dir / 'log.txt'})"
    except subprocess.TimeoutExpired:
        failure = f"timeout after {args.unit_timeout_s} s"
    if failure is None and not row_path.is_file():
        failure = "worker wrote no row"
    if failure is not None:
        row = build_row(name, {"error": failure})
        eq.write_json_atomic(row_path, row)
        return row
    row = json.loads(row_path.read_text())
    if row["status"] != "error":
        eq.stamp_unit(unit_dir, input_sha, ("row.json",))
    return row


def run_suite(args: argparse.Namespace) -> int:
    from openmm_cuda_guard import resolve_git_provenance

    sha, dirty = resolve_git_provenance(ROOT)
    meta = {
        "cpu_smoke": args.cpu_smoke,
        "openmm_platform": "Reference" if args.cpu_smoke else "CUDA",
        "git_sha": sha,
        "git_dirty": dirty,
    }
    synthetic = synthetic_controls()
    path = args.out_dir / MANIFEST_NAME
    selected = set(args.regimes) if args.regimes else set(REGIMES)
    rows: dict[str, dict[str, Any]] = {}
    controls: dict[str, dict[str, Any]] = {}

    def emit() -> dict[str, Any]:
        doc = build_manifest(rows, controls, meta, synthetic)
        eq.write_json_atomic(path, doc)
        return doc

    emit()  # all 8 present as not_run before anything can crash
    for name in (*CONTROLS, *REGIMES):
        if name in REGIMES and name not in selected:
            rows[name] = build_row(name, {"skipped": "not selected with --regimes"})
        elif name in REGIMES:
            rows[name] = run_unit(args, name)
        else:
            controls[name] = run_unit(args, name)
        row = rows.get(name) or controls[name]
        logger.info("%s: %s (%s)", name, row["status"], row["fallback_reason"])
        doc = emit()
    logger.info(
        "manifest %s: activated=%d declared=%d silent=%d error=%d skipped=%d controls_held=%s "
        "tier_d_pass=%s",
        path, doc["n_activated"], doc["n_declared_fallback"], doc["n_silent_fallback"],
        doc["n_error"], doc["n_skipped"], doc["controls_held"], doc["tier_d_pass"],
    )  # fmt: skip
    return 0 if doc["manifest_complete"] and doc["controls_held"] else 1


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/tier_d_ood"))
    ap.add_argument("--openmm-python", default=sys.executable, help="interpreter for the reference")
    ap.add_argument("--cpu-smoke", action="store_true", help="small systems, Reference platform")
    ap.add_argument("--regimes", nargs="+", choices=sorted(REGIMES))
    ap.add_argument("--unit-timeout-s", type=float, default=3600.0)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--worker", choices=[*REGIMES, *CONTROLS], help=argparse.SUPPRESS)
    ap.add_argument("--openmm-worker", type=Path, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.self_test:
        results = synthetic_controls()
        for name, ok in results.items():
            logger.info("%s %s", "PASS" if ok else "FAIL", name)
        return 0 if all(results.values()) else 1
    if args.openmm_worker:
        return openmm_worker(args.openmm_worker)
    args.out_dir = args.out_dir.resolve()
    if args.worker:
        from _tier_d_ood_regimes import run_regime

        obs = run_regime(args.worker, args)
        row = build_row(args.worker, obs)
        eq.write_json_atomic(args.out_dir / "units" / args.worker / "row.json", row)
        return 0
    return run_suite(args)


if __name__ == "__main__":
    sys.exit(main())
