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
import ast
import copy
import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

import equilibrate_prolix as eq  # noqa: E402  (NumPy + stdlib at import)

logger = logging.getLogger("validate_tier_d_ood")

SCHEMA_VERSION = "tier_d_ood.v2"
MANIFEST_NAME = "fast_path_activation_manifest.json"
# Step-0 relative E/F limit against OpenMM, every regime with a parity check. Triclinic and large
# box: decision D-08 (spec 3.4 says 1e-4). NPT, TIP4P-Ew, CMAP, restrained and softcore: D-09.
STEP0_EF_REL_LIMIT = 5e-4
# Limits the spec does not state, registered unchanged from
# .praxia/docs/research/261222_tier-d-tolerance-proposal.md (decision D-09). All are "<" except volume.
VIRIAL_PRESSURE_ABS_LIMIT_BAR = 88.0
CUSTOM_VJP_REL_LIMIT = 1e-5  # relative L2 against an f64 central difference (D-09, spec control C+2)
# Central-difference step (spec control C+2; its test works in Angstrom) and a second, report-only
# step that shows convergence. Waters with a pair within VJP_CUTOFF_MARGIN_NM of the unswitched cutoff
# are not sampled: a crossing inside the stencil would put a jump into the difference.
VJP_FD_STEP_NM = 1e-6
VJP_FD_STEP_CHECK_NM = 1e-5
VJP_CUTOFF_MARGIN_NM = 5e-5
VJP_N_WATERS = 4
RESUME_ENERGY_ABS_LIMIT_KJ = 1.0
RESUME_TEMPERATURE_ABS_LIMIT_K = 0.05
RESUME_VOLUME_ABS_LIMIT_NM3 = 0.0  # "=="
# D-16: resume force RMSE limit = this multiple of the largest RMSE seen when the same state is
# re-evaluated with no restore. See the sidecar for the reason.
RESUME_FORCE_NOISE_MULTIPLE = 3.0
RESUME_NOISE_REPEATS = 5  # per kind: same tile list, and tile list rebuilt
RESUME_FORCE_REL_CEILING = 1e-6  # D-20: the limit never exceeds this fraction of the RMS force
# Restraint group queries against OpenMM, relative. 1e-6 is spec 3.4; flat-bottom force is D-32.
RESTRAINT_HARMONIC_ENERGY_REL_LIMIT = 1e-6
RESTRAINT_HARMONIC_FORCE_REL_LIMIT = 1e-6
RESTRAINT_FLAT_BOTTOM_ENERGY_REL_LIMIT = 1e-6
RESTRAINT_FLAT_BOTTOM_FORCE_REL_LIMIT = 1e-5
# D-34 seeded force defects, put in the System that Prolix gets; the reference keeps the clean one.
DEFECT_CHARGE_SCALE = 1.0 + 1e-3  # every charge
DEFECT_ANCHOR_SHIFT_NM = 1e-6  # every restraint anchor, along x
# D-19: a host-path pass counts only for checks with no fast-path form (CMAP and restraint group
# queries, dU/dlambda). D-22 adds the custom_vjp gradient check. Main energy and force parity must
# come from the fast path.
HOST_ONLY_SUFFIXES = ("_group_query", "_rel_err_vs_f64_fd", "_grad_rel_err")
MAIN_PARITY_SUFFIXES = ("energy_rel_err", "force_rel_l2")
# Paths whose changes make a live checkout dirty. Run outputs and .bth/log are not code.
CODE_PATHS = ("src", "scripts", "data", "pyproject.toml", "uv.lock")
# check name -> (op, constant) that its check() call in the regimes file must use.
REGISTERED_CHECKS = {
    "virial_pressure_abs_diff_bar": ("<", "VIRIAL_PRESSURE_ABS_LIMIT_BAR"),
    "custom_vjp_grad_rel_err": ("<", "CUSTOM_VJP_REL_LIMIT"),
    "post_resume_energy_abs_diff_kj": ("<", "RESUME_ENERGY_ABS_LIMIT_KJ"),
    "post_resume_temperature_abs_diff_k": ("<", "RESUME_TEMPERATURE_ABS_LIMIT_K"),
    "post_resume_volume_abs_diff_nm3": ("==", "RESUME_VOLUME_ABS_LIMIT_NM3"),
    # limit derived at run time by resume_force_limit()
    "harmonic_energy_rel_err_group_query": ("<", "RESTRAINT_HARMONIC_ENERGY_REL_LIMIT"),
    "harmonic_force_rel_l2_group_query": ("<", "RESTRAINT_HARMONIC_FORCE_REL_LIMIT"),
    "flat_bottom_energy_rel_err_group_query": ("<", "RESTRAINT_FLAT_BOTTOM_ENERGY_REL_LIMIT"),
    "flat_bottom_force_rel_l2_group_query": ("<", "RESTRAINT_FLAT_BOTTOM_FORCE_REL_LIMIT"),
    "state_resume_force_rmse": ("<=", "resume_limit"),
    "checkpoint_resume_force_rmse": ("<=", "resume_limit"),
    # f"{label}..." names built in parity_checks
    "energy_rel_err": ("<", "STEP0_EF_REL_LIMIT"),
    "force_rel_l2": ("<", "STEP0_EF_REL_LIMIT"),
}
# Recorded, never gates: no defensible limit exists (one frame from each of two stochastic runs).
REPORT_ONLY_CHECKS = ("final_pe_rel_diff_vs_openmm",)

# The 8 regimes of spec 3.4. ``expected_status`` is what the spec states; None where it states none.
REGIMES: dict[str, dict[str, Any]] = {
    "npt_barostat": {"expected_status": "activated", "expected_reason": None},
    "triclinic_box": {"expected_status": "activated", "expected_reason": None},  # D-18
    "tip4pew_vsite": {"expected_status": None, "expected_reason": None},
    "cmap": {"expected_status": "activated", "expected_reason": None},
    "restraints": {"expected_status": "activated", "expected_reason": None},
    "large_box": {"expected_status": "activated", "expected_reason": None},
    "softcore_lambda": {"expected_status": None, "expected_reason": None},
    "checkpoint_resume": {"expected_status": None, "expected_reason": None},
}
# Live negative controls. The first two test the activation detector and may never come out as
# activated. The defect controls (D-34) test the force comparison: each named check must FAIL.
DEFECT_CONTROLS: dict[str, tuple[str, ...]] = {
    "control_defect_main_force": ("force_rel_l2",),
    "control_defect_restraint_force": (
        "harmonic_force_rel_l2_group_query",
        "flat_bottom_force_rel_l2_group_query",
    ),
}
CONTROLS = ("control_forced_jax", "control_pallas_interpret", *DEFECT_CONTROLS)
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
    """True/False, or None when unmeasured or when no threshold is registered."""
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


def is_gating(check: dict[str, Any]) -> bool:
    """False only for a finite value of a named report-only check."""
    return check.get("name") not in REPORT_ONLY_CHECKS or bool(check.get("non_finite"))


def host_pass_uncredited(check: dict[str, Any]) -> bool:
    """D-19: True if a pass of this check does not count because of the path it was measured on."""
    name = str(check.get("name"))
    if name.endswith(MAIN_PARITY_SUFFIXES):
        return check.get("path") != "fast"
    return check.get("path") == "host" and not name.endswith(HOST_ONLY_SUFFIXES)


def resume_force_limit(noise_rmse: list[float], rms_force: float) -> float | None:
    """D-16 limit from the repeat-evaluation spread, capped by D-20; None if either is unmeasured."""
    if not noise_rmse or not all(math.isfinite(v) for v in (*noise_rmse, rms_force)):
        return None
    return min(RESUME_FORCE_NOISE_MULTIPLE * max(noise_rmse), RESUME_FORCE_REL_CEILING * rms_force)


def central_difference_forces(
    energy_fn: Callable[[Any], float], pos: Any, atoms: list[int], step: float
) -> Any:
    """-dE/dx of ``atoms`` by central difference, shape (len(atoms), 3); uses energies only."""
    import numpy as np

    out = np.zeros((len(atoms), 3))
    for row, atom in enumerate(atoms):
        for axis in range(3):
            energies = []
            for sign in (+1.0, -1.0):
                moved = np.array(pos, dtype=np.float64)
                moved[atom, axis] += sign * step
                energies.append(energy_fn(moved))
            out[row, axis] = -(energies[0] - energies[1]) / (2.0 * step)
    return out


def rel_l2(value: Any, reference: Any) -> float:
    """Relative L2 difference; NaN if either side is non-finite or the reference is zero."""
    import numpy as np

    norm = float(np.linalg.norm(reference))
    if not norm > 0.0:
        return float("nan")
    return float(np.linalg.norm(np.asarray(value) - np.asarray(reference)) / norm)


def drop_vsite_share(forces: Any, sites: list[tuple[int, list[int], list[float]]]) -> Any:
    """Negative control: parent forces without what the linear virtual sites passed on to them.

    ``forces`` holds the redistributed parent forces and, on each site slot, the raw site force.
    """
    import numpy as np

    out = np.array(forces, dtype=np.float64)
    for site, parents, weights in sites:
        for parent, weight in zip(parents, weights, strict=True):
            out[parent] -= weight * out[site]
    return out


def pick_molecules(
    pos: Any,
    box_diag: Any,
    molecules: list[list[int]],
    cutoff: float,
    margin: float,
    count: int,
    seed: int = 20261222,
) -> list[int]:
    """Seeded choice of ``count`` molecules with no intermolecular pair within ``margin`` of cutoff."""
    import numpy as np

    picked: list[int] = []
    for i in np.random.default_rng(seed).permutation(len(molecules)):
        own = molecules[int(i)]
        other = np.ones(len(pos), dtype=bool)
        other[own] = False
        dr = pos[own][:, None, :] - pos[other][None, :, :]
        dr -= box_diag * np.round(dr / box_diag)
        if np.all(np.abs(np.linalg.norm(dr, axis=-1) - cutoff) > margin):
            picked.append(int(i))
        if len(picked) == count:
            return picked
    raise ValueError(f"only {len(picked)} of {count} molecules are clear of the cutoff")


def vjp_check_value(err: float | None, control_err: float | None) -> float | None:
    """Value of the gradient check: unmeasured unless the negative control exceeds the limit.

    A non-finite ``err`` is returned as it is, so that it fails.
    """
    if err is None or not math.isfinite(err):
        return err
    if control_err is None or not math.isfinite(control_err) or control_err < CUSTOM_VJP_REL_LIMIT:
        return None
    return err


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
        c["gating"] = is_gating(c)
        c["pass"] = evaluate_check(c) if c["gating"] else None
        # A failure counts on either path; a pass on the wrong path is left unmeasured (D-19).
        if c["pass"] is True and host_pass_uncredited(c):
            c["pass"] = None
            c["note"] = "not measured on the fast path"
    completed = cls["status"] in ("activated", "declared_fallback", "silent_fallback")

    def group(kind: str) -> bool | None:
        res = [c["pass"] for c in checks if c.get("kind") == kind and c["gating"]]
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
    """A detector control holds only if it failed to activate for the intended reason.

    A defect control holds only if every named force check was measured, finite, and failed.
    """
    if name in DEFECT_CONTROLS:
        if row["status"] in ("error", "skipped", "not_run"):
            return False
        by_name = {c["name"]: c for c in row["checks"]}
        return all(
            (c := by_name.get(n)) is not None
            and c["pass"] is False
            and c["value"] is not None
            and not c["non_finite"]
            for n in DEFECT_CONTROLS[name]
        )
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
    recorded = [c for r in full.values() for c in r["checks"]]
    checks = [c for c in recorded if c["gating"]]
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
        "n_checks_report_only": sum(c.get("name") in REPORT_ONLY_CHECKS for c in recorded),
        "n_checks_host_path": sum(c.get("path") == "host" for c in checks),
        "host_only_checks": ",".join(
            f"{regime}:{c['name']}"
            for regime, r in full.items()
            for c in r["checks"]
            if c.get("path") == "host"
        ),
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


def wiring_problems(source: str) -> list[str]:
    """Static check that the regimes file applies the registered limits (parsed, never imported).

    Args:
        source: text of ``_tier_d_ood_regimes.py``.

    Returns:
        One entry per ``check()`` call with the wrong op or limit, and per expected name never seen.
    """
    problems: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "check"):
            continue
        kwargs = {k.arg: k.value for k in node.keywords}
        args = dict(zip(("name", "value", "kind", "op", "threshold", "path"), node.args, strict=False)) | kwargs
        name_node = args["name"]
        if isinstance(name_node, ast.JoinedStr):
            name_node = name_node.values[-1]
        name = name_node.value if isinstance(name_node, ast.Constant) else None
        op_node, thr = args.get("op"), args.get("threshold")
        op = "<" if op_node is None else getattr(op_node, "value", None)
        unset = thr is None or (isinstance(thr, ast.Constant) and thr.value is None)
        if name in REGISTERED_CHECKS:
            seen.add(name)
            want_op, want_thr = REGISTERED_CHECKS[name]
            if op != want_op or getattr(thr, "id", None) != want_thr:
                problems.append(f"{name}: expected {want_op} {want_thr}")
        elif name in REPORT_ONLY_CHECKS:
            seen.add(name)
            if not unset:
                problems.append(f"{name}: has a threshold but none is registered")
        elif unset:
            problems.append(f"{name or ast.unparse(name_node)}: no threshold")
    expected = (*REGISTERED_CHECKS, *REPORT_ONLY_CHECKS)
    problems += [f"{name}: check() call not found" for name in expected if name not in seen]
    if "resume_limit = resume_force_limit(" not in source:
        problems.append("resume_limit is not derived by resume_force_limit()")
    return problems


def _fixture_control_rows(defect_value: float | None = 1.0, **extra: Any) -> dict[str, Any]:
    """Synthetic control rows; ``defect_value`` is what every defect control's force check reads."""
    good = {"n_jit_step_calls": 3, "jax_backend": "gpu", "interpret": False}
    obs: dict[str, dict[str, Any]] = {
        "control_forced_jax": {**good, "n_jit_step_calls": 0},
        "control_pallas_interpret": {**good, "interpret": True},
    }
    for name, checks in DEFECT_CONTROLS.items():
        rows = [
            {"name": n, "kind": "step0", "value": defect_value, "op": "<", "threshold": 1e-5,
             "path": "fast", "non_finite": defect_value is not None and math.isnan(defect_value)}
            for n in checks
        ]  # fmt: skip
        obs[name] = {**good, "checks": rows, **extra}
    return {name: build_row(name, o) for name, o in obs.items()}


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
        **{
            label: build_row("cmap", {**good, "checks": [{**ok_check, **change}]})[
                "step0_parity_pass"
            ]
            is want
            for label, change, want in (
                ("host_only_pass_counts", {"name": "x_group_query", "path": "host"}, True),
                ("dudl_host_pass_counts", {"name": "x_rel_err_vs_f64_fd", "path": "host"}, True),
                ("main_fast_pass_counts", {"name": "force_rel_l2", "path": "fast"}, True),
                ("main_host_pass_uncredited", {"name": "force_rel_l2", "path": "host"}, None),
                ("window_host_pass_uncredited", {"name": "lam0.5_energy_rel_err", "path": "host"}, None),
                ("main_no_path_uncredited", {"name": "energy_rel_err"}, None),
                ("main_host_fail_counts", {"name": "force_rel_l2", "path": "host", "value": 1.0}, False),
                ("other_host_pass_uncredited", {"name": "other", "path": "host"}, None),
            )
        },
        "resume_limit_is_three_times_max": resume_force_limit([1e-4, 2e-4], 1000.0) == 3.0 * 2e-4,
        "resume_limit_capped": resume_force_limit([1e-2], 1000.0) == 1e-6 * 1000.0,
        "resume_limit_unmeasured": resume_force_limit([], 1000.0) is None
        and resume_force_limit([float("nan")], 1000.0) is None
        and resume_force_limit([1e-4], float("nan")) is None,
        "error_row_never_passes": build_row(
            "cmap", {"error": "boom", "checks": [ok_check]}
        )["step0_parity_pass"]
        is None,
    }

    def manifest(
        overrides: dict[str, dict[str, Any]],
        drop: str | None = None,
        controls: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rows = {}
        for name in REGIMES:
            obs = {**good, "checks": [ok_check]}
            rows[name] = build_row(name, {**obs, **overrides.get(name, {})})
        if drop:
            del rows[drop]
        ctl = _fixture_control_rows() if controls is None else controls
        return build_manifest(rows, ctl, {}, {"x": True})

    missing = manifest({}, drop="large_box")
    cases["interpret_control_that_never_stepped_is_not_held"] = not control_held(
        "control_pallas_interpret", build_row("control_pallas_interpret", never_stepped)
    )
    cases["forced_jax_control_that_stepped_is_not_held"] = not control_held(
        "control_forced_jax", build_row("control_forced_jax", {**good, "interpret": True})
    )
    cases["all_good_passes"] = manifest({})["tier_d_pass"]
    nan = float("nan")
    for label, rows in (
        ("unflagged", _fixture_control_rows(0.0)),
        ("nan", _fixture_control_rows(nan)),
        ("unmeasured", _fixture_control_rows(None)),
        ("errored", _fixture_control_rows(error="boom")),
        ("skipped", _fixture_control_rows(skipped="x")),
    ):
        for name in DEFECT_CONTROLS:
            one = {**_fixture_control_rows(), name: rows[name]}
            cases[f"{label}_{name}_blocks_pass"] = not manifest({}, controls=one)["tier_d_pass"]
    for name, check_names in DEFECT_CONTROLS.items():
        without = {k: v for k, v in _fixture_control_rows().items() if k != name}
        cases[f"missing_{name}_blocks_pass"] = not manifest({}, controls=without)["tier_d_pass"]
        for dropped in check_names:  # every named check is required, not any one of them
            partial = _fixture_control_rows()
            partial[name]["checks"] = [c for c in partial[name]["checks"] if c["name"] != dropped]
            cases[f"{name}_without_{dropped}_blocks_pass"] = not manifest({}, controls=partial)[
                "tier_d_pass"
            ]
    cases["triclinic_declared_fallback_is_unmet"] = (
        manifest({"triclinic_box": {**never_stepped, "declared_reason": "triclinic_box"}})[
            "n_expectation_unmet"
        ]
        == 1
    )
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

    # D-09 limits, pinned with literals on both sides (never derived from the constant under test).
    def judged(value: float | None, op: str, threshold: float) -> bool | None:
        return evaluate_check({**ok_check, "value": value, "op": op, "threshold": threshold})

    virial = VIRIAL_PRESSURE_ABS_LIMIT_BAR
    vjp = CUSTOM_VJP_REL_LIMIT
    energy = RESUME_ENERGY_ABS_LIMIT_KJ
    temperature = RESUME_TEMPERATURE_ABS_LIMIT_K
    volume = RESUME_VOLUME_ABS_LIMIT_NM3
    for label, value, op, thr, want in (
        ("step0_just_below", 4.99e-4, "<", STEP0_EF_REL_LIMIT, True),
        ("step0_at_limit", 5e-4, "<", STEP0_EF_REL_LIMIT, False),
        ("virial_below", 87.9, "<", virial, True),
        ("virial_at_limit", 88.0, "<", virial, False),
        ("virial_c6_bias", 353.0, "<", virial, False),
        ("vjp_below", 9.95e-6, "<", vjp, True),
        ("vjp_at_limit", 1e-5, "<", vjp, False),
        ("vjp_unmeasured", None, "<", vjp, None),
        ("resume_energy_below", 0.99, "<", energy, True),
        ("resume_energy_at_limit", 1.0, "<", energy, False),
        ("resume_temperature_below", 0.0499, "<", temperature, True),
        ("resume_temperature_at_limit", 0.05, "<", temperature, False),
        ("resume_volume_equal", 0.0, "==", volume, True),
        ("resume_volume_changed", 1e-9, "==", volume, False),
        # Restraint limits, pinned on both sides; 9.97e-7 is the harmonic value seen under D-32.
        ("harmonic_energy_below", 9.97e-7, "<", RESTRAINT_HARMONIC_ENERGY_REL_LIMIT, True),
        ("harmonic_energy_at_limit", 1e-6, "<", RESTRAINT_HARMONIC_ENERGY_REL_LIMIT, False),
        ("harmonic_force_below", 9.97e-7, "<", RESTRAINT_HARMONIC_FORCE_REL_LIMIT, True),
        ("harmonic_force_at_limit", 1e-6, "<", RESTRAINT_HARMONIC_FORCE_REL_LIMIT, False),
        ("flat_energy_below", 9.97e-7, "<", RESTRAINT_FLAT_BOTTOM_ENERGY_REL_LIMIT, True),
        ("flat_energy_at_limit", 1e-6, "<", RESTRAINT_FLAT_BOTTOM_ENERGY_REL_LIMIT, False),
        ("flat_force_below", 9.9e-6, "<", RESTRAINT_FLAT_BOTTOM_FORCE_REL_LIMIT, True),
        ("flat_force_at_limit", 1e-5, "<", RESTRAINT_FLAT_BOTTOM_FORCE_REL_LIMIT, False),
        ("flat_force_anchor_shift", 3.3e-5, "<", RESTRAINT_FLAT_BOTTOM_FORCE_REL_LIMIT, False),
    ):
        cases[label] = judged(value, op, thr) is want
    over = {**ok_check, "value": 89.0, "threshold": virial}
    cases["failed_new_limit_blocks_pass"] = not manifest({"restraints": {"checks": [over]}})[
        "tier_d_pass"
    ]
    for label, extra in (
        ("unexpected_null", {**ok_check, "value": None}),
        ("unmeasured_vjp", {**ok_check, "name": "custom_vjp_grad_rel_err", "value": None}),
        ("measured_vjp_over_limit", {**ok_check, "name": "custom_vjp_grad_rel_err", "value": 1.0}),
        ("nan_report_only", {**ok_check, "name": REPORT_ONLY_CHECKS[0], "non_finite": True}),
    ):
        cases[f"{label}_blocks_pass"] = not manifest({"restraints": {"checks": [extra]}})[
            "tier_d_pass"
        ]
    cases.update(vjp_controls())
    cases.update(sidecar_reachability_controls())

    source = (HERE / "_tier_d_ood_regimes.py").read_text()
    cases["regimes_apply_registered_limits"] = not wiring_problems(source)
    for label, old, new in (
        ("dropped_limit", "threshold=VIRIAL_PRESSURE_ABS_LIMIT_BAR", "threshold=None"),
        ("wrong_op", 'op="==", threshold=RESUME_VOLUME', "threshold=RESUME_VOLUME"),
        ("dropped_parity_limit", "threshold=STEP0_EF_REL_LIMIT", "threshold=None"),
        ("invented_limit", '"continuity"))  # no limit', '"continuity", threshold=1.0))  # no limit'),
        (
            "harmonic_force_with_flat_limit",
            "threshold=RESTRAINT_HARMONIC_FORCE_REL_LIMIT",
            "threshold=RESTRAINT_FLAT_BOTTOM_FORCE_REL_LIMIT",
        ),
        ("literal_restraint_limit", "threshold=RESTRAINT_FLAT_BOTTOM_FORCE_REL_LIMIT", "threshold=1e-4"),
    ):
        mutated = source.replace(old, new)
        cases[f"wiring_catches_{label}"] = mutated != source and bool(wiring_problems(mutated))
    return {k: bool(v) for k, v in cases.items()}


def vjp_controls() -> dict[str, bool]:
    """The gradient comparator on a NumPy system with a massless linear site and a known gradient."""
    import numpy as np

    parents, weights = [0, 1, 2], [0.8, 0.1, 0.1]
    charge = np.array([0.4, 0.4, 0.2, -1.0])
    anchor = np.array([0.9, 0.7, 0.5])

    def place(pos: Any) -> Any:
        full = np.array(pos, dtype=np.float64)
        full[3] = sum(w * full[p] for p, w in zip(parents, weights, strict=True))
        return full

    def energy(pos: Any) -> float:
        return float(np.sum(charge / np.linalg.norm(place(pos) - anchor, axis=1)))

    pos = place(np.array([[0.1, 0.0, 0.0], [0.2, 0.1, 0.0], [0.0, 0.2, 0.1], [0.0, 0.0, 0.0]]))
    dr = pos - anchor
    raw = charge[:, None] * dr / np.linalg.norm(dr, axis=1)[:, None] ** 3
    good = raw.copy()
    for p, w in zip(parents, weights, strict=True):
        good[p] += w * raw[3]
    fd = central_difference_forces(energy, pos, parents, VJP_FD_STEP_NM)
    good_err = rel_l2(good[parents], fd)
    control_err = rel_l2(drop_vsite_share(good, [(3, parents, weights)])[parents], fd)
    scaled_err = rel_l2(good[parents] * (1.0 + 2e-5), fd)

    # Molecule 0 has a partner exactly at the cutoff (through the periodic boundary); molecule 2 not.
    sites = np.array([[0.1, 0.0, 0.0], [2.2, 0.0, 0.0], [0.1, 1.5, 1.5]])
    box = np.array([3.0, 3.0, 3.0])
    molecules = [[0], [1], [2]]
    clear = pick_molecules(sites, box, molecules, 0.9, VJP_CUTOFF_MARGIN_NM, 1)
    try:
        pick_molecules(sites, box, molecules, 0.9, VJP_CUTOFF_MARGIN_NM, 2)
        too_many_raises = False
    except ValueError:
        too_many_raises = True
    nan = float("nan")
    return {
        "vjp_correct_gradient_passes": good_err < CUSTOM_VJP_REL_LIMIT,
        "vjp_no_redistribution_is_caught": control_err > CUSTOM_VJP_REL_LIMIT,
        "vjp_scaled_gradient_is_caught": scaled_err > CUSTOM_VJP_REL_LIMIT,
        "vjp_zero_reference_is_nan": math.isnan(rel_l2(good, np.zeros_like(good))),
        "vjp_value_kept_when_control_rejected": vjp_check_value(1e-7, 0.5) == 1e-7,
        "vjp_value_null_when_control_not_rejected": vjp_check_value(1e-7, 1e-7) is None
        and vjp_check_value(1e-7, nan) is None
        and vjp_check_value(1e-7, None) is None,
        "vjp_nan_error_is_not_hidden": math.isnan(vjp_check_value(nan, nan) or 0.0),
        "vjp_pick_avoids_cutoff_pairs": clear == [2] and too_many_raises,
    }


# One entry per check() the regimes file emits: (name, kind, path) with the real names.
_FIXTURE_CHECKS: dict[str, tuple[tuple[str, str, str | None], ...]] = {
    "npt_barostat": (
        ("virial_pressure_abs_diff_bar", "step0", None),
        ("mean_pressure_bar_finite", "continuity", None),
        ("mean_density_g_cm3_finite", "continuity", None),
    ),
    "triclinic_box": (),
    "tip4pew_vsite": (
        ("nan_velocity_components_with_com_removal", "regime", None),
        ("final_pe_rel_diff_vs_openmm", "continuity", None),
        ("custom_vjp_grad_rel_err", "regime", "host"),
    ),
    "cmap": (("delta_e_cmap_kcal_mol_group_query", "step0", "host"),),
    "restraints": (
        ("harmonic_energy_rel_err_group_query", "step0", "host"),
        ("harmonic_force_rel_l2_group_query", "step0", "host"),
        ("flat_bottom_energy_rel_err_group_query", "step0", "host"),
        ("flat_bottom_force_rel_l2_group_query", "step0", "host"),
    ),
    "large_box": (("tile_pair_capacity_not_reached", "regime", None),),
    "softcore_lambda": (("lam0.5_dudl_lambda_q_rel_err_vs_f64_fd", "regime", "host"),),
    "checkpoint_resume": (
        ("state_resume_force_rmse", "step0", None),
        ("checkpoint_resume_force_rmse", "step0", None),
        ("post_warmup_compiles", "regime", None),
        ("post_resume_energy_abs_diff_kj", "continuity", None),
        ("post_resume_temperature_abs_diff_k", "continuity", None),
        ("post_resume_volume_abs_diff_nm3", "continuity", None),
    ),
}
_COMMON_CHECKS = (
    ("energy_rel_err", "step0", "fast"),
    ("force_rel_l2", "step0", "fast"),
    ("finite_state_after_steps", "continuity", None),
)


def emitted_check_names(source: str) -> set[str]:
    """Literal name (or literal tail of an f-string name) of every check() call in the source."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = getattr(node.func, "id", None)
        if func in ("check", "finite_after_stepping"):
            name = node.args[0 if func == "check" else 1]
            if isinstance(name, ast.JoinedStr):
                name = name.values[-1]
            if isinstance(name, ast.Constant):
                names.add(name.value)
    return names


def outcome_of(sidecar: dict[str, Any], doc: dict[str, Any]) -> str:
    """Name of the sidecar outcome a manifest lands in, using the sidecar's own SQL conditions."""
    cols = {k: v for k, v in doc.items() if v is None or isinstance(v, (bool, int, float, str))}
    outcomes = sidecar["outcomes"]
    with sqlite3.connect(":memory:") as db:
        db.execute(f"CREATE TABLE m ({', '.join(cols)})")
        db.execute(f"INSERT INTO m VALUES ({', '.join('?' * len(cols))})", list(cols.values()))
        hits = [
            name
            for name, o in outcomes.items()
            if not o["is_residual"]
            and db.execute(f"SELECT 1 FROM m WHERE {o['condition']}").fetchone()
        ]
    if len(hits) > 1:
        return "ambiguous:" + ",".join(hits)
    return hits[0] if hits else next(n for n, o in outcomes.items() if o["is_residual"])


def sidecar_reachability_controls() -> dict[str, bool]:
    """Show with the real sidecar conditions that pass and fail can both be reached."""
    sidecar = tomllib.loads((HERE / "validate_tier_d_ood.bth.toml").read_text())
    meta = {
        "cpu_smoke": False, "openmm_platform": "CUDA", "git_sha": "0" * 40, "git_dirty": False,
    }  # fmt: skip
    good = {"n_jit_step_calls": 3, "jax_backend": "gpu", "interpret": False}

    def doc(
        change: dict[str, Any] | None = None, defect_value: float = 1.0, **meta_change: Any
    ) -> dict[str, Any]:
        rows = {}
        for regime, specific in _FIXTURE_CHECKS.items():
            checks = []
            for name, kind, path in (*_COMMON_CHECKS, *specific):
                value = (change or {}).get(name, 0.0)
                checks.append(
                    {"name": name, "kind": kind, "path": path, "value": value, "op": "<=",
                     "threshold": None if name in REPORT_ONLY_CHECKS else 1.0}  # fmt: skip
                )
            rows[regime] = build_row(regime, {**good, "checks": checks})
        ctl = _fixture_control_rows(defect_value)
        return build_manifest(rows, ctl, {**meta, **meta_change}, {"x": True})

    emitted = emitted_check_names((HERE / "_tier_d_ood_regimes.py").read_text())
    fixture = [n for t in (*_FIXTURE_CHECKS.values(), _COMMON_CHECKS) for n, _, _ in t]
    host_fail = {"harmonic_force_rel_l2_group_query": 2.0}
    return {
        "fixture_names_match_regimes_file": bool(emitted)
        and all(any(f.endswith(tail) for f in fixture) for tail in emitted)
        and all(any(f.endswith(tail) for tail in emitted) for f in fixture),
        "outcome_pass_reachable": outcome_of(sidecar, doc()) == "pass",
        "outcome_host_vjp_failure_counts": outcome_of(
            sidecar, doc({"custom_vjp_grad_rel_err": 2.0})
        )
        == "fail",
        "outcome_unmeasured_vjp_cannot_pass": outcome_of(
            sidecar, doc({"custom_vjp_grad_rel_err": None})
        )
        == "invalid_or_incomplete",
        "outcome_fail_reachable": outcome_of(sidecar, doc(host_fail)) == "fail",
        "outcome_unflagged_defect_is_residual": all(
            outcome_of(sidecar, doc(c, defect_value=0.0)) == "invalid_or_incomplete"
            for c in (None, host_fail)
        ),
        "outcome_unknown_sha_is_residual": all(
            outcome_of(sidecar, doc(c, git_sha="unknown")) == "invalid_or_incomplete"
            for c in (None, host_fail)
        ),
        "outcome_dirty_tree_is_residual": all(
            outcome_of(sidecar, doc(c, git_dirty=True)) == "invalid_or_incomplete"
            for c in (None, host_fail)
        ),
        "outcome_unexpected_null_is_residual": outcome_of(
            sidecar, doc({"post_warmup_compiles": None})
        )
        == "invalid_or_incomplete",
    }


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


def code_provenance(root: Path = ROOT) -> dict[str, Any]:
    """Commit identity of the code being run, and where that identity came from.

    With a live checkout, ``git_dirty`` is measured over ``CODE_PATHS``. With ``PROLIX_GIT_SHA`` or
    ``.git_sha`` it is what the writer asserted (a ``-dirty`` suffix). With neither it is True:
    the tree was not shown to be clean.
    """
    from openmm_cuda_guard import resolve_git_provenance

    def git(*argv: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), *argv], capture_output=True, text=True, timeout=30,
                check=False,
            )  # fmt: skip
        except (OSError, subprocess.TimeoutExpired):
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    if head:
        status = git("status", "--porcelain", "--", *CODE_PATHS)
        sha, dirty, source = head, status is None or bool(status), "git"
    else:
        sha, dirty = resolve_git_provenance(root)
        env = any(
            os.environ.get(k, "").strip() not in ("", "unknown")
            for k in ("PROLIX_GIT_SHA", "XTRAX_GIT_SHA")
        )
        source = "none" if sha == "unknown" else ("env" if env else "file")
        dirty = dirty or source == "none"
    return {
        "git_sha": sha, "git_dirty": dirty, "git_sha_source": source,
        "src_tree_sha256": eq.source_tree_sha256(),
    }  # fmt: skip


def run_suite(args: argparse.Namespace) -> int:
    provenance = code_provenance()
    if not args.cpu_smoke and provenance["git_sha"] == "unknown":
        logger.error("no git SHA: set PROLIX_GIT_SHA or write %s before a GPU run", ROOT / ".git_sha")
        return 2
    meta = {
        "cpu_smoke": args.cpu_smoke,
        "openmm_platform": "Reference" if args.cpu_smoke else "CUDA",
        **provenance,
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
