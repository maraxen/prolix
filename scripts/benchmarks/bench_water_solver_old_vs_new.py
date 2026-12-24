"""Pre-registered comparison of the Horn and reference-SHAKE water constraints (D-11, D-13, debt 4071).

Spec: ``.praxia/docs/specs/261223_water-solver-old-vs-new-prereg.md`` (r2). The thresholds and the
outcome rules are in the sidecar ``bench_water_solver_old_vs_new.bth.toml``; ``decide`` mirrors them
and ``--self-test`` checks that the two agree.

Arms: ``H`` (horn), ``S`` (reference_shake), ``N`` (S with momenta scaled by ``exp(-g*dt)``).

Stages (``--stage``, comma separated): ``s0`` GPU compile gate and named tests; ``s1`` droplet on the
four compiled paths; ``s1p`` droplet, pure-JAX CPU; ``s2`` 512-water PME box; ``s3a`` DHFR primary
(runs the Horn pilot first); ``s3b`` DHFR descriptive, including the unfused cell; ``s3c`` DHFR
Langevin; ``s3d`` DHFR single; ``s4`` routing and speed through ``EnsemblePlan.run``; ``aggregate``.
Every invocation writes the full result over whatever units are finished in ``--unit-dir``, so an
incomplete set lands in the residual outcome (or ``unsafe`` through ``shake_broken``).

Resume (FR-11): each unit runs in its own process group with its own timeout and writes
``<unit>.npz`` then a stamp. It is reused only if the input sha256 and artifact sha256 both match.
A unit that did not finish leaves ``<unit>.fail.json`` with its kind. Only ``crash`` (an exit that
is not a timeout, a kill signal or a harness check) counts as a compile or launch failure. A
non-finite trajectory is a finished unit with ``finite`` false, not a failed one.

``--aggregate`` recomputes each unit's input sha with the environment and GPU model recorded in that
unit, so it can run outside the job that produced it; code, lock and fixtures are read from the
current tree. Reuse during a stage run always uses the current environment.

``--self-test`` uses numpy only (no jax import). ``--smoke`` runs every selected unit briefly.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fcntl
import importlib.metadata
import importlib.util
import io
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.benchmarks import bench_water_constraint_4071 as w4071  # noqa: E402
from scripts.benchmarks.openmm_cuda_guard import resolve_git_provenance  # noqa: E402

logger = logging.getLogger("water_solver_old_vs_new")

SCRIPT = Path(__file__).resolve()
SIDECAR = SCRIPT.with_name(SCRIPT.stem + ".bth.toml")
TEST_FILE = "tests/physics/test_water_position_solver.py"
SCHEMA_VERSION = "water_solver_old_vs_new_v1"

# --- Registered constants (spec FR-5 to FR-10, decision D-13) -----------------------------------
DELTA = 0.005  # kcal/(mol ns dof), DHFR band, minimum gain and S3a damping
DELTA_S1 = 0.001  # S1 damping control
SPEED_MAX = 1.05
TEMP_MARGIN_K = 1.0
TEMPERATURE_K = 300.0
NEG_RATIO_LO, NEG_RATIO_HI = 0.5, 1.5
ROUTE_MIN_A = 1e-6
DRIFT_DISCARD_PS = 5.0
SAMPLE_FS = 100.0
KB = w4071.KB
KT = KB * TEMPERATURE_K
MASS_O, MASS_H = w4071.MASS_O, w4071.MASS_H
ROH, RHH = 0.9572, 1.5139
MISSING = w4071.MISSING
SHAKE, HORN = "reference_shake", "horn"
SOLVER = {"H": HORN, "S": SHAKE, "N": SHAKE}
PATHS = ("hybrid", "f64int", "fltflt", "single")
BOND_TOL = {"hybrid": 1e-6, "f64int": 1e-6, "fltflt": 1e-6, "pure": 1e-6, "single": 5e-5}
VEL_FLOOR = {"f64int": 1e-8, "pure": 1e-8, "hybrid": 1e-6, "fltflt": 1e-6, "single": 1e-4}
# Predicted DHFR H - S at 1 fs if water drift adds by degrees of freedom (FR-9).
PREDICTED_H_MINUS_S = -0.099 * 42138 / 48381

# --- Systems ------------------------------------------------------------------------------------
N_DROPLET, DROPLET_SEEDS = 32, 16
BOX_WATERS, BOX_EDGE, BOX_GRID = 512, 24.83, 32
DHFR_ATOMS, DHFR_WATERS, DHFR_SOLUTE_CONS, DHFR_GRID = 23558, 7023, 1221, 60
CUTOFF, PME_ORDER, SKIN, BOX_PME_ALPHA = 9.0, 4, 2.0, 0.34
N_DOF = {
    "droplet": 6 * N_DROPLET,
    "box": 3 * 3 * BOX_WATERS - 3 * BOX_WATERS - 3,
    "dhfr": 3 * DHFR_ATOMS - 3 * DHFR_WATERS - DHFR_SOLUTE_CONS - 3,
}
PILOT_SEEDS = (100, 101, 102, 103)  # never used again

STAGES = ("s0", "s1", "s1p", "s2", "s3a", "s3b", "s3c", "s3d", "s4")
S0_TESTS = (
    "test_settle_positions_option_matches_reference_and_old_bond_directions",
    "test_face_straddling_waters_match_unwrapped",
    "test_vec3_precision_modes",
    "test_kernel_matches_helper_composition_at_gamma_zero",
    "test_fltflt_kernel_path_receives_option",
    "test_stated_convergence_bound",
    "test_unconverged_water_is_non_finite_not_silently_wrong",
    "test_degenerate_reference_is_reported",
    "test_every_kernel_call_site_passes_the_option",
    "test_every_compiled_runner_key_includes_the_solver",
    "test_compiled_kernel_call_sites_honour_option",
)
GPU_TEST = "test_compiled_kernel_call_sites_honour_option"

EXIT_HARNESS, EXIT_SATURATED = 3, 4
KILL_CODES = (-signal.SIGKILL, -signal.SIGTERM, -signal.SIGINT, -signal.SIGHUP)
UNIT_TIMEOUT_S = 7200.0
FLTFLT_ALLOWANCE_S = 3600.0
S1P_TIMEOUT_S = 14400.0
TEST_TIMEOUT_S = 3600.0
WALL_MARGIN = 0.8
JOB_GROUPS = (("s0",), ("s1", "s1p", "s2"), ("s3a",), ("s3b", "s3c", "s3d", "s4"))

# Two-sided 90% Student t (one-sided 0.95), index = degrees of freedom. FR-7 temperature interval.
_T95 = (
    math.nan, 6.313752, 2.919986, 2.353363, 2.131847, 2.015048, 1.943180, 1.894579, 1.859548,
    1.833113, 1.812461, 1.795885, 1.782288, 1.770933, 1.761310, 1.753050, 1.745884, 1.739607,
    1.734064, 1.729133, 1.724718, 1.720743, 1.717144, 1.713872, 1.710882, 1.708141, 1.705618,
    1.703288, 1.701131, 1.699127, 1.697261, 1.695519,
)  # fmt: skip


class HarnessError(RuntimeError):
    """A broken harness or environment. Never counts as a solver compile or launch failure."""


class SaturatedError(HarnessError):
    """The tile-pair count reached ``max_pairs``."""


# ================================================================================================
# Statistics and diagnostics (numpy only)
# ================================================================================================


def mean_ci90(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and two-sided 90% t interval. NaN triple if fewer than 2 or any non-finite value."""
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    if n < 2 or n - 1 >= len(_T95) or not np.all(np.isfinite(v)):
        return math.nan, math.nan, math.nan
    m = float(v.mean())
    half = _T95[n - 1] * float(v.std(ddof=1)) / math.sqrt(n)
    return m, m - half, m + half


def pilot_n(sd: float) -> tuple[int, bool]:
    """FR-5: smallest n in [8, 24] with half width <= delta/2, else 24 and underpowered."""
    if math.isfinite(sd):
        for n in range(8, 25):
            if w4071._T975[n - 1] * math.sqrt(2.0) * sd / math.sqrt(n) <= DELTA / 2.0:
                return n, False
    return 24, True


def min_image(d: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    """Orthorhombic minimum image; identity without a box."""
    return d if box is None else d - box * np.round(d / box)


def water_errors(
    x: np.ndarray, p: np.ndarray, waters: np.ndarray, box: np.ndarray | None
) -> tuple[float, float]:
    """Max bond-length error (A) and max velocity residual along bonds (A per AKMA time unit)."""
    bond = vres = 0.0
    masses = (MASS_O, MASS_H, MASS_H)
    for (i, j), length in (((0, 1), ROH), ((0, 2), ROH), ((1, 2), RHH)):
        a, b = waters[:, i], waters[:, j]
        r = min_image(x[b] - x[a], box)
        d = np.linalg.norm(r, axis=-1)
        bond = float(np.maximum(bond, np.max(np.abs(d - length))))  # NaN propagates
        dv = p[b] / masses[j] - p[a] / masses[i]
        vres = float(np.maximum(vres, np.max(np.abs(np.sum(r / d[:, None] * dv, axis=-1)))))
    return bond, vres


def solute_error(
    x: np.ndarray, pairs: np.ndarray, lengths: np.ndarray, box: np.ndarray | None
) -> float:
    """Max solute constraint length error (A); 0 without constraints."""
    if len(pairs) == 0:
        return 0.0
    r = min_image(x[pairs[:, 1]] - x[pairs[:, 0]], box)
    return float(np.max(np.abs(np.linalg.norm(r, axis=-1) - lengths)))


def temperatures(
    p: np.ndarray, masses: np.ndarray, waters: np.ndarray, n_solute_cons: int, n_dof: int
) -> np.ndarray:
    """``[total, water translational, water rotational, solute]`` temperatures in K."""
    ke_atom = 0.5 * np.sum(p * p, axis=-1) / masses
    total = 2.0 * float(ke_atom.sum()) / (n_dof * KB)
    n_w = len(waters)
    p_com = p[waters].sum(axis=1)
    ke_t = float(np.sum(0.5 * np.sum(p_com**2, axis=-1) / (MASS_O + 2 * MASS_H)))
    ke_w = float(ke_atom[waters].sum())
    n_solute = len(masses) - 3 * n_w
    solute = math.nan
    if n_solute:
        solute = 2.0 * (float(ke_atom.sum()) - ke_w) / ((3 * n_solute - n_solute_cons) * KB)
    return np.array(
        [total, 2.0 * ke_t / (3 * n_w * KB), 2.0 * (ke_w - ke_t) / (3 * n_w * KB), solute]
    )


def stressed_momentum(
    x: np.ndarray, waters: np.ndarray, masses: np.ndarray, box: np.ndarray | None,
    half_dt: float, angle: float, noise: float, seed: int = 11,
) -> np.ndarray:  # fmt: skip
    """FR-6 control state: momenta of a rigid rotation of ``angle`` rad per half drift.

    ``p = m * (angle * axis x r)/h`` about each water's COM, plus a non-rigid displacement of
    standard deviation ``noise`` A per atom. Non-water momenta are zero.
    """
    rng = np.random.default_rng(seed)
    o = x[waters[:, :1]]
    q = min_image(x[waters] - o, box)
    m = masses[waters][..., None]
    rel = q - np.sum(m * q, axis=1, keepdims=True) / np.sum(m, axis=1, keepdims=True)
    axis = rng.normal(size=(len(waters), 1, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    disp = angle * np.cross(axis, rel) + noise * rng.normal(size=rel.shape)
    p = np.zeros_like(x)
    p[waters] = m * disp / half_dt
    return p


def max_dist(a: np.ndarray, b: np.ndarray, box: np.ndarray | None) -> float:
    """Largest absolute coordinate difference. NaN propagates."""
    return float(np.max(np.abs(min_image(np.asarray(a) - np.asarray(b), box))))


def evaluate_controls(
    out: dict[str, np.ndarray], ref_h: np.ndarray, ref_s: np.ndarray, tol: float,
    box: np.ndarray | None, periodic: bool,
) -> dict[str, Any]:  # fmt: skip
    """FR-6 checks from the positions of the control runs.

    ``out``: ``HH``, ``SS``, ``MIS`` (cell labelled S, both sites horn) from a chunk of length 1;
    ``L_SS``, ``L_SH`` (inner site horn), ``L_HS`` (first site horn), ``L_HH``, ``L_HH2`` from a
    chunk of length 2. For periodic cells the Horn/SHAKE difference is between compiled outputs.
    """
    other_s = out["HH"] if periodic else ref_h
    other_h = out["SS"] if periodic else ref_s

    def active(x: np.ndarray, ref: np.ndarray, other: np.ndarray) -> bool:
        return bool(max_dist(x, ref, box) <= tol and max_dist(x, other, box) >= 10 * tol)

    loop_finite = all(np.all(np.isfinite(out[k])) for k in ("L_SS", "L_SH", "L_HS", "L_HH", "L_HH2"))
    threshold = max(tol, 10 * max_dist(out["L_HH"], out["L_HH2"], box))
    d_inner = max_dist(out["L_SS"], out["L_SH"], box)
    d_first = max_dist(out["L_SS"], out["L_HS"], box)
    loop_ok = bool(loop_finite and d_inner > threshold and d_first > threshold)
    return {
        "active_s": active(out["SS"], ref_s, other_s) and loop_ok,
        "active_h": active(out["HH"], ref_h, other_h),
        # Periodic: MIS repeats the HH computation, so its distance from ``other_s`` is 0 by
        # construction; the check that can fail is the distance from the SHAKE reference.
        "misroute_tripped": (
            bool(max_dist(out["MIS"], ref_s, box) > tol)
            if periodic
            else not active(out["MIS"], ref_s, other_s)
        ),
        "loop_ok": loop_ok,
        "dist_s_ref": max_dist(out["SS"], ref_s, box),
        "dist_h_ref": max_dist(out["HH"], ref_h, box),
        "dist_s_h": max_dist(out["SS"], other_s, box),
        "loop_inner": d_inner,
        "loop_first": d_first,
        "loop_threshold": threshold,
    }


# ================================================================================================
# Plan
# ================================================================================================


def cell_key(u: dict[str, Any]) -> str:
    fused = "" if u.get("fused", True) else "_unfused"
    return f"{u['stage']}_{u['path']}_g{u['gamma']:g}_dt{u['dt']:g}{fused}"


def plan_units(n_dhfr: int, smoke: bool) -> dict[str, dict[str, Any]]:
    """Every unit in execution order: controls before the trajectories of their cell."""
    units: dict[str, dict[str, Any]] = {}

    def add(name: str, **u: Any) -> str:
        if name not in units:
            timeout = u.pop("timeout", UNIT_TIMEOUT_S)
            if u.get("path") == "fltflt":
                timeout += FLTFLT_ALLOWANCE_S
            units[name] = {"name": name, "smoke": smoke, "timeout": timeout, "deps": [], **u}
        return name

    equil_ps = 0.5 if smoke else 20.0

    def ps_of(full: float) -> float:
        return 0.5 if smoke else full

    def ic(system: str, seed: int, stage: str) -> str:
        if system == "droplet":
            seeds, name = list(range(DROPLET_SEEDS)), "ic_droplet"
        else:
            seeds, name = [seed], f"ic_{system}_s{seed}"
        return add(name, kind="ic", stage=stage, system=system, path="hybrid", gamma=1.0, dt=1.0,
                   seeds=seeds, equil_ps=equil_ps)  # fmt: skip

    def control(stage: str, system: str, path: str, gamma: float, dt: float,
                fused: bool = True) -> None:  # fmt: skip
        deps = [ic(system, 0, stage)]
        if system == "droplet":
            deps.append(add("ref_s1", kind="ref_s1", stage=stage, system=system, cpu=True,
                            dts=[0.5, 1.0, 2.0], deps=list(deps)))  # fmt: skip
        u = {"stage": stage, "path": path, "gamma": gamma, "dt": dt, "fused": fused}
        add("ctl_" + cell_key(u), kind="control", system=system, deps=deps, **u)

    def traj(stage: str, system: str, path: str, gamma: float, dt: float, arm: str,
             seeds: list[int], ps: float, fused: bool = True, discard_ps: float = 0.0,
             delta: float = 0.0) -> None:  # fmt: skip
        u = {"stage": stage, "path": path, "gamma": gamma, "dt": dt, "fused": fused}
        groups = [seeds] if system == "droplet" else [[s] for s in seeds]
        for group in groups:
            suffix = "" if system == "droplet" else f"_s{group[0]}"
            add(f"traj_{cell_key(u)}_{arm}{suffix}", kind="traj", system=system, arm=arm,
                seeds=group, ps=ps, discard_ps=discard_ps, delta=delta,
                deps=[ic(system, group[0], stage)], **u)  # fmt: skip

    # s0
    for path in PATHS:
        for arm in ("H", "S"):
            add(f"s0c_{path}_{arm}", kind="s0_compile", stage="s0", system="droplet", path=path,
                arm=arm, gamma=0.0, dt=1.0)  # fmt: skip
    for test in S0_TESTS:
        add(f"s0t_{test}", kind="s0_test", stage="s0", test=test,
            timeout=2 * TEST_TIMEOUT_S + 600 if test == GPU_TEST else TEST_TIMEOUT_S + 600)  # fmt: skip
    # s1: droplet, all paths
    droplet = list(range(DROPLET_SEEDS))
    for path in PATHS:
        for dt in (0.5, 1.0, 2.0):
            control("s1", "droplet", path, 0.0, dt)
            arms = ["H", "S"] + (["N"] if dt == 1.0 and path in ("f64int", "hybrid") else [])
            for arm in arms:
                traj("s1", "droplet", path, 0.0, dt, arm, droplet, ps_of(200.0),
                     delta=DELTA_S1 if arm == "N" else 0.0)  # fmt: skip
    # s1p: pure JAX on CPU
    for gamma, dt in ((0.0, 0.5), (10.0, 1.0)):
        for arm in ("H", "S"):
            add(f"s1p_g{gamma:g}_dt{dt:g}_{arm}", kind="s1p", stage="s1p", system="droplet",
                path="pure", gamma=gamma, dt=dt, arm=arm, cpu=True, seeds=droplet, ps=ps_of(50.0),
                timeout=S1P_TIMEOUT_S, deps=[ic("droplet", 0, "s1p")])  # fmt: skip
    # s2: water box
    box_seeds = [0] if smoke else list(range(8))
    for path in ("hybrid", "f64int"):
        for dt in (1.0, 2.0):
            control("s2", "box", path, 0.0, dt)
            for arm in ("H", "S"):
                traj("s2", "box", path, 0.0, dt, arm, box_seeds, ps_of(100.0))
    # s3a: DHFR primary, pilot first
    n = 1 if smoke else n_dhfr
    for dt in (1.0, 2.0):
        control("s3a", "dhfr", "hybrid", 0.0, dt)
    for dt in (1.0, 2.0):
        traj("pilot", "dhfr", "hybrid", 0.0, dt, "H", list(PILOT_SEEDS[: 1 if smoke else 4]),
             ps_of(100.0))  # fmt: skip
    for dt in (1.0, 2.0):
        for arm in ("H", "S", "N"):
            traj("s3a", "dhfr", "hybrid", 0.0, dt, arm, list(range(n)), ps_of(100.0),
                 delta=DELTA if arm == "N" else 0.0)  # fmt: skip
    # s3b: descriptive, plus the unfused cell of FR-4
    four = [0] if smoke else [0, 1, 2, 3]
    for path, dt, fused in (("hybrid", 0.5, True), ("f64int", 1.0, True), ("hybrid", 1.0, False)):
        control("s3b", "dhfr", path, 0.0, dt, fused)
        for arm in ("H", "S"):
            traj("s3b", "dhfr", path, 0.0, dt, arm, four, ps_of(100.0), fused)
    # s3c: Langevin
    for gamma in (1.0, 10.0):
        control("s3c", "dhfr", "hybrid", gamma, 2.0)
        for arm in ("H", "S"):
            traj("s3c", "dhfr", "hybrid", gamma, 2.0, arm, [0] if smoke else list(range(8)),
                 ps_of(100.0), discard_ps=ps_of(20.0))  # fmt: skip
    # s3d: single, safety only
    control("s3d", "dhfr", "single", 0.0, 2.0)
    for arm in ("H", "S"):
        traj("s3d", "dhfr", "single", 0.0, 2.0, arm, four, ps_of(100.0))
    # s4: public API
    for kind, n_steps in (("s4_route", 10), ("s4_speed", 100 if smoke else 5000)):
        add(kind, kind=kind, stage="s4", system="dhfr", path="hybrid", gamma=1.0, dt=2.0,
            n_steps=n_steps, seeds=[0], deps=[ic("dhfr", 0, "s4")])  # fmt: skip
    return units


def stage_units(units: dict[str, dict[str, Any]], stages: set[str]) -> list[str]:
    """Names owned by the selected stages, in plan order (dependencies are added by ``ensure``)."""
    wanted = set(stages) | ({"pilot"} if "s3a" in stages else set())
    names = [n for n, u in units.items() if u["stage"] in wanted]
    if "s3a" in stages:  # shared equilibrated states are first declared by earlier stages
        names += [d for n in names for d in units[n]["deps"] if d not in names]
    return list(dict.fromkeys(names))


def required_units(units: dict[str, dict[str, Any]], stages: tuple[str, ...]) -> set[str]:
    """Units of ``stages`` with all their dependencies (completeness of a flag)."""
    out: set[str] = set()
    todo = stage_units(units, set(stages))
    while todo:
        name = todo.pop()
        if name not in out:
            out.add(name)
            todo.extend(units[name]["deps"])
    return out


# ================================================================================================
# Aggregation and decision (numpy only)
# ================================================================================================


def _cells(units: dict[str, dict[str, Any]]) -> dict[tuple[str, str], list[str]]:
    cells: dict[tuple[str, str], list[str]] = {}
    for name, u in units.items():
        if u["kind"] == "traj":
            cells.setdefault((cell_key(u), u["arm"]), []).append(name)
        elif u["kind"] == "s1p":
            cells.setdefault((cell_key(u), u["arm"]), []).append(name)
        elif u["kind"] == "s0_compile":
            cells.setdefault((f"s0_{u['path']}", u["arm"]), []).append(name)
    return cells


def _max_of(results: dict[str, dict[str, Any]], names: list[str], key: str) -> float:
    vals = [float(np.max(results[n][key])) for n in names if n in results]
    return float(np.max(vals)) if vals else math.nan


def _finite(results: dict[str, dict[str, Any]], name: str) -> bool:
    return bool(np.all(results[name]["finite"]))


def horn_passes(
    results: dict[str, dict[str, Any]], failures: dict[str, str], names: list[str], path: str
) -> bool:
    """H passes a cell: something finished, nothing crashed, every finished unit meets FR-8."""
    done = [n for n in names if n in results]
    return bool(
        done
        and not any(failures.get(n) == "crash" for n in names)
        and all(_finite(results, n) for n in done)
        and _max_of(results, done, "bond") <= BOND_TOL[path]
    )


def shake_violates(
    results: dict[str, dict[str, Any]], s_names: list[str], h_names: list[str], path: str
) -> bool:
    """A finished S unit goes non-finite or misses FR-8 (FR-8's rules are relative to H)."""
    tol = BOND_TOL[path]
    h_vres = _max_of(results, h_names, "vres")
    h_cons = _max_of(results, h_names, "cons")
    for name in s_names:
        if name not in results:
            continue
        if not _finite(results, name):
            return True
        if not float(np.max(results[name]["bond"])) <= tol:
            return True
        vres = float(np.max(results[name]["vres"]))
        if vres > 2 * h_vres and vres > VEL_FLOOR[path]:
            return True
        cons = float(np.max(results[name]["cons"]))
        if cons > 2 * h_cons and cons > tol:
            return True
    return False


def _series(
    results: dict[str, dict[str, Any]], names: list[str], key: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(t_ps, values (samples, seeds, ...))`` over all seeds of a cell, or None if incomplete."""
    if not names or any(n not in results or not _finite(results, n) for n in names):
        return None
    t = np.asarray(results[names[0]]["t_ps"])
    if any(len(results[n]["t_ps"]) != len(t) for n in names):
        return None
    return t, np.concatenate([np.asarray(results[n][key]) for n in names], axis=1)


def _slopes(
    results: dict[str, dict[str, Any]], names: list[str], n_dof: int, smoke: bool, half: int = 0
) -> np.ndarray | None:
    """Per-seed drift over the fitted window (``half`` 1 or 2 takes one half of it)."""
    s = _series(results, names, "etot")
    if s is None:
        return None
    t, e = s
    mask = t >= (0.0 if smoke else DRIFT_DISCARD_PS)
    t, e = t[mask], e[mask]
    if half:
        mid = 0.5 * (t[0] + t[-1])
        keep = t <= mid if half == 1 else t >= mid
        t, e = t[keep], e[keep]
    if len(t) < 2:
        return None
    return w4071.drift_per_seed(t, e, n_dof)


def cell_table(
    units: dict[str, dict[str, Any]], results: dict[str, dict[str, Any]], smoke: bool
) -> list[dict[str, Any]]:
    """One descriptive record per cell and arm (FR-7 half slopes, S1, S3b). Gates nothing."""
    table = []
    for (cell, arm), names in _cells(units).items():
        done = [n for n in names if n in results]
        unit = units[names[0]]
        metas = [json.loads(str(results[n]["meta"])) for n in done if "meta" in results[n]]
        times = [float(m["s_per_step"]) for m in metas if m.get("s_per_step") is not None]
        row: dict[str, Any] = {
            "cell": cell, "arm": arm, "n_units": len(names), "n_done": len(done),
            "n_seeds": sum(np.asarray(results[n]["bond"]).size for n in done),
            "finite": bool(done) and all(_finite(results, n) for n in done),
            "max_bond_A": _max_of(results, done, "bond"), "max_vres": _max_of(results, done, "vres"),
            "max_cons_A": _max_of(results, done, "cons"),
            "s_per_step": float(np.mean(times)) if times else None,
        }  # fmt: skip
        if unit["kind"] == "traj" and unit["gamma"] == 0:
            n_dof = N_DOF[unit["system"]]
            full = _slopes(results, names, n_dof, smoke)
            m, lo, hi = w4071.mean_ci(full) if full is not None else (math.nan,) * 3
            row.update(drift_mean=m, drift_ci_lo=lo, drift_ci_hi=hi)
            for half in (1, 2):
                sl = _slopes(results, names, n_dof, smoke, half=half)
                row[f"drift_half{half}_mean"] = math.nan if sl is None else float(sl.mean())
        table.append(row)
    return table


def aggregate(
    units: dict[str, dict[str, Any]], results: dict[str, dict[str, Any]],
    failures: dict[str, str], smoke: bool,
) -> dict[str, Any]:  # fmt: skip
    """All flags and numbers of FR-5 to FR-10 from finished units. Pure numpy."""
    r: dict[str, Any] = {"smoke": smoke}
    cells = _cells(units)

    def complete(stages: tuple[str, ...]) -> bool:
        return required_units(units, stages) <= set(results)

    # --- shake_broken and FR-8 -----------------------------------------------------------------
    broken: list[str] = []
    meets: dict[str, bool] = {}
    horn_ok = True
    for (cell, arm), names in cells.items():
        if arm == "H":
            path = units[names[0]]["path"]
            done = [n for n in names if n in results]
            ok = all(_finite(results, n) for n in done) and (
                not done or _max_of(results, done, "bond") <= BOND_TOL[path]
            )
            horn_ok = horn_ok and ok
        if arm != "S" or cell.startswith("pilot"):
            continue
        h_names = cells.get((cell, "H"), [])
        path = units[names[0]]["path"]
        h_pass = horn_passes(results, failures, h_names, path)
        violates = shake_violates(results, names, h_names, path)
        if h_pass and (violates or any(failures.get(n) == "crash" for n in names)):
            broken.append(cell)
        meets[cell] = h_pass and not violates and all(n in results for n in names + h_names)
    r["shake_broken"] = bool(broken)
    r["shake_broken_cells"] = broken
    r["horn_constraints_ok"] = bool(horn_ok)

    # --- FR-6 controls --------------------------------------------------------------------------
    checks: dict[str, tuple[bool, bool]] = {}  # stage -> (active ok, misroute tripped)
    for stage in ("s1", "s2", "s3a", "s3b", "s3c", "s3d"):
        ctl = [n for n, u in units.items() if u["kind"] == "control" and u["stage"] == stage]
        done = all(n in results for n in ctl)
        checks[stage] = (
            done and all(bool(results[n]["active_s"]) and bool(results[n]["active_h"]) for n in ctl),
            done and all(bool(results[n]["misroute_tripped"]) for n in ctl),
        )
    r["active_checks_ok"] = all(a for a, _ in checks.values())
    r["misroute_tripped"] = all(m for _, m in checks.values())

    # --- damping controls (arm N) ---------------------------------------------------------------
    def damping(cell: str, system: str, delta: float, tag: str) -> bool:
        s = _slopes(results, cells.get((cell, "S"), []), N_DOF[system], smoke)
        n = _slopes(results, cells.get((cell, "N"), []), N_DOF[system], smoke)
        if s is None or n is None or len(s) != len(n):
            r.update({f"nms_{tag}_mean": None, f"nms_{tag}_ci_lo": None, f"nms_{tag}_ci_hi": None,
                      f"nms_{tag}_ratio": None})  # fmt: skip
            return False
        m, lo, hi = w4071.mean_ci(n - s)
        ratio = m / -delta
        r.update({f"nms_{tag}_mean": m, f"nms_{tag}_ci_lo": lo, f"nms_{tag}_ci_hi": hi,
                  f"nms_{tag}_ratio": ratio})  # fmt: skip
        return bool(hi < 0 and NEG_RATIO_LO <= ratio <= NEG_RATIO_HI)

    s1_damp = [damping(f"s1_{p}_g0_dt1", "droplet", DELTA_S1, f"s1_{p}") for p in ("f64int", "hybrid")]
    s3_damp = [damping(f"s3a_hybrid_g0_dt{d}", "dhfr", DELTA, f"s3a_dt{d}") for d in (1, 2)]
    r["damping_controls_ok"] = all(s1_damp) and all(s3_damp)

    # --- FR-7 drift at S3a ----------------------------------------------------------------------
    nonlinear = False
    for d in (1, 2):
        cell = f"s3a_hybrid_g0_dt{d}"
        sl = {a: _slopes(results, cells.get((cell, a), []), N_DOF["dhfr"], smoke) for a in "HSN"}
        for arm in "HS":
            m, lo, hi = w4071.mean_ci(sl[arm]) if sl[arm] is not None else (math.nan,) * 3
            key = f"drift_{arm}_dt{d}"
            r[f"{key}_mean"], r[f"{key}_ci_lo"], r[f"{key}_ci_hi"] = m, lo, hi
        r[f"shake_dt{d}_ci_lo"], r[f"shake_dt{d}_ci_hi"] = r[f"drift_S_dt{d}_ci_lo"], r[f"drift_S_dt{d}_ci_hi"]
        h, s = sl["H"], sl["S"]
        m, lo, hi = math.nan, math.nan, math.nan
        if h is not None and s is not None and len(h) == len(s):
            m, lo, hi = w4071.mean_ci(np.abs(h) - np.abs(s))
        r[f"gain_dt{d}_mean"], r[f"gain_dt{d}_ci_lo"], r[f"gain_dt{d}_ci_hi"] = m, lo, hi
        for arm in "HSN":
            names = cells.get((cell, arm), [])
            a = _slopes(results, names, N_DOF["dhfr"], smoke, half=1)
            b = _slopes(results, names, N_DOF["dhfr"], smoke, half=2)
            if a is not None and b is not None:
                nonlinear = nonlinear or abs(float(a.mean() - b.mean())) > DELTA
    r["nonlinear_drift"] = bool(nonlinear)
    diff1 = r["drift_H_dt1_mean"] - r["drift_S_dt1_mean"]
    r["water_share_explained"] = diff1 / PREDICTED_H_MINUS_S

    # --- temperature at S3c ---------------------------------------------------------------------
    bounds: dict[str, tuple[float, float]] = {}
    for gamma in (1, 10):
        cell = f"s3c_hybrid_g{gamma}_dt2"
        series = {a: _series(results, cells.get((cell, a), []), "temps") for a in "HS"}
        means = {a: None if v is None else v[1].mean(axis=0) for a, v in series.items()}
        for col, label in enumerate(("total", "water_trans", "water_rot", "solute")):
            for arm in "HS":
                mm = means[arm]
                r[f"temp_{label}_{arm}_g{gamma}"] = None if mm is None else float(mm[:, col].mean())
            m, lo, hi = math.nan, math.nan, math.nan
            h, s = means["H"], means["S"]
            if h is not None and s is not None and len(h) == len(s):
                m, lo, hi = mean_ci90(
                    np.abs(s[:, col] - TEMPERATURE_K) - np.abs(h[:, col] - TEMPERATURE_K)
                )
            r[f"tdist_{label}_g{gamma}_mean"] = m
            r[f"tdist_{label}_g{gamma}_ci_lo"], r[f"tdist_{label}_g{gamma}_ci_hi"] = lo, hi
            if gamma == 1:
                bounds[label] = (lo, hi)
    r["temp_ok"] = all(bounds[k][1] < TEMP_MARGIN_K for k in ("total", "water_rot"))
    r["temp_bad"] = any(bounds[k][0] > TEMP_MARGIN_K for k in ("total", "water_rot"))

    # --- S1p routing ----------------------------------------------------------------------------
    s1p_route = True
    for gamma, dt in ((0, 0.5), (10, 1)):
        h, s = f"s1p_g{gamma}_dt{dt:g}_H", f"s1p_g{gamma}_dt{dt:g}_S"
        ok = h in results and s in results
        s1p_route = s1p_route and ok and max_dist(results[s]["x_final"], results[h]["x_final"], None) > ROUTE_MIN_A
    r["s1p_routing_ok"] = bool(s1p_route)

    # --- S4 -------------------------------------------------------------------------------------
    route = results.get("s4_route")
    route_ok = False
    r["routing_dist_s_h"] = r["routing_dist_h_h"] = None
    r["plan_water_position_solver"] = ""
    if route is not None:
        d_sh, d_hh = float(route["dist_s_h"]), float(route["dist_h_h"])
        r["routing_dist_s_h"], r["routing_dist_h_h"] = d_sh, d_hh
        r["plan_water_position_solver"] = str(route["plan_solvers"])
        route_ok = bool(np.all(route["finite"]) and d_sh > 10 * d_hh and d_sh > ROUTE_MIN_A)
    r["routing_check_ok"] = route_ok
    speed = results.get("s4_speed")
    ratio = hi = math.nan
    s4_h_ok = False
    if speed is not None:
        tol = BOND_TOL["hybrid"]
        s4_h_ok = bool(speed["finite_h"]) and float(speed["bond_h"]) <= tol
        if s4_h_ok and not (bool(speed["finite_s"]) and float(speed["bond_s"]) <= tol):
            broken.append("s4_speed")
            r["shake_broken"] = True
    if speed is not None and bool(speed["finite_h"]) and bool(speed["finite_s"]):
        blocks = np.asarray(speed["ms_s"]).mean(axis=1) / np.asarray(speed["ms_h"]).mean(axis=1)
        ratio, _, hi = w4071.mean_ci(blocks)
    r["speed_ratio"], r["speed_ratio_hi"] = ratio, hi

    # --- the three flags ------------------------------------------------------------------------
    tests = [f"s0t_{t}" for t in S0_TESTS]
    tests_ok = all(n in results for n in tests)
    for t in S0_TESTS:
        res = results.get(f"s0t_{t}")
        if res is None:
            continue
        want = 2 if t == GPU_TEST else 1
        tests_ok = tests_ok and bool(
            int(res["failed"]) == 0 and int(res["passed"]) >= want
            and (t != GPU_TEST or int(res["skipped"]) == 0)
        )
    r["s0_tests_ok"] = bool(tests_ok)

    def h_within(stages: tuple[str, ...]) -> bool:
        names = [n for n, u in units.items() if u["kind"] == "traj" and u["stage"] in stages and u["arm"] == "H"]
        return all(
            n in results and _finite(results, n)
            and float(np.max(results[n]["bond"])) <= BOND_TOL[units[n]["path"]]
            for n in names
        )

    speed_ok = math.isfinite(hi)
    gains_ok = all(math.isfinite(r[f"gain_dt{d}_ci_hi"]) for d in (1, 2))  # implied; guards MISSING
    r["controls_ok"] = bool(
        tests_ok and h_within(("s3a", "s3c")) and checks["s3a"][0] and checks["s3a"][1]
        and checks["s3c"][0] and checks["s3c"][1] and all(s3_damp) and route_ok and s4_h_ok and speed_ok
        and gains_ok and complete(("s3a", "s3c", "s4"))
    )
    side = ("s1", "s1p", "s2", "s3d")
    r["secondary_ok"] = bool(
        complete(side)
        and all(ok for cell, ok in meets.items() if cell.split("_")[0] in side)
        and all(checks[s][0] and checks[s][1] for s in ("s1", "s2", "s3b", "s3d"))
        and all(s1_damp) and s1p_route
    )
    r["unsafe"] = bool(
        r["shake_broken"]
        or (r["controls_ok"] and (r["temp_bad"] or any(r[f"gain_dt{d}_ci_hi"] < -DELTA for d in (1, 2))))
    )
    r["cells"] = cell_table(units, results, smoke)
    r["planned_cells"] = len(units)
    r["completed_cells"] = len(set(results) & set(units))
    return r


def decide(r: dict[str, Any]) -> str:
    """Outcome name. Mirrors the sidecar ``[outcomes]``; conditions are mutually exclusive."""

    def num(key: str) -> float:
        v = r.get(key)
        return math.nan if v is None else float(v)

    if r.get("smoke"):
        return "inconclusive_or_invalid"
    if r["unsafe"]:
        return "unsafe"
    if not (r["controls_ok"] and r["temp_ok"]):
        return "inconclusive_or_invalid"
    gain_all = all(num(f"gain_dt{d}_ci_lo") > DELTA for d in (1, 2))
    within = all(num(f"shake_dt{d}_ci_lo") >= -DELTA and num(f"shake_dt{d}_ci_hi") <= DELTA for d in (1, 2))
    outside = any(num(f"shake_dt{d}_ci_lo") > DELTA or num(f"shake_dt{d}_ci_hi") < -DELTA for d in (1, 2))
    if gain_all and within and r["secondary_ok"]:
        return "adopt_candidate" if num("speed_ratio_hi") <= SPEED_MAX else "improves_too_slow"
    if gain_all and outside:
        return "improves_floor_remains"
    if all(num(f"gain_dt{d}_ci_lo") >= -DELTA and num(f"gain_dt{d}_ci_hi") <= DELTA for d in (1, 2)):
        return "equivalent"
    return "inconclusive_or_invalid"


def finalize(r: dict[str, Any]) -> dict[str, Any]:
    """Verdict, then JSON-safe values with the missing sentinel."""
    r = w4071._json_safe(r)
    r["verdict"] = decide(r)
    return w4071.fill_missing(r)


# ================================================================================================
# Persistence and unit execution
# ================================================================================================


def _sha_file(path: Path) -> str:
    return w4071._sha256(path.read_bytes())


_CODE_CACHE: dict[str, str] = {}


def code_digests() -> dict[str, str]:
    """sha256 of src/prolix, the harness and its repository imports, uv.lock and the fixtures."""
    if not _CODE_CACHE:
        files = [p for p in (ROOT / "src" / "prolix").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        files += [ROOT / rel for rel in (
            "scripts/benchmarks/bench_water_solver_old_vs_new.py",
            "scripts/benchmarks/bench_water_constraint_4071.py",
            "scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py",
            "scripts/benchmarks/openmm_cuda_guard.py",
            "scripts/experiments/bench_dhfr_parity.py",
            "uv.lock",
            "data/pdb/dhfr_jac_benchmark.pdb",
            "data/pdb/dhfr_jac_benchmark_system.xml",
            TEST_FILE,
            "tests/conftest.py",
            "tests/physics/conftest.py",
        )]  # fmt: skip
        spec = importlib.util.find_spec("proxide")  # no import: the parent never loads jax
        if spec is not None and spec.origin:
            assets = Path(spec.origin).parent / "assets"
            files += sorted(assets.rglob("protein.ff14SB.xml"))
        for p in sorted(files):
            key = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name
            _CODE_CACHE[key] = _sha_file(p) if p.is_file() else "absent"
    return _CODE_CACHE


def hashed_env(env: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in sorted(env.items()) if k.startswith(("PROLIX_", "JAX_")) or k == "XLA_FLAGS"}


def unit_input_sha(
    unit: dict[str, Any], dep_shas: dict[str, str], env: dict[str, str], gpu: str
) -> str:
    payload = {
        "unit": {k: v for k, v in unit.items() if k != "timeout"},
        "deps": dep_shas,
        "code": code_digests(),
        "jax": importlib.metadata.version("jax"),
        "jaxlib": importlib.metadata.version("jaxlib"),
        # PROLIX_ROOT is only the checkout path (_common_env.sh); hashing it would block resume.
        "env": {k: v for k, v in hashed_env(env).items() if k != "PROLIX_ROOT"},
        "gpu": gpu,
    }
    return w4071._sha256(json.dumps(payload, sort_keys=True).encode())


def gpu_model() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return "none"
    return out.splitlines()[0] if out else "none"


def check_parent_env(env: dict[str, str]) -> None:
    """FR-2 / FR-4: these must be unset; only f64int units set PROLIX_BAOAB_F64_INTERNAL."""
    bad = [k for k in (
        "PROLIX_BAOAB_ACCUMULATOR", "PROLIX_BAOAB_F64_INTERNAL", "PROLIX_FFI_NONBONDED",
        "PROLIX_FFI_SPME",
    ) if k in env]  # fmt: skip
    if bad:
        raise SystemExit(f"unset these before running: {', '.join(bad)}")


def child_env(unit: dict[str, Any], base: dict[str, str]) -> dict[str, str]:
    env = dict(base)
    if unit.get("path") == "f64int":
        env["PROLIX_BAOAB_F64_INTERNAL"] = "1"
    if unit.get("cpu"):
        env["JAX_PLATFORMS"] = "cpu"
    return env


def classify_exit(code: int) -> str:
    if code == 0:
        return "ok"
    if code == EXIT_HARNESS:
        return "harness"
    if code == EXIT_SATURATED:
        return "saturated"
    if code in KILL_CODES:
        return "killed"
    return "crash"


def run_child(cmd: list[str], env: dict[str, str], timeout_s: float) -> str:
    """Run one unit in its own process group; kill the group on timeout."""
    proc = subprocess.Popen(cmd, env=env, cwd=ROOT, start_new_session=True)
    try:
        return classify_exit(proc.wait(timeout=timeout_s))
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return "timeout"


class Store:
    """Unit directory: stamped results, failure records and resume."""

    def __init__(
        self, unit_dir: Path, units: dict[str, dict[str, Any]], env: dict[str, str], gpu: str,
        runner: Callable[[list[str], dict[str, str], float], str] = run_child,
    ) -> None:  # fmt: skip
        self.dir, self.units, self.env, self.gpu, self.runner = unit_dir, units, env, gpu, runner
        self.reused: list[str] = []
        self.failed: list[str] = []
        self.done: dict[str, str] = {}  # name -> artifact sha256, this invocation

    def ensure(self, name: str) -> str | None:
        """Artifact sha256 of a finished unit, running it (after its deps) if needed."""
        if name in self.done:
            return self.done[name]
        unit = self.units[name]
        deps = {d: self.ensure(d) for d in unit["deps"]}
        if any(v is None for v in deps.values()):
            return None
        env = child_env(unit, self.env)
        sha = unit_input_sha(unit, {k: str(v) for k, v in deps.items()}, env, self.gpu)
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / f".{name}.lock").open("w") as lock:  # concurrent jobs share the eq states
            fcntl.flock(lock, fcntl.LOCK_EX)
            found = w4071._load_unit(self.dir, name, sha)
            if found is not None:
                self.reused.append(f"{name} from {self.dir / (name + '.npz')}")
            else:
                spec = {**unit, "record_env": hashed_env(env), "record_gpu": self.gpu}
                cmd = [sys.executable, str(SCRIPT), "--unit", json.dumps(spec),
                       "--unit-dir", str(self.dir), "--input-sha", sha]  # fmt: skip
                logger.info("running unit %s", name)
                t0 = time.perf_counter()
                kind = self.runner(cmd, env, unit["timeout"])
                wall = time.perf_counter() - t0
                found = w4071._load_unit(self.dir, name, sha) if kind == "ok" else None
                if found is None:
                    kind = "harness" if kind == "ok" else kind
                    logger.error("unit %s failed: %s", name, kind)
                    self.failed.append(f"{name} {kind}")
                    record = {"input_sha256": sha, "kind": kind, "env": hashed_env(env), "gpu": self.gpu}
                    w4071._atomic_write(self.dir / f"{name}.fail.json", json.dumps(record).encode())
                    return None
                (self.dir / f"{name}.fail.json").unlink(missing_ok=True)
                record = json.dumps({"seconds": wall}).encode()
                w4071._atomic_write(self.dir / f"{name}.wall.json", record)
        self.done[name] = found[1]
        return found[1]


def load_units(
    unit_dir: Path, units: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, str], list[dict[str, str]], list[str]]:
    """Valid results, valid failure kinds, their recorded metadata and stale unit names."""
    results: dict[str, dict[str, Any]] = {}
    failures: dict[str, str] = {}
    shas: dict[str, str] = {}
    metas: list[dict[str, str]] = []
    stale: list[str] = []
    order: list[str] = []
    seen: set[str] = set()

    def visit(name: str) -> None:
        if name not in seen:
            seen.add(name)
            for dep in units[name]["deps"]:
                visit(dep)
            order.append(name)

    for name in units:
        visit(name)
    for name in order:
        unit = units[name]
        if any(d not in shas for d in unit["deps"]):
            continue
        dep_shas = {d: shas[d] for d in unit["deps"]}
        data, fail = unit_dir / f"{name}.npz", unit_dir / f"{name}.fail.json"
        if data.is_file():
            try:
                with np.load(io.BytesIO(data.read_bytes())) as z:
                    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
            except (ValueError, EOFError, zipfile.BadZipFile):
                stale.append(name)
                continue
            sha = unit_input_sha(unit, dep_shas, meta.get("env", {}), meta.get("gpu", ""))
            found = w4071._load_unit(unit_dir, name, sha)
            if found is not None:
                results[name], shas[name] = found
                metas.append(meta)
                continue
            stale.append(name)
        if fail.is_file():
            rec = json.loads(fail.read_text())
            if rec["input_sha256"] == unit_input_sha(unit, dep_shas, rec["env"], rec["gpu"]):
                failures[name] = rec["kind"]
    return results, failures, metas, stale


# ================================================================================================
# Unit processes (jax is imported only below this line, inside functions)
# ================================================================================================


def _init_jax(unit: dict[str, Any]) -> Any:
    """Import jax with x64, check the backend, and check the path's environment."""
    import jax

    jax.config.update("jax_enable_x64", True)
    backend = jax.default_backend()
    want = "cpu" if unit.get("cpu") else "gpu"
    if backend != want:
        raise HarnessError(f"backend is {backend!r}, need {want!r}")
    flag = os.environ.get("PROLIX_BAOAB_F64_INTERNAL")
    if flag != ("1" if unit.get("path") == "f64int" else None):
        raise HarnessError(f"PROLIX_BAOAB_F64_INTERNAL={flag!r} for path {unit.get('path')!r}")
    return jax


def _droplet_engine(jax: Any) -> dict[str, Any]:
    """The 4071 energy, force, lattice helpers. ``_build_engine`` overwrites env vars: restore."""
    jax.devices()  # bring the backend up before _build_engine sets JAX_PLATFORMS=cpu
    saved = dict(os.environ)
    backend = jax.default_backend()
    eng = w4071._build_engine(N_DROPLET)
    os.environ.clear()
    os.environ.update(saved)
    if jax.default_backend() != backend:
        raise HarnessError("backend changed while building the droplet energy")
    return eng


def path_settings(path: str) -> dict[str, Any]:
    """Kernel arguments per path (FR-2)."""
    return {
        "bits": 32 if path == "single" else 64,
        "f64_acc": path in ("hybrid", "f64int"),
        "acc_mode": "fltflt" if path == "fltflt" else None,
    }


def resolved_flags(path: str) -> dict[str, Any]:
    """Resolve the accumulator and recompute the kernel's local float32 flags; assert them."""
    from prolix.physics import settle

    cfg = path_settings(path)
    use_f64, use_fltflt = settle._resolve_baoab_accumulator_mode(cfg["f64_acc"], cfg["acc_mode"])
    internal = os.environ.get("PROLIX_BAOAB_F64_INTERNAL", "0") != "1"
    f64_state = cfg["bits"] == 64
    f32_math = f64_state and not use_f64 and internal
    hybrid_math = f64_state and internal
    got = (use_f64, use_fltflt, f32_math, hybrid_math)
    want = {
        "hybrid": (True, False, False, True),
        "f64int": (True, False, False, False),
        "single": (False, False, False, False),
    }.get(path)
    if (want is not None and got != want) or (path == "fltflt" and not use_fltflt):
        raise HarnessError(f"path {path}: resolved flags {got}")
    return {"use_f64_acc": use_f64, "use_fltflt_acc": use_fltflt, "use_f32_math": f32_math,
            "use_hybrid_f32_math": hybrid_math}  # fmt: skip


def step_keys(jax: Any, keys: Any, step: Any) -> Any:
    return jax.vmap(lambda k: jax.random.fold_in(k, step))(keys)


class Droplet:
    """``B`` replicas of the restrained 32-water droplet through the compiled batch kernels."""

    box: np.ndarray | None = None

    def __init__(self, jax: Any, path: str) -> None:
        import jax.numpy as jnp

        self.jax, self.jnp, self.path = jax, jnp, path
        self.cfg = path_settings(path)
        self.eng = _droplet_engine(jax)
        self.dtype = jnp.float32 if self.cfg["bits"] == 32 else jnp.float64
        self.n = 3 * N_DROPLET
        self.waters = np.arange(self.n).reshape(N_DROPLET, 3)
        self.masses = np.tile([MASS_O, MASS_H, MASS_H], N_DROPLET)
        self.cons_pairs = np.zeros((0, 2), dtype=np.int64)
        self.cons_lengths = np.zeros(0)
        self.n_dof = N_DOF["droplet"]
        self.max_pairs = 0

    def _force(self, x: Any, force_scale: Any) -> Any:
        f = self.eng["force"](x.reshape(x.shape[0], N_DROPLET, 3, 3)).reshape(x.shape)
        return f.astype(self.dtype) * force_scale

    def init(self, x: np.ndarray, p: np.ndarray, seeds: list[int], dt: float, kT: float,
             force_scale: float) -> dict[str, Any]:  # fmt: skip
        """``x``, ``p`` are (B, N, 3)."""
        jax, jnp = self.jax, self.jnp
        b = x.shape[0]
        xj, pj = jnp.asarray(x, dtype=self.dtype), jnp.asarray(p, dtype=self.dtype)
        return {
            "x": xj, "p": pj, "f": self._force(xj, jnp.asarray(force_scale, dtype=self.dtype)),
            "xlo": jnp.zeros(xj.shape, dtype=jnp.float32),
            "plo": jnp.zeros(pj.shape, dtype=jnp.float32),
            "dt": jnp.full((b,), dt, dtype=self.dtype), "kT": jnp.full((b,), kT, dtype=self.dtype),
            "keys": jnp.stack([jax.random.PRNGKey(s) for s in seeds]),
            "step": jnp.asarray(0, dtype=jnp.int32), "n_pairs_max": jnp.asarray(0, dtype=jnp.int32),
        }  # fmt: skip

    def _topology(self, b: int) -> tuple[Any, Any, Any]:
        jnp = self.jnp
        mass = jnp.broadcast_to(jnp.asarray(self.masses, dtype=self.dtype), (b, self.n))
        wi = jnp.broadcast_to(jnp.asarray(self.waters, dtype=jnp.int32), (b, N_DROPLET, 3))
        return mass, wi, jnp.ones((b, N_DROPLET), dtype=jnp.int32)

    def pre(self, c: dict[str, Any], gamma: float, water_position_solver: str,
            fuse: bool) -> dict[str, Any]:  # fmt: skip
        from prolix.physics import settle

        b = c["x"].shape[0]
        mass, wi, wm = self._topology(b)
        # With float64 state the kernel ignores the lo words passed in (settle.py
        # _split_state_to_fltflt_soa), so no lo-word carry is exercised.
        fltflt = self.path == "fltflt"
        in_batched = (True, True, True, True, True, True, True, False, True, True)
        lo: dict[str, Any] = {}
        if fltflt:
            in_batched += (True, True)
            lo = {"positions_lo": c["xlo"], "momentum_lo": c["plo"], "return_lo_accumulators": True}
        out = settle._pallas_baoab_pre_force_batch(
            b, in_batched, c["x"], c["p"], c["f"], mass, step_keys(self.jax, c["keys"], c["step"]),
            wi,
            wm,
            None,  # ty: ignore[invalid-argument-type]  # open boundary
            c["dt"], c["kT"], gamma, ROH, RHH, MASS_O, MASS_H, False, True, False,
            f64_accumulators=self.cfg["f64_acc"], accumulator_mode=self.cfg["acc_mode"],
            fuse_prev_post=fuse, water_position_solver=water_position_solver, **lo,
        )  # fmt: skip
        new = {**c, "x": out[0], "p": out[1], "step": c["step"] + 1}
        if fltflt:
            new.update(xlo=out[2], plo=out[3])
        return new

    def damp(self, c: dict[str, Any], damping: Any) -> dict[str, Any]:
        return {**c, "p": c["p"] * damping.astype(self.dtype), "plo": c["plo"] * damping.astype(self.jnp.float32)}

    def refresh(self, c: dict[str, Any]) -> dict[str, Any]:
        return c

    def force(self, c: dict[str, Any], force_scale: Any) -> dict[str, Any]:
        return {**c, "f": self._force(c["x"], force_scale.astype(self.dtype))}

    def post(self, c: dict[str, Any]) -> dict[str, Any]:
        from prolix.physics import settle

        b = c["x"].shape[0]
        mass, wi, wm = self._topology(b)
        fltflt = self.path == "fltflt"
        in_batched = (True,) * 7
        lo: dict[str, Any] = {}
        if fltflt:
            in_batched += (True, True)
            lo = {"positions_lo": c["xlo"], "momentum_lo": c["plo"], "return_lo_accumulators": True}
        out = settle._pallas_baoab_post_force_batch(
            b, in_batched, c["x"], c["p"], c["f"], mass, wi, wm, c["dt"], MASS_O, MASS_H, False,
            f64_accumulators=self.cfg["f64_acc"], accumulator_mode=self.cfg["acc_mode"], **lo,
        )  # fmt: skip
        if fltflt:
            return {**c, "p": out[0], "plo": out[1]}
        return {**c, "p": out}

    def energy(self, c: dict[str, Any]) -> Any:
        x = c["x"].reshape(c["x"].shape[0], N_DROPLET, 3, 3)
        return self.eng["energy"](x)

    def host(self, c: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(c["x"], dtype=np.float64), np.asarray(c["p"], dtype=np.float64)


def make_knobs(path: str, grid: int, solver: str) -> Any:
    from prolix.knob_surface import (
        ConstraintControls,
        KnobSurface,
        NonbondedControls,
        ThermostatControls,
    )

    return KnobSurface(
        thermostat=ThermostatControls(cmm_frequency=0),
        nonbonded=NonbondedControls(
            nonbonded_method="pme", cutoff_angstrom=CUTOFF, pme_grid_dims=(grid, grid, grid),
            pme_order=PME_ORDER, dispersion_correction=False,
        ),
        constraints=ConstraintControls(water_position_solver=solver),
    )  # fmt: skip


def water_box_geometry() -> np.ndarray:
    """512 rigid waters on an 8x8x8 lattice with one seeded set of orientations, (512, 3, 3)."""
    grid = (np.arange(8) + 0.5) * BOX_EDGE / 8
    centres = np.array(np.meshgrid(grid, grid, grid, indexing="ij")).reshape(3, -1).T
    q = np.random.default_rng(4000).normal(size=(BOX_WATERS, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    ).transpose(2, 0, 1)
    return centres[:, None, :] + np.einsum("wij,aj->wai", rot, w4071._template(ROH, RHH))


def water_box_bundle() -> Any:
    import dataclasses
    from types import SimpleNamespace

    import jax.numpy as jnp

    from prolix.physics.neighbor_list import ExclusionSpec
    from prolix.physics.system import make_bundle_from_system
    from prolix.physics.water_models import WaterModelType, get_water_params

    tip = get_water_params(WaterModelType.TIP3P)
    n = 3 * BOX_WATERS
    o = 3 * np.arange(BOX_WATERS)
    pairs = np.concatenate([np.stack([o + i, o + j], axis=1) for i, j in ((0, 1), (0, 2), (1, 2))])
    empty = jnp.zeros((0,), dtype=jnp.float32)
    ns = SimpleNamespace(
        positions=jnp.asarray(water_box_geometry().reshape(n, 3), dtype=jnp.float64),
        box_size=jnp.full((3,), BOX_EDGE, dtype=jnp.float64),
        masses=jnp.asarray(np.tile([MASS_O, MASS_H, MASS_H], BOX_WATERS)),
        charges=jnp.asarray(np.tile([tip.charge_O, tip.charge_H, tip.charge_H], BOX_WATERS)),
        sigmas=jnp.asarray(np.tile([tip.sigma_O, 1.0, 1.0], BOX_WATERS)),
        epsilons=jnp.asarray(np.tile([tip.epsilon_O, 0.0, 0.0], BOX_WATERS)),
        bonds=jnp.zeros((0, 2), dtype=jnp.int32), bond_params=jnp.zeros((0, 2)),
        angles=jnp.zeros((0, 3), dtype=jnp.int32), angle_params=jnp.zeros((0, 2)),
        dihedrals=jnp.zeros((0, 4), dtype=jnp.int32), dihedral_params=jnp.zeros((0, 4, 3)),
        impropers=jnp.zeros((0, 4), dtype=jnp.int32), improper_params=jnp.zeros((0, 4, 3)),
        water_indices=jnp.asarray(np.arange(n).reshape(-1, 3), dtype=jnp.int32),
        pme_alpha=BOX_PME_ALPHA, nonbonded_cutoff=CUTOFF,
    )  # fmt: skip
    exclusions = ExclusionSpec(
        idx_12_13=jnp.asarray(pairs, dtype=jnp.int32), idx_14=jnp.zeros((0, 2), dtype=jnp.int32),
        scale_14_elec=1.0 / 1.2, scale_14_vdw=0.5, n_atoms=n,
        exception_pairs=jnp.zeros((0, 2), dtype=jnp.int32), exception_sigmas=empty,
        exception_epsilons=empty, exception_chargeprods=empty,
    )  # fmt: skip
    bundle = make_bundle_from_system(
        ns, boundary_condition="periodic", exclusion_spec=exclusions, use_size_buckets=False
    )
    return dataclasses.replace(bundle, box=jnp.diag(ns.box_size))


def dhfr_bundle(path: str) -> Any:
    """The lever4 DHFR bundle (float32 for ``single``), with the FR-4 fixture counts asserted."""
    from scripts.benchmarks import bench_lever4_ensemble_nve_and_mps as lever4

    loaded = lever4._init_jax_and_dhfr_bundle()
    bun = loaded[6] if path == "single" else loaded[7]
    counts = (int(bun.n_atoms), int(np.sum(np.asarray(bun.water_mask))),
              int(np.sum(np.asarray(bun.constraint_mask))))  # fmt: skip
    if counts != (DHFR_ATOMS, DHFR_WATERS, DHFR_SOLUTE_CONS):
        raise HarnessError(f"DHFR (atoms, waters, solute constraints) = {counts}")
    return bun


class Periodic:
    """One replica of the water box or DHFR: Morton tiles, PME, half-skin rebuilds (FR-4)."""

    def __init__(self, jax: Any, system: str, path: str, solver: str) -> None:
        import jax.numpy as jnp

        from prolix.api.ensemble_plan import EnsemblePlan
        from prolix.physics.pallas_tile_pairs import precompute_dedup_excl_edges
        from prolix.physics.settle import build_baoab_soa_static_plan

        self.jax, self.jnp, self.path = jax, jnp, path
        self.cfg = path_settings(path)
        if system == "box":
            bun, grid = water_box_bundle(), BOX_GRID
        else:
            bun, grid = dhfr_bundle(path), DHFR_GRID
        self.bundle = bun
        precision = "single" if path == "single" else "mixed"
        plan = EnsemblePlan.from_bundles(
            [bun], use_pallas=True, use_pallas_pme=True, nonbonded_engine="morton_tile_pairs",
            precision=precision, backend="pallas", knob_surface=make_knobs(path, grid, solver),
        )  # fmt: skip
        entry = plan._build_morton_soa_runner(
            [bun], integration_prefix=None, gamma=0.0, nl_update_every=20, nb_cfg=None
        )
        self.entry = entry
        self.dtype = entry["state_dtype"]
        if self.dtype != (jnp.float32 if path == "single" else jnp.float64):
            raise HarnessError(f"runner state dtype {self.dtype} for path {path}")
        self.n = int(entry["N"])
        self.n_act, self.n_act_pad = int(entry["n_act"]), int(entry["n_act_pad"])
        self.n_real = int(entry["n_reals"][0])
        self.max_pairs = int(entry["max_pairs"])
        self.skin = float(entry["eff_skin"])
        if self.skin != SKIN:
            raise HarnessError(f"effective skin {self.skin} != {SKIN}")
        self.box_b = entry["box_init_b"]
        self.box = np.asarray(self.box_b[0], dtype=np.float64)
        wm = np.asarray(bun.water_mask).astype(bool)
        self.waters = np.asarray(bun.water_indices)[wm]
        self.masses = np.asarray(bun.masses, dtype=np.float64)[: self.n_real]
        cm = np.zeros(0, dtype=bool)
        if system == "dhfr":
            cm = np.asarray(bun.constraint_mask).astype(bool)
        self.cons_pairs = np.asarray(bun.constraint_pairs)[cm] if cm.size else np.zeros((0, 2), dtype=np.int64)
        self.cons_lengths = np.asarray(bun.constraint_lengths, dtype=np.float64)[cm] if cm.size else np.zeros(0)
        self.n_dof = N_DOF[system]
        # Knob values passed to the runner; alpha is the runner's bundle fallback (ensemble_plan).
        self.settings = {
            "system": system, "skin_A": self.skin, "cutoff_A": CUTOFF, "grid": [grid] * 3,
            "pme_order": PME_ORDER, "pme_alpha_per_A": float(getattr(bun, "pme_alpha", BOX_PME_ALPHA)),
        }  # fmt: skip
        has_cons = len(self.cons_pairs) > 0
        self.wi_b = jnp.asarray(bun.water_indices, dtype=jnp.int32)[None]
        self.wm_b = jnp.asarray(bun.water_mask, dtype=jnp.int32)[None]
        self.cp_b = jnp.asarray(bun.constraint_pairs, dtype=jnp.int32)[None] if has_cons else None
        self.cl_b = jnp.asarray(bun.constraint_lengths, dtype=self.dtype)[None] if has_cons else None
        self.cm_b = jnp.asarray(bun.constraint_mask, dtype=jnp.int32)[None] if has_cons else None
        self.in_b_pre = (True,) * (12 + (3 if has_cons else 0))
        self.q_b = jnp.asarray(bun.charges[: self.n], dtype=jnp.float32)[None]
        self.sig_b = jnp.asarray(bun.sigmas[: self.n], dtype=jnp.float32)[None]
        self.eps_b = jnp.asarray(bun.epsilons[: self.n], dtype=jnp.float32)[None]
        self.dedup = precompute_dedup_excl_edges(
            bun.excl_dense_indices, bun.excl_dense_scales_vdw, bun.excl_dense_scales_elec, self.n_act
        )
        # Built eagerly: building it inside the traced chunk would cache tracers.
        self.soa_plan = build_baoab_soa_static_plan(
            1, self.n, self.dtype, entry["mass_b"], self.wi_b, self.wm_b, atom_mask_b=entry["am_b"],
            constraint_pairs_b=self.cp_b, constraint_lengths_b=self.cl_b,
            constraint_mask_b=self.cm_b, n_active_atoms=self.n_act, n_active_waters=len(self.waters),
        )  # fmt: skip

    def _tiles(self, pos: Any) -> Any:
        from prolix.physics.pallas_tile_pairs import pallas_build_morton_tile_pairs_gpu

        return pallas_build_morton_tile_pairs_gpu(
            pos, self.q_b, self.sig_b, self.eps_b, self.entry["am_b"], self.box_b, self.dedup,
            n_act=self.n_act, max_pairs=self.max_pairs, cutoff=CUTOFF, skin=self.skin,
            host_min_box=float(np.min(self.box)), is_triclinic=False, interpret=False,
        )  # fmt: skip

    def _full(self, c: dict[str, Any]) -> Any:
        return self.jnp.stack([c["px"], c["py"], c["pz"]], axis=-1)[None]

    def _morton(self, pos: Any, tp: Any) -> Any:
        jnp = self.jnp
        act = pos[:, : self.n_act].astype(jnp.float32)
        act = jnp.pad(act, ((0, 0), (0, self.n_act_pad - self.n_act), (0, 0)))
        out = jnp.take_along_axis(act, tp.perm[:, :, None], axis=1)
        return tuple(out[:, :, i].reshape(self.n_act_pad) for i in range(3))

    def _inv(self, tp: Any) -> Any:
        inv = tp.inv_perm
        short = self.n - int(inv.shape[1])
        return inv[:, : self.n] if short <= 0 else self.jnp.pad(inv, ((0, 0), (0, short)))

    def _eval(self, pm: tuple[Any, ...], tp: Any, energy: bool) -> tuple[Any, ...]:
        e = self.entry
        return e["eval_morton_forces"](*pm, tp, self.box_b, e["G_init"], e["G6_init"], compute_energy=energy)

    def init(self, x: np.ndarray, p: np.ndarray, seeds: list[int], dt: float, kT: float,
             force_scale: float) -> dict[str, Any]:  # fmt: skip
        """``x``, ``p`` are (1, N, 3); rows past the real atoms keep bundle values / zero."""
        jax, jnp = self.jax, self.jnp
        pos = np.array(self.bundle.positions[: self.n], dtype=np.float64)
        mom = np.zeros((self.n, 3))
        pos[: x.shape[1]], mom[: x.shape[1]] = x[0], p[0]
        pj = jnp.asarray(pos, dtype=self.dtype)[None]
        mj = jnp.asarray(mom, dtype=self.dtype)
        tp = self._tiles(pj)
        pm = self._morton(pj, tp)
        _, fx, fy, fz = self._eval(pm, tp, False)
        s = jnp.asarray(force_scale, dtype=jnp.float32)
        return {
            "px": pj[0, :, 0], "py": pj[0, :, 1], "pz": pj[0, :, 2],
            "mx": mj[:, 0], "my": mj[:, 1], "mz": mj[:, 2],
            "fx": fx * s, "fy": fy * s, "fz": fz * s, "mxp": pm[0], "myp": pm[1], "mzp": pm[2],
            "tp": tp, "dt": jnp.full((1,), dt, dtype=self.dtype),
            "kT": jnp.full((1,), kT, dtype=self.dtype),
            "keys": jnp.stack([jax.random.PRNGKey(sd) for sd in seeds]),
            "step": jnp.asarray(0, dtype=jnp.int32),
            "n_pairs_max": tp.n_valid_pairs.reshape(-1)[0].astype(jnp.int32),
        }  # fmt: skip

    def pre(self, c: dict[str, Any], gamma: float, water_position_solver: str,
            fuse: bool) -> dict[str, Any]:  # fmt: skip
        from prolix.physics import settle

        e = self.entry
        roh, rhh, mo, mh = e["water_settle_params"]
        dummy = self.jnp.zeros((1, self.n, 3), dtype=self.dtype)
        out = settle._pallas_baoab_pre_force_batch(
            1, self.in_b_pre, dummy, dummy, dummy, e["mass_b"],
            step_keys(self.jax, c["keys"], c["step"]), self.wi_b, self.wm_b, self.box_b, c["dt"],
            c["kT"], gamma, roh, rhh, mo, mh, True, True, False, atom_mask=e["am_b"],
            constraint_pairs=self.cp_b, constraint_lengths=self.cl_b, constraint_mask=self.cm_b,
            n_active_atoms=self.n_act, n_active_waters=len(self.waters),
            f64_accumulators=self.cfg["f64_acc"], accumulator_mode=self.cfg["acc_mode"],
            fuse_prev_post=fuse, morton_inv_perm=self._inv(c["tp"]), morton_pad=self.n_act_pad,
            prebuilt_soa=(c["px"], c["py"], c["pz"], c["mx"], c["my"], c["mz"], c["fx"], c["fy"],
                          c["fz"], self.soa_plan),
            water_position_solver=water_position_solver,
        )  # fmt: skip
        keys = ("px", "py", "pz", "mx", "my", "mz", "mxp", "myp", "mzp")
        return {**c, **dict(zip(keys, out, strict=True)), "step": c["step"] + 1}

    def damp(self, c: dict[str, Any], damping: Any) -> dict[str, Any]:
        d = damping.astype(self.dtype)
        return {**c, "mx": c["mx"] * d, "my": c["my"] * d, "mz": c["mz"] * d}

    def refresh(self, c: dict[str, Any]) -> dict[str, Any]:
        """Half-skin check after a pre-force call; rebuild the tiles before the force evaluation."""
        jax, jnp = self.jax, self.jnp
        pos = self._full(c)
        box = self.box_b.astype(jnp.float32)[:, None, :]
        dr = pos[:, : self.n_act].astype(jnp.float32) - c["tp"].ref_positions[:, : self.n_act].astype(jnp.float32)
        dr = dr - box * jnp.round(dr / box)
        dr_sq = jnp.where(self.entry["am_b"][:, : self.n_act], jnp.sum(dr * dr, axis=-1), 0.0)

        def rebuild(_: Any) -> tuple[Any, ...]:
            tp = self._tiles(pos)
            return (tp, *self._morton(pos, tp))

        tp, mxp, myp, mzp = jax.lax.cond(
            jnp.max(dr_sq) > (0.5 * self.skin) ** 2,
            rebuild,
            lambda _: (c["tp"], c["mxp"], c["myp"], c["mzp"]),
            None,
        )
        n_max = jnp.maximum(c["n_pairs_max"], tp.n_valid_pairs.reshape(-1)[0].astype(jnp.int32))
        return {**c, "tp": tp, "mxp": mxp, "myp": myp, "mzp": mzp, "n_pairs_max": n_max}

    def force(self, c: dict[str, Any], force_scale: Any) -> dict[str, Any]:
        _, fx, fy, fz = self._eval((c["mxp"], c["myp"], c["mzp"]), c["tp"], False)
        s = force_scale.astype(self.jnp.float32)
        return {**c, "fx": fx * s, "fy": fy * s, "fz": fz * s}

    def post(self, c: dict[str, Any]) -> dict[str, Any]:
        from prolix.physics import settle

        _, _, mo, mh = self.entry["water_settle_params"]
        mx, my, mz = settle._pallas_baoab_post_soa(
            c["px"], c["py"], c["pz"], c["mx"], c["my"], c["mz"], c["fx"], c["fy"], c["fz"],
            self._inv(c["tp"]), self.n_act_pad, c["dt"], mo, mh, False, self.soa_plan,
            f64_accumulators=self.cfg["f64_acc"], accumulator_mode=self.cfg["acc_mode"],
            box=self.box_b, is_triclinic=False,
        )  # fmt: skip
        return {**c, "mx": mx, "my": my, "mz": mz}

    def energy(self, c: dict[str, Any]) -> Any:
        pm = self._morton(self._full(c), c["tp"])
        return self._eval(pm, c["tp"], True)[0]

    def host(self, c: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        x = np.stack([np.asarray(c[k], dtype=np.float64) for k in ("px", "py", "pz")], axis=-1)
        p = np.stack([np.asarray(c[k], dtype=np.float64) for k in ("mx", "my", "mz")], axis=-1)
        return x[None, : self.n_real], p[None, : self.n_real]


def build_chunk(system: Any, *, first_solver: str, inner_solver: str, gamma: float,
                fused: bool) -> Any:  # fmt: skip
    """The one chunk function builder (FR-4) used by S0, controls and every compiled trajectory.

    An unfused first step, ``n_steps - 1`` inner steps (fused, or post + unfused), then the post
    kernel. ``n_steps``, ``force_scale`` and ``damping`` are runtime values. Returns
    ``(carry, potential energy)``.
    """
    jax = system.jax

    def step(c: Any, solver: str, fuse: bool, force_scale: Any, damping: Any) -> Any:
        c = system.damp(system.pre(c, gamma, solver, fuse), damping)
        return system.force(system.refresh(c), force_scale)

    def chunk(c: Any, n_steps: Any, force_scale: Any, damping: Any) -> Any:
        c = step(c, first_solver, False, force_scale, damping)

        def body(_i: Any, carry: Any) -> Any:
            if fused:
                return step(carry, inner_solver, True, force_scale, damping)
            return step(system.post(carry), inner_solver, False, force_scale, damping)

        c = system.post(jax.lax.fori_loop(1, n_steps, body, c))
        return c, system.energy(c)

    return jax.jit(chunk)


def make_system(jax: Any, unit: dict[str, Any], solver: str) -> Any:
    if unit["system"] == "droplet":
        return Droplet(jax, unit["path"])
    return Periodic(jax, unit["system"], unit["path"], solver)


def akma(dt_fs: float) -> float:
    from prolix.simulate import AKMA_TIME_UNIT_FS

    return dt_fs / float(AKMA_TIME_UNIT_FS)


def _gamma_akma(gamma_ps: float) -> float:
    from prolix.physics.kups_adapter import gamma_ps_to_akma

    return float(gamma_ps_to_akma(gamma_ps))


def _meta(jax: Any, unit: dict[str, Any], extra: dict[str, Any]) -> np.ndarray:
    meta = {
        "env": unit["record_env"], "gpu": unit["record_gpu"], "backend": jax.default_backend(),
        "device_kind": jax.devices()[0].device_kind, "jax": jax.__version__, "interpret": False,
        "path": unit.get("path", ""), **extra,
    }  # fmt: skip
    return np.array(json.dumps(meta))


class Sampler:
    """Per-sample diagnostics of one trajectory (FR-7, FR-8), accumulated on the host."""

    def __init__(self, system: Any, n_replicas: int, path: str) -> None:
        self.sys, self.path = system, path
        self.bond = np.zeros(n_replicas)
        self.vres = np.zeros(n_replicas)
        self.cons = np.zeros(n_replicas)
        self.finite = np.ones(n_replicas, dtype=bool)
        self.etot: list[np.ndarray] = []
        self.temps: list[np.ndarray] = []

    def sample(self, carry: Any, pe: Any, record: bool = True, track_vres: bool = True) -> bool:
        """Check one sample. False once anything is non-finite."""
        s = self.sys
        if int(carry["n_pairs_max"]) >= s.max_pairs > 0:
            x_np, p_np = s.host(carry)
            if np.all(np.isfinite(x_np)) and np.all(np.isfinite(p_np)):
                raise SaturatedError(f"tile pairs reached max_pairs={s.max_pairs}")
        x, p = s.host(carry)
        pe = np.asarray(pe, dtype=np.float64).reshape(-1)
        etot, temps = [], []
        for b in range(len(x)):
            ke = 0.5 * float(np.sum(p[b] ** 2 / s.masses[:, None]))
            etot.append(pe[b] + ke)
            self.finite[b] &= bool(
                np.all(np.isfinite(x[b])) and np.all(np.isfinite(p[b])) and np.isfinite(pe[b])
            )
            bond, vres = water_errors(x[b], p[b], s.waters, s.box)
            self.bond[b] = np.maximum(self.bond[b], bond)
            if track_vres:
                self.vres[b] = np.maximum(self.vres[b], vres)
            self.cons[b] = np.maximum(self.cons[b], solute_error(x[b], s.cons_pairs, s.cons_lengths, s.box))
            temps.append(temperatures(p[b], s.masses, s.waters, len(s.cons_pairs), s.n_dof))
        if record:
            self.etot.append(np.asarray(etot))
            self.temps.append(np.asarray(temps))
        return bool(self.finite.all())

    def arrays(self) -> dict[str, Any]:
        return {"bond": self.bond, "vres": self.vres, "cons": self.cons, "finite": self.finite}


def check_pairs(system: Any, carry: dict[str, Any]) -> None:
    """FR-4: fail if the tile-pair count reached ``max_pairs`` (the droplet has none)."""
    if system.max_pairs > 0 and int(carry["n_pairs_max"]) >= system.max_pairs:
        raise SaturatedError(f"tile pairs reached max_pairs={system.max_pairs}")


def load_ic(unit_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(unit_dir / f"{name}.npz") as z:
        return z["x"], z["p"]


def unit_ic(unit: dict[str, Any], unit_dir: Path) -> dict[str, Any]:
    """FR-5: velocity draw, Langevin equilibration with Horn (hybrid, 1 fs), remove COM momentum."""
    jax = _init_jax(unit)
    system = make_system(jax, unit, HORN)
    seeds = unit["seeds"]
    if unit["system"] == "droplet":
        one = w4071._initial_lattice(N_DROPLET, 1, ROH, RHH)[0].reshape(-1, 3)
        x = np.stack([one] * len(seeds))
    elif unit["system"] == "box":
        x = water_box_geometry().reshape(1, -1, 3)
    else:
        x = np.asarray(system.bundle.positions[: system.n_real], dtype=np.float64)[None]
    p = np.stack([
        np.random.default_rng(3000 + s).normal(size=x.shape[1:]) * np.sqrt(system.masses[:, None] * KT)
        for s in seeds
    ])  # fmt: skip
    jnp = system.jnp
    carry = system.init(x, p, [5000 + s for s in seeds], akma(1.0), KT, 1.0)
    chunk = build_chunk(system, first_solver=HORN, inner_solver=HORN, gamma=_gamma_akma(1.0), fused=True)
    one_s = jnp.asarray(1.0)
    per_step = math.nan
    for k in range(max(1, round(unit["equil_ps"] * 1000.0 / SAMPLE_FS))):
        t0 = time.perf_counter()
        carry, pe = chunk(carry, jnp.asarray(100, dtype=jnp.int32), one_s, one_s)
        jax.block_until_ready(pe)
        if k == 1:
            per_step = (time.perf_counter() - t0) / 100
        check_pairs(system, carry)
    x, p = system.host(carry)
    m = system.masses[None, :, None]
    p = p - m * p.sum(axis=1, keepdims=True) / system.masses.sum()
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(p))):
        raise RuntimeError("equilibration produced a non-finite state")
    meta = _meta(jax, unit, {"solver_first": HORN, "solver_inner": HORN, "s_per_step_total": per_step,
                             "flags": resolved_flags(unit["path"])})  # fmt: skip
    return {"x": x, "p": p, "meta": meta}


def stressed_states(
    system_x: np.ndarray, waters: np.ndarray, masses: np.ndarray, box: np.ndarray | None,
    dt_akma: float, bits: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:  # fmt: skip
    """``act`` (0.3 rad, 0.02 A) and ``loop`` (0.15 rad, none); float32-rounded for ``single``."""
    cast = (lambda a: a.astype(np.float32).astype(np.float64)) if bits == 32 else (lambda a: a)
    x = cast(system_x)
    out = {}
    for name, angle, noise in (("act", 0.3, 0.02), ("loop", 0.15, 0.0)):
        p = stressed_momentum(x, waters, masses, box, 0.5 * dt_akma, angle, noise)
        out[name] = (x, cast(p))
    return out


def unit_ref_s1(unit: dict[str, Any], unit_dir: Path) -> dict[str, Any]:
    """Float64 SHAKE (arm D) and Horn (arm A) references from the 4071 ``make_step`` (CPU)."""
    import jax

    eng = w4071._build_engine(N_DROPLET)
    jnp = eng["jnp"]
    x, _p = load_ic(unit_dir, "ic_droplet")
    waters = np.arange(3 * N_DROPLET).reshape(-1, 3)
    masses = np.tile([MASS_O, MASS_H, MASS_H], N_DROPLET)
    out: dict[str, Any] = {}
    for dt in unit["dts"]:
        dt_akma = dt / eng["akma_fs"]
        steps = {"H": eng["make_step"]("A", dt_akma, dt), "S": eng["make_step"]("D", dt_akma, dt)}
        for bits in (64, 32):
            states = [stressed_states(xb, waters, masses, None, dt_akma, bits)["act"] for xb in x]
            xs, ps = (np.stack([st[i] for st in states]) for i in (0, 1))
            shape = (len(x), N_DROPLET, 3, 3)
            for arm, step in steps.items():
                new = jax.jit(step)(jnp.asarray(xs.reshape(shape)), jnp.asarray(ps.reshape(shape)),
                                    jnp.zeros(shape))[0]  # fmt: skip
                out[f"{arm}_dt{dt:g}_{bits}"] = np.asarray(new).reshape(len(x), -1, 3)
    out["meta"] = _meta(jax, unit, {})
    return out


def unit_control(unit: dict[str, Any], unit_dir: Path) -> dict[str, Any]:
    """FR-6: run the cell's own chunk function from the shared stressed states."""
    jax = _init_jax(unit)
    system = make_system(jax, unit, SHAKE)
    jnp = system.jnp
    bits = system.cfg["bits"]
    x, _p = load_ic(unit_dir, unit["deps"][0])
    dt = akma(unit["dt"])
    gamma = _gamma_akma(unit["gamma"]) if unit["gamma"] else 0.0
    n_rep = len(x)
    states = [stressed_states(x[b], system.waters, system.masses, system.box, dt, bits) for b in range(n_rep)]
    zero, one = jnp.asarray(0.0), jnp.asarray(1.0)

    chunks: dict[tuple[str, str], Any] = {}

    def run(first: str, inner: str, state: str, n_steps: int) -> np.ndarray:
        if (first, inner) not in chunks:
            chunks[first, inner] = build_chunk(
                system, first_solver=first, inner_solver=inner, gamma=gamma, fused=unit["fused"]
            )
        xs = np.stack([s[state][0] for s in states])
        ps = np.stack([s[state][1] for s in states])
        carry = system.init(xs, ps, list(range(n_rep)), dt, 0.0, 0.0)  # kT=0: no thermal noise
        carry, _pe = chunks[first, inner](carry, jnp.asarray(n_steps, dtype=jnp.int32), zero, one)
        check_pairs(system, carry)
        return system.host(carry)[0]

    out = {
        "HH": run(HORN, HORN, "act", 1), "SS": run(SHAKE, SHAKE, "act", 1),
        "MIS": run(HORN, HORN, "act", 1),  # labelled S, both sites the default
        "L_SS": run(SHAKE, SHAKE, "loop", 2), "L_SH": run(SHAKE, HORN, "loop", 2),
        "L_HS": run(HORN, SHAKE, "loop", 2), "L_HH": run(HORN, HORN, "loop", 2),
        "L_HH2": run(HORN, HORN, "loop", 2),
    }  # fmt: skip
    periodic = unit["system"] != "droplet"
    if periodic:
        ref_h, ref_s = (
            _interpret_reference(jax, system, states[0]["act"], dt, gamma, solver)
            for solver in (HORN, SHAKE)
        )
    else:
        with np.load(unit_dir / "ref_s1.npz") as z:
            ref_h, ref_s = (z[f"{a}_dt{unit['dt']:g}_{bits}"] for a in ("H", "S"))
    res = evaluate_controls(out, ref_h, ref_s, BOND_TOL[unit["path"]], system.box, periodic)
    res["meta"] = _meta(jax, unit, {"flags": resolved_flags(unit["path"]), "max_pairs": system.max_pairs,
                                  "periodic_settings": getattr(system, "settings", None)})  # fmt: skip
    return res


def _interpret_reference(
    jax: Any, system: Any, state: tuple[np.ndarray, np.ndarray], dt: float, gamma: float,
    water_position_solver: str,
) -> np.ndarray:  # fmt: skip
    """The same pre-force kernel, ``interpret=True`` float64, zero force (periodic cells)."""
    import jax.numpy as jnp

    from prolix.physics import settle

    x, p = (jnp.asarray(a, dtype=jnp.float64)[None] for a in state)
    n = x.shape[1]
    mass = jnp.asarray(system.masses, dtype=jnp.float64)[None]
    wi = jnp.asarray(system.waters, dtype=jnp.int32)[None]
    wm = jnp.ones(wi.shape[:2], dtype=jnp.int32)
    roh, rhh, mo, mh = system.entry["water_settle_params"]
    has_cons = system.cp_b is not None
    topology: dict[str, Any] = {"atom_mask": system.entry["am_b"][:, :n]}
    if has_cons:
        topology.update(
            constraint_pairs=system.cp_b,
            constraint_lengths=jnp.asarray(system.bundle.constraint_lengths, dtype=jnp.float64)[None],
            constraint_mask=system.cm_b,
        )
    out = settle._pallas_baoab_pre_force_batch(
        1, (True,) * (14 if has_cons else 11), x, p, jnp.zeros_like(x), mass, jax.random.PRNGKey(0)[None], wi, wm,
        system.box_b.astype(jnp.float64), jnp.full((1,), dt), jnp.zeros((1,)), gamma, roh, rhh, mo,
        mh, True, True, True, f64_accumulators=True, water_position_solver=water_position_solver, **topology,
    )  # fmt: skip
    return np.asarray(out[0], dtype=np.float64).reshape(1, n, 3)


def unit_s0_compile(unit: dict[str, Any], unit_dir: Path) -> dict[str, Any]:
    """FR-2: pre (unfused and fused) and post kernels compiled with ``interpret=False``."""
    jax = _init_jax(unit)
    system = Droplet(jax, unit["path"])
    jnp = system.jnp
    solver = SOLVER[unit["arm"]]
    one_lattice = w4071._initial_lattice(N_DROPLET, 1, ROH, RHH)[0].reshape(-1, 3)
    x = np.stack([one_lattice] * DROPLET_SEEDS)
    p = np.stack([
        np.random.default_rng(3000 + s).normal(size=x.shape[1:]) * np.sqrt(system.masses[:, None] * KT)
        for s in range(DROPLET_SEEDS)
    ])  # fmt: skip
    carry = system.init(x, p, list(range(DROPLET_SEEDS)), akma(unit["dt"]), 0.0, 1.0)
    chunk = build_chunk(system, first_solver=solver, inner_solver=solver, gamma=0.0, fused=True)
    one = jnp.asarray(1.0)
    carry, pe = chunk(carry, jnp.asarray(2, dtype=jnp.int32), one, one)
    sampler = Sampler(system, DROPLET_SEEDS, unit["path"])
    sampler.sample(carry, pe)
    return {**sampler.arrays(), "meta": _meta(jax, unit, {
        "solver_first": solver, "solver_inner": solver, "flags": resolved_flags(unit["path"])})}  # fmt: skip


def unit_s0_test(unit: dict[str, Any], unit_dir: Path) -> dict[str, Any]:
    """Run one named test (all parametrizations) and count outcomes from the junit file."""
    probe = subprocess.run(
        [sys.executable, "-c", "import jax; print(jax.default_backend())"],
        cwd=ROOT, check=False, capture_output=True, text=True,
    )  # fmt: skip
    if probe.stdout.strip() != "gpu":
        raise HarnessError(f"named tests need a GPU backend, got {probe.stdout.strip()!r}")
    report = unit_dir / f"{unit['name']}.junit.xml"
    report.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "pytest", f"{TEST_FILE}::{unit['test']}", "-q", "-o", "addopts=",
           f"--timeout={int(TEST_TIMEOUT_S)}", f"--junitxml={report}", "-p", "no:cacheprovider"]  # fmt: skip
    code = subprocess.run(cmd, cwd=ROOT, check=False).returncode
    if not report.is_file():
        raise HarnessError(f"pytest exit {code} without a junit report")
    cases = ET.parse(report).getroot().iter("testcase")
    passed = failed = skipped = 0
    for case in cases:
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            failed += 1
        elif "skipped" in tags:
            skipped += 1
        else:
            passed += 1
    if code != 0 and failed == 0:
        failed = 1
    meta = {"env": unit["record_env"], "gpu": unit["record_gpu"]}
    return {"passed": passed, "failed": failed, "skipped": skipped, "meta": np.array(json.dumps(meta))}


def unit_traj(unit: dict[str, Any], unit_dir: Path) -> dict[str, Any]:
    jax = _init_jax(unit)
    solver = SOLVER[unit["arm"]]
    system = make_system(jax, unit, solver)
    jnp = system.jnp
    x, p = load_ic(unit_dir, unit["deps"][0])
    seeds = unit["seeds"]
    dt_fs = unit["dt"]
    dt = akma(dt_fs)
    gamma = _gamma_akma(unit["gamma"]) if unit["gamma"] else 0.0
    every = round(SAMPLE_FS / dt_fs)
    n_samples = max(2, round(unit["ps"] * 1000.0 / SAMPLE_FS))
    n_discard = round(unit["discard_ps"] * 1000.0 / SAMPLE_FS)
    damping = math.exp(-unit["delta"] / KT * dt_fs * 1e-6)  # g per ns, FR-6
    start = time.perf_counter()
    carry = system.init(x, p, [7000 + s for s in seeds], dt, KT if gamma else 0.0, 1.0)
    chunk = build_chunk(system, first_solver=solver, inner_solver=solver, gamma=gamma, fused=unit["fused"])
    args = (jnp.asarray(every, dtype=jnp.int32), jnp.asarray(1.0), jnp.asarray(damping))
    sampler = Sampler(system, len(seeds), unit["path"])
    # t=0 is the equilibrated state, not the arm's output: left out of the velocity maximum (FR-8).
    sampler.sample(carry, system.energy(carry), record=n_discard == 0, track_vres=False)
    compile_s = per_step = per_step_total = math.nan
    total = n_discard + n_samples
    ok = True
    for k in range(1, total + 1):
        t0 = time.perf_counter()
        carry, pe = chunk(carry, *args)
        jax.block_until_ready(pe)
        elapsed = time.perf_counter() - t0
        if k == 1:
            compile_s = time.perf_counter() - start
        elif k == 2:
            per_step = elapsed / every
        ok = sampler.sample(carry, pe, record=k >= n_discard)
        if k == 2:
            per_step_total = (time.perf_counter() - t0) / every  # chunk plus host diagnostics
        if not ok:
            break
    n_rec = len(sampler.etot)
    meta = _meta(jax, unit, {
        "solver_first": solver, "solver_inner": solver, "flags": resolved_flags(unit["path"]),
        "max_pairs": system.max_pairs, "n_pairs_max": int(carry["n_pairs_max"]),
        "compile_s": compile_s, "s_per_step": per_step, "truncated": not ok,
        "s_per_step_total": per_step_total,
        "periodic_settings": getattr(system, "settings", None),
    })  # fmt: skip
    empty = np.zeros((0, len(seeds)))
    return {
        "t_ps": np.arange(n_rec) * SAMPLE_FS * 1e-3,
        "etot": np.stack(sampler.etot) if n_rec else empty,
        "temps": np.stack(sampler.temps) if n_rec else np.zeros((0, len(seeds), 4)),
        **sampler.arrays(), "meta": meta,
    }  # fmt: skip


def unit_s1p(unit: dict[str, Any], unit_dir: Path) -> dict[str, Any]:
    """S1p: the droplet through pure-JAX ``settle_langevin`` on CPU, seeds vmapped."""
    jax = _init_jax(unit)
    eng = _droplet_engine(jax)
    jnp = eng["jnp"]
    from prolix.physics import settle

    x, p = load_ic(unit_dir, "ic_droplet")
    solver = SOLVER[unit["arm"]]
    waters = np.arange(3 * N_DROPLET).reshape(-1, 3)
    masses = np.tile([MASS_O, MASS_H, MASS_H], N_DROPLET)

    def energy(r: Any, **_: Any) -> Any:
        return eng["energy"](r.reshape(1, N_DROPLET, 3, 3))[0]

    gamma = _gamma_akma(unit["gamma"]) if unit["gamma"] else 0.0
    init, apply = settle.settle_langevin(
        energy, lambda r, dr: r + dr, dt=akma(unit["dt"]), kT=KT, gamma=gamma,
        mass=jnp.asarray(masses), water_indices=jnp.asarray(waters, dtype=jnp.int32),
        use_pallas=False, water_position_solver=solver,
    )  # fmt: skip
    states = [
        init(jax.random.PRNGKey(7000 + s), jnp.asarray(x[s])).set(momentum=jnp.asarray(p[s]))
        for s in unit["seeds"]
    ]
    state = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *states)
    every = round(SAMPLE_FS / unit["dt"])
    step = jax.vmap(apply)
    block = jax.jit(lambda st: jax.lax.fori_loop(0, every, lambda _i, c: step(c), st))
    n = len(unit["seeds"])
    bond, vres, finite = np.zeros(n), np.zeros(n), np.ones(n, dtype=bool)
    per_step = per_step_total = math.nan
    start = time.perf_counter()
    compile_s = math.nan
    for k in range(max(2, round(unit["ps"] * 1000.0 / SAMPLE_FS))):
        t0 = time.perf_counter()
        state = block(state)
        jax.block_until_ready(state.positions)
        if k == 0:
            compile_s = time.perf_counter() - start
        elif k == 1:
            per_step = (time.perf_counter() - t0) / every
        xs, ps = np.asarray(state.positions), np.asarray(state.momentum)
        for b in range(n):
            finite[b] &= bool(np.all(np.isfinite(xs[b])) and np.all(np.isfinite(ps[b])))
            e_bond, e_v = water_errors(xs[b], ps[b], waters, None)
            bond[b], vres[b] = np.maximum(bond[b], e_bond), np.maximum(vres[b], e_v)
        if k == 1:
            per_step_total = (time.perf_counter() - t0) / every
        if not finite.all():
            break
    meta = _meta(jax, unit, {"solver_first": solver, "solver_inner": solver,
                             "compile_s": compile_s, "s_per_step": per_step,
                             "s_per_step_total": per_step_total})  # fmt: skip
    return {"x_final": np.asarray(state.positions), "bond": bond, "vres": vres,
            "cons": np.zeros(n), "finite": finite, "meta": meta}  # fmt: skip


def unit_s4(unit: dict[str, Any], unit_dir: Path) -> dict[str, Any]:
    """FR-10: routing check or ABBA timing through ``EnsemblePlan.run`` (inference mode)."""
    import dataclasses

    jax = _init_jax(unit)
    import jax.numpy as jnp

    from prolix.api.ensemble_plan import EnsemblePlan

    base = dhfr_bundle("hybrid")
    x, _p = load_ic(unit_dir, unit["deps"][0])
    bun = dataclasses.replace(base, positions=base.positions.at[: x.shape[1]].set(jnp.asarray(x[0])))
    plans = {
        arm: EnsemblePlan.from_bundles(
            [bun], use_pallas=True, use_pallas_pme=True, nonbonded_engine="morton_tile_pairs",
            precision="mixed", backend="pallas", knob_surface=make_knobs("hybrid", DHFR_GRID, SOLVER[arm]),
        )
        for arm in ("H", "S")
    }  # fmt: skip

    def run(arm: str, n_steps: int, deterministic: bool | None = None) -> np.ndarray:
        out: Any = plans[arm].run(
            n_steps, dt=unit["dt"], kT=KT, seed=3, gamma=unit["gamma"], run_mode="inference",
            use_pallas=True, use_pallas_pme=True, nonbonded_engine="morton_tile_pairs",
            precision="mixed", backend="pallas", deterministic_forces=deterministic,
        )  # fmt: skip
        traj = out[0] if isinstance(out, (list, tuple)) else out
        jax.block_until_ready(traj.positions)
        if traj.positions.dtype != np.float64:  # float32 rounding would exceed the bond tolerance
            raise HarnessError(f"S4 positions are {traj.positions.dtype}, need float64")
        return np.asarray(traj.positions[-1], dtype=np.float64)

    solvers = {arm: plan.water_position_solver for arm, plan in plans.items()}
    if solvers != {"H": HORN, "S": SHAKE}:
        raise HarnessError(f"plan solvers {solvers}")
    meta = _meta(jax, unit, {"plan_solvers": solvers, "backend_pinned": "pallas"})
    n = unit["n_steps"]
    if unit["kind"] == "s4_route":
        h, h2, s = run("H", n, True), run("H", n, True), run("S", n, True)
        return {
            "dist_s_h": max_dist(s, h, None), "dist_h_h": max_dist(h2, h, None),
            "finite": bool(np.all(np.isfinite(np.stack([h, h2, s])))),
            "plan_solvers": np.array(json.dumps(solvers)), "meta": meta,
        }  # fmt: skip
    finite = {"H": True, "S": True}
    bond = {"H": 0.0, "S": 0.0}
    waters = np.asarray(bun.water_indices)[np.asarray(bun.water_mask).astype(bool)]
    box = np.diag(np.asarray(bun.box, dtype=np.float64))

    def timed(arm: str) -> float:
        """ms/step of one run; final positions are checked outside the timer."""
        t0 = time.perf_counter()
        try:
            out = run(arm, n)
        except FloatingPointError:  # non-finite water solve: the arm's result (FR-9)
            logger.exception("S4 arm %s failed", arm)
            finite[arm] = False
            return math.nan
        ms = (time.perf_counter() - t0) * 1000.0 / n
        finite[arm] &= bool(np.all(np.isfinite(out)))
        bond[arm] = float(np.maximum(bond[arm], water_errors(out, np.zeros_like(out), waters, box)[0]))
        return ms

    start = time.perf_counter()
    for arm in ("H", "S"):
        timed(arm)  # discarded compile calls
    compile_s = time.perf_counter() - start
    ms: dict[str, list[list[float]]] = {"H": [], "S": []}
    for _ in range(5):
        block: dict[str, list[float]] = {"H": [], "S": []}
        for arm in ("H", "S", "S", "H"):
            block[arm].append(timed(arm))
        for arm, values in ms.items():
            values.append(block[arm])
    meta = _meta(jax, unit, {"plan_solvers": solvers, "backend_pinned": "pallas", "compile_s": compile_s,
                             "s_per_step_total": float(np.mean(ms["S"])) / 1000.0,
                             "s_per_step": float(np.mean(ms["S"])) / 1000.0})  # fmt: skip
    return {"ms_h": np.asarray(ms["H"]), "ms_s": np.asarray(ms["S"]), "finite_h": finite["H"],
            "finite_s": finite["S"], "bond_h": bond["H"], "bond_s": bond["S"], "meta": meta}  # fmt: skip


UNIT_KINDS: dict[str, Callable[[dict[str, Any], Path], dict[str, Any]]] = {
    "ic": unit_ic, "ref_s1": unit_ref_s1, "control": unit_control, "s0_compile": unit_s0_compile,
    "s0_test": unit_s0_test, "traj": unit_traj, "s1p": unit_s1p, "s4_route": unit_s4,
    "s4_speed": unit_s4,
}  # fmt: skip


def run_unit(unit: dict[str, Any], unit_dir: Path, input_sha: str) -> int:
    try:
        arrays = UNIT_KINDS[unit["kind"]](unit, unit_dir)
        w4071._save_unit(unit_dir, unit["name"], input_sha, arrays)
    except SaturatedError:
        logger.exception("tile-pair saturation in %s", unit["name"])
        return EXIT_SATURATED
    except (HarnessError, OSError):
        logger.exception("harness error in %s", unit["name"])
        return EXIT_HARNESS
    return 0


# ================================================================================================
# Orchestration
# ================================================================================================


def pilot_result(results: dict[str, dict[str, Any]], units: dict[str, dict[str, Any]],
                 smoke: bool) -> tuple[int | None, float, bool]:  # fmt: skip
    """``(n, larger SD, underpowered)``; ``n`` is None until both pilot cells are complete."""
    sds = []
    for d in (1, 2):
        names = [n for n, u in units.items() if u["stage"] == "pilot" and u["kind"] == "traj" and u["dt"] == d]
        slopes = _slopes(results, names, N_DOF["dhfr"], smoke)
        if slopes is None or len(slopes) < 2:
            return None, math.nan, False
        sds.append(float(np.std(slopes, ddof=1)))
    sd = max(sds)
    n, under = pilot_n(sd)
    return n, sd, under


def provenance(metas: list[dict[str, Any]]) -> dict[str, Any]:
    """FR-12 fields from the recorded unit metadata."""
    compiled = [m for m in metas if m.get("backend") == "gpu"]
    gpus = sorted({m["gpu"] for m in compiled})
    flags = {m["path"]: m["flags"] for m in compiled if "flags" in m}
    headroom = [m["max_pairs"] - m["n_pairs_max"] for m in compiled if m.get("max_pairs") and "n_pairs_max" in m]
    solvers = sorted({f"first={m['solver_first']} inner={m['solver_inner']}" for m in compiled if "solver_first" in m})
    return {
        "backend": "gpu" if compiled else "none",
        "interpret": any(m.get("interpret") for m in compiled),
        "gpu_model": gpus[0] if len(gpus) == 1 else ("mixed: " + ", ".join(gpus) if gpus else None),
        "jax_version": importlib.metadata.version("jax"),
        "prolix_env": json.dumps(sorted({f"{k}={v}" for m in compiled for k, v in m["env"].items()
                                         if k.startswith("PROLIX_")})),
        "precision_flags": json.dumps(flags, sort_keys=True),
        "ffi_flags": "PROLIX_FFI_NONBONDED unset, PROLIX_FFI_SPME unset, backend=pallas",
        "call_site_solvers": solvers,
        "pair_headroom_min": min(headroom) if headroom else None,
        "periodic_settings": sorted(
            {json.dumps(m["periodic_settings"], sort_keys=True) for m in compiled if m.get("periodic_settings")}
        ),
    }  # fmt: skip


def build_result(
    unit_dir: Path, smoke: bool, reused: list[str] | None, failed: list[str]
) -> dict[str, Any]:
    """The full result over the finished units; ``reused=None`` (aggregate) lists every one."""
    pilot_units = plan_units(8, smoke)
    pilot_res = load_units(unit_dir, {k: v for k, v in pilot_units.items() if v["stage"] == "pilot"})[0]
    n, sd, under = pilot_result(pilot_res, pilot_units, smoke)
    units = plan_units(n or 8, smoke)
    results, failures, metas, stale = load_units(unit_dir, units)
    if reused is None:
        reused = [f"{name} from {unit_dir / (name + '.npz')}" for name in results]
    r = aggregate(units, results, failures, smoke)
    if n is None and not smoke:
        r["controls_ok"] = False
        r["unsafe"] = bool(r["shake_broken"])
    sha, dirty = resolve_git_provenance(ROOT)
    r.update(
        schema_version=SCHEMA_VERSION, git_sha=sha or "unknown", git_dirty=dirty,
        n_seeds_dhfr=n, pilot_sd=sd, underpowered_by_pilot=under,
        tile_pairs_saturated="saturated" in failures.values(),
        failed_units=sorted(f"{k} {v}" for k, v in failures.items()) or failed,
        n_failed_units=len(failures), reused_units=reused, stale_units=stale,
        **provenance(metas),
    )  # fmt: skip
    return finalize(r)


def timed_steps(unit: dict[str, Any]) -> float:
    """Integration steps a unit runs; 0 for units whose work is the same in smoke and full."""
    if unit["kind"] in ("traj", "s1p"):
        samples = max(2, round(unit["ps"] * 1000.0 / SAMPLE_FS))
        samples += round(unit.get("discard_ps", 0.0) * 1000.0 / SAMPLE_FS)
        return samples * round(SAMPLE_FS / unit["dt"])
    if unit["kind"] == "ic":
        return max(1, round(unit["equil_ps"] * 1000.0 / SAMPLE_FS)) * 100
    if unit["kind"] == "s4_speed":
        return 22 * unit["n_steps"]  # 2 discarded runs and 5 ABBA blocks
    return 0


def _rep_key(unit: dict[str, Any]) -> tuple[Any, ...]:
    if unit["kind"] in ("traj", "s1p"):
        return unit["kind"], unit["stage"], cell_key(unit), unit["arm"]
    if unit["kind"] == "ic":
        return "ic", unit["system"]
    return unit["kind"], unit["name"]


def project_jobs(
    full: dict[str, dict[str, Any]], names: set[str], smoke_units: dict[str, dict[str, Any]],
    measured: Mapping[str, tuple[float, float | None]],
) -> tuple[list[float], list[str]]:  # fmt: skip
    """Seconds per job group of the full units ``names``, from smoke ``(wall_s, s_per_step)``.

    A unit costs its smoke wall time (start-up, compiles, same-size work) plus the extra steps.
    """
    reps = {_rep_key(smoke_units[n]): n for n in measured}
    totals = [0.0] * len(JOB_GROUPS)
    bad: list[str] = []
    for name in sorted(names):
        unit = full[name]
        rep = reps.get(_rep_key(unit))
        if rep is None:
            bad.append(f"{name}: no smoke timing to project from")
            continue
        wall, per_step = measured[rep]
        extra = timed_steps(unit) - timed_steps(smoke_units[rep])
        seconds = wall
        if extra > 0:
            seconds += math.nan if per_step is None else per_step * extra
        if not seconds <= WALL_MARGIN * unit["timeout"]:
            bad.append(f"{name}: projected {seconds:.0f} s against unit timeout {unit['timeout']:.0f} s")
        for i, group in enumerate(JOB_GROUPS):
            if unit["stage"] in group or (unit["stage"] == "pilot" and "s3a" in group):
                totals[i] += seconds
    return totals, bad


def smoke_report(unit_dir: Path, names: list[str], units: dict[str, dict[str, Any]],
                 stages: list[str], job_limit_s: float) -> list[str]:  # fmt: skip
    """Reasons the registered run must not start: H misses FR-8, a failed check, or wall time."""
    bad: list[str] = []
    results = load_units(unit_dir, units)[0]
    measured: dict[str, tuple[float, float | None]] = {}
    for name in names:
        res = results.get(name)
        unit = units[name]
        if res is None:
            bad.append(f"{name}: no result")
            continue
        if unit["kind"] in ("traj", "s1p", "s0_compile") and unit["arm"] == "H":
            if not (np.all(res["finite"]) and np.max(res["bond"]) <= BOND_TOL[unit["path"]]):
                bad.append(f"{name}: Horn misses FR-8 (bond {np.max(res['bond']):.2e})")
        if unit["kind"] in ("traj", "s1p", "s0_compile"):
            logger.info("%s bond=%.2e vres=%.2e (floor %.0e)", name, np.max(res["bond"]),
                        np.max(res["vres"]), VEL_FLOOR[unit["path"]])  # fmt: skip
        if unit["kind"] == "control":
            flags = {k: bool(res[k]) for k in ("active_s", "active_h", "misroute_tripped", "loop_ok")}
            if not all(flags.values()):
                bad.append(f"{name}: {flags}")
        if unit["kind"] == "s4_speed":
            for arm in ("h", "s"):
                if not (bool(res[f"finite_{arm}"]) and float(res[f"bond_{arm}"]) <= BOND_TOL["hybrid"]):
                    bad.append(f"{name}: arm {arm} misses FR-8 (bond {float(res[f'bond_{arm}']):.2e})")
        if unit["kind"] == "s4_route":
            d_sh, d_hh = float(res["dist_s_h"]), float(res["dist_h_h"])
            if not (bool(res["finite"]) and d_sh > 10 * d_hh and d_sh > ROUTE_MIN_A):
                bad.append(f"{name}: routing check S-H {d_sh:.2e}, H-H {d_hh:.2e}")
        if unit["kind"] == "s0_test" and (int(res["failed"]) or (unit["test"] == GPU_TEST and int(res["skipped"]))):
            bad.append(f"{name}: failed or skipped")
    for name in units:  # dependencies are timed too
        wall = unit_dir / f"{name}.wall.json"
        if name in results and wall.is_file():
            meta = json.loads(str(results[name]["meta"]))
            measured[name] = (json.loads(wall.read_text())["seconds"], meta.get("s_per_step_total"))
    full = plan_units(24, False)  # worst-case seed count
    totals, over = project_jobs(full, required_units(full, tuple(stages)), units, measured)
    bad += over
    for group, total in zip(JOB_GROUPS, totals, strict=True):
        label = "+".join(group)
        logger.info("projected job %s: %.2f h", label, total / 3600.0)
        if not total <= WALL_MARGIN * job_limit_s:
            bad.append(f"job {label}: {total:.0f} s against {job_limit_s:.0f} s")
    return bad


def run_stages(stages: list[str], unit_dir: Path, out: Path, smoke: bool, job_limit_s: float) -> int:
    check_parent_env(dict(os.environ))
    gpu = gpu_model()
    env = dict(os.environ)
    selected = [s for s in stages if s != "aggregate"]
    units = plan_units(8, smoke)
    store = Store(unit_dir, units, env, gpu)
    names: list[str] = []
    if "s3a" in selected:
        # Controls first (FR-6), then the Horn pilot that sets n (FR-5).
        first = [n for n, u in units.items()
                 if (u["kind"] == "control" and u["stage"] == "s3a") or u["stage"] == "pilot"]  # fmt: skip
        for name in first:
            store.ensure(name)
        n = pilot_result(load_units(unit_dir, units)[0], units, smoke)[0]
        if n is None and not smoke:
            logger.error("pilot incomplete: S3a trajectories not started")
            selected = [s for s in selected if s != "s3a"]
        units = store.units = plan_units(n or 8, smoke)
    if selected:
        names = stage_units(units, set(selected))
        for name in names:
            store.ensure(name)
    reused, failed = store.reused, store.failed
    used = list(dict.fromkeys(reused)) if selected else None
    result = build_result(unit_dir, smoke, used, failed)
    payload = json.dumps(result, indent=2, allow_nan=False).encode()
    w4071._atomic_write(out, payload)
    if os.environ.get("BTH_RESULTS_PATH"):
        w4071._atomic_write(Path(os.environ["BTH_RESULTS_PATH"]), payload)
    logger.info("verdict=%s shake_broken=%s controls_ok=%s secondary_ok=%s completed=%s/%s",
                result["verdict"], result["shake_broken"], result["controls_ok"],
                result["secondary_ok"], result["completed_cells"], result["planned_cells"])  # fmt: skip
    if smoke and selected:
        reasons = smoke_report(unit_dir, names, units, selected, job_limit_s)
        if reasons:
            logger.error("smoke gate failed:\n%s", "\n".join(reasons))
            return 1
    return 1 if failed else 0


# ================================================================================================
# Self-test (numpy only)
# ================================================================================================


def check(name: str, cond: Any) -> None:
    if not cond:
        raise SystemExit(f"self-test failed: {name}")


def eval_condition(condition: str, fields: dict[str, Any]) -> bool:
    """Evaluate the sidecar's SQL subset (AND, OR, comparisons, booleans) in Python."""
    expr = re.sub(r"(?<![<>!=])=(?!=)", "==", condition)
    for sql, py in (("AND", "and"), ("OR", "or"), ("NOT", "not"), ("TRUE", "True"), ("true", "True"),
                    ("false", "False")):  # fmt: skip
        expr = re.sub(rf"\b{sql}\b", py, expr)
    return bool(eval(expr, {"__builtins__": {}}, dict(fields)))  # noqa: S307 - our own sidecar


def ast_guard(source: str) -> int:
    """Every ``_pallas_baoab_pre_force_batch`` call passes a non-constant solver. Returns count."""
    calls = [
        n for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", getattr(n.func, "attr", None)) == "_pallas_baoab_pre_force_batch"
    ]  # fmt: skip
    for call in calls:
        values = [k.value for k in call.keywords if k.arg == "water_position_solver"]
        check(f"line {call.lineno}: water_position_solver not passed", values)
        check(f"line {call.lineno}: hard-coded solver", not isinstance(values[0], ast.Constant))
    return len(calls)


def _synthetic(
    drift_h: float = -0.09, drift_s: float = 0.0, jitter_h: float = 2e-4, jitter_s: float = 2e-4,
    temp_h: float = 300.0, temp_s: float = 300.0, speed: float = 1.01, n: int = 8,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:  # fmt: skip
    """A complete plan with chosen DHFR drifts, temperatures and speed; everything else healthy."""
    units = plan_units(n, False)
    results: dict[str, dict[str, Any]] = {}
    t_ps = np.linspace(0.0, 100.0, 21)
    meta = np.array("{}")
    for name, u in units.items():
        kind = u["kind"]
        res: dict[str, Any] = {"meta": meta}
        if kind in ("traj", "s0_compile", "s1p"):
            b = len(u.get("seeds", [0]))
            res.update(bond=np.full(b, 1e-9), vres=np.full(b, 1e-10), cons=np.zeros(b),
                       finite=np.ones(b, dtype=bool))  # fmt: skip
        if kind == "s1p":
            res["x_final"] = np.full((2, 2, 3), 1.0 if u["arm"] == "S" else 0.0)
        if kind == "traj":
            seeds = np.asarray(u["seeds"])
            n_dof = N_DOF[u["system"]]
            sign = np.where(seeds % 2 == 0, 1.0, -1.0) * (1.0 + 0.1 * (seeds % 4))
            if u["system"] == "droplet":
                slope = np.full(len(seeds), 0.0)
            elif u["arm"] == "H":
                slope = drift_h + jitter_h * sign
            else:
                slope = drift_s + jitter_s * sign
            if u["arm"] == "N":
                slope = slope - u["delta"]
            res["t_ps"] = t_ps
            res["etot"] = -100.0 + (t_ps * 1e-3)[:, None] * slope[None, :] * n_dof
            temp = temp_h if u["arm"] == "H" else temp_s
            res["temps"] = temp + 0.01 * np.broadcast_to(sign[None, :, None], (len(t_ps), len(seeds), 4))
        if kind == "control":
            res.update(active_s=True, active_h=True, misroute_tripped=True, loop_ok=True)
        if kind == "s0_test":
            res.update(passed=2, failed=0, skipped=0)
        if kind == "s4_route":
            res.update(dist_s_h=1e-3, dist_h_h=0.0, finite=True, plan_solvers=np.array("{}"))
        if kind == "s4_speed":
            wobble = 1.0 + 1e-4 * np.arange(10).reshape(5, 2)
            res.update(ms_h=np.ones((5, 2)), ms_s=speed * wobble, finite_h=True, finite_s=True,
                       bond_h=1e-9, bond_s=1e-9)  # fmt: skip
        results[name] = res
    return units, results


def self_test() -> None:
    # --- statistics ----------------------------------------------------------------------------
    for df, t in enumerate(_T95[1:], start=1):
        # P(0 < T < t) = 0.45, by Simpson integration of the Student density.
        grid = np.linspace(0.0, t, 2001)
        c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
        y = c * (1.0 + grid**2 / df) ** (-(df + 1) / 2)
        area = (grid[1] - grid[0]) / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())
        check(f"t95 df={df}", abs(area - 0.45) < 1e-6)
    m, lo, hi = mean_ci90(np.arange(8.0))
    half90 = 1.894579 * math.sqrt(6.0) / math.sqrt(8.0)
    check("ci90", math.isclose(hi - m, half90) and math.isclose(m - lo, half90))
    check("ci90 nan", math.isnan(mean_ci90(np.array([1.0, math.nan]))[0]))
    check("pilot small sd", pilot_n(1e-4) == (8, False))
    check("pilot cap", pilot_n(1.0) == (24, True))
    check("pilot nan", pilot_n(math.nan) == (24, True))
    sd = 0.003
    n, under = pilot_n(sd)
    half = lambda k: w4071._T975[k - 1] * math.sqrt(2) * sd / math.sqrt(k)  # noqa: E731
    check("pilot minimal n", 8 < n < 24 and not under and half(n) <= DELTA / 2 < half(n - 1))

    # --- diagnostics and FR-6 margins, with numpy SHAKE and a numpy rigid fit -------------------
    tmpl = w4071._template(ROH, RHH)
    masses = np.tile([MASS_O, MASS_H, MASS_H], 64)
    waters = np.arange(192).reshape(-1, 3)
    rng = np.random.default_rng(1)
    rot = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(64)]
    x = np.stack([tmpl @ q.T for q in rot]) + rng.uniform(0, 20, size=(64, 1, 3))
    x = x.reshape(-1, 3)
    bond, vres = water_errors(x, np.zeros_like(x), waters, None)
    check("rigid geometry", bond < 1e-12 and vres == 0.0)
    check("nan bond propagates", math.isnan(water_errors(x * math.nan, x, waters, None)[0]))
    box = np.full(3, 24.83)
    check("min image bonds", water_errors(x % box, np.zeros_like(x), waters, box)[0] < 1e-12)
    drift_p = masses[:, None] * np.array([0.3, -0.1, 0.2])
    t = temperatures(drift_p, masses, waters, 0, 6 * 64)
    check("pure translation has no rotation", abs(t[2]) < 1e-9 and t[1] > 0)
    dt = 1.0 / 48.88821291839
    for bits, tol in ((64, 1e-6), (32, 5e-5)):
        states = stressed_states(x, waters, masses, None, dt, bits)
        for name, floor in (("act", 10 * tol), ("loop", tol)):
            q_old, p = (a[waters] for a in states[name])
            unc = q_old + 0.5 * dt * p / masses[waters][..., None]
            diff = float(np.max(np.abs(_np_shake(q_old, unc) - _np_rigid_fit(q_old, unc))))
            logger.info("FR-6 margin bits=%d %s: |H - S| = %.2e A, needs > %.0e", bits, name, diff, floor)
            check(f"FR-6 margin {name} {bits}", diff >= floor)

    # evaluate_controls
    a = np.zeros((1, 4, 3))
    s_pos, h_pos = a + 1e-3, a
    good = {"HH": h_pos, "SS": s_pos, "MIS": h_pos, "L_SS": s_pos, "L_SH": h_pos, "L_HS": h_pos,
            "L_HH": h_pos, "L_HH2": h_pos}  # fmt: skip
    for periodic in (False, True):
        res = evaluate_controls(good, h_pos, s_pos, 1e-6, None, periodic)
        check("controls pass", res["active_s"] and res["active_h"] and res["misroute_tripped"] and res["loop_ok"])
        res = evaluate_controls({**good, "SS": h_pos}, h_pos, s_pos, 1e-6, None, periodic)
        check("horn in S fails active_S", not res["active_s"])
        res = evaluate_controls({**good, "L_SH": s_pos}, h_pos, s_pos, 1e-6, None, periodic)
        check("loop failure is an active_S failure", not res["active_s"] and not res["loop_ok"])
    res = evaluate_controls({**good, "MIS": s_pos}, h_pos, s_pos, 1e-6, None, False)
    check("misroute not tripped is seen", not res["misroute_tripped"])
    res = evaluate_controls({**good, "MIS": s_pos}, h_pos, s_pos, 1e-6, None, True)
    check("periodic misroute not tripped is seen", not res["misroute_tripped"])

    # --- decision rule, against the sidecar -----------------------------------------------------
    sidecar = tomllib.loads(SIDECAR.read_text())
    outcomes = sidecar["outcomes"]
    schema = set(sidecar["result_schema"])
    emitted: set[str] = set()
    seen: set[str] = set()

    def verdict(name: str, expected: str, units: dict[str, Any], results: dict[str, Any],
                failures: dict[str, str] | None = None, smoke: bool = False) -> dict[str, Any]:  # fmt: skip
        r = aggregate(units, results, failures or {}, smoke)
        r.update(schema_version=SCHEMA_VERSION, git_sha="synthetic", git_dirty=False, n_seeds_dhfr=8,
                 pilot_sd=1e-4, underpowered_by_pilot=False, tile_pairs_saturated=False,
                 failed_units=[], n_failed_units=0, reused_units=[], stale_units=[],
                 **provenance([]))  # fmt: skip
        r = finalize(r)
        emitted.update(r)
        matches = [k for k, o in outcomes.items() if not o["is_residual"] and eval_condition(o["condition"], r)]
        check(f"{name}: sidecar matches {matches}", len(matches) <= 1)
        side = matches[0] if matches else "inconclusive_or_invalid"
        check(f"{name}: got {r['verdict']}, sidecar {side}, want {expected}", r["verdict"] == side == expected)
        seen.add(expected)
        return r

    base = _synthetic()
    r = verdict("adopt", "adopt_candidate", *base)
    check("adopt flags", r["controls_ok"] and r["secondary_ok"] and not r["unsafe"] and r["temp_ok"])
    check("planned equals completed", r["planned_cells"] == r["completed_cells"])
    verdict("slow", "improves_too_slow", *_synthetic(speed=1.2))
    verdict("floor", "improves_floor_remains", *_synthetic(drift_s=-0.02))
    verdict("equivalent", "equivalent", *_synthetic(drift_h=-0.001, drift_s=-0.001))
    r = verdict("worse", "unsafe", *_synthetic(drift_h=0.0, drift_s=-0.05))
    check("worse is not shake_broken", not r["shake_broken"] and r["controls_ok"])
    verdict("hot S", "unsafe", *_synthetic(temp_s=305.0))
    r = verdict("cold H", "adopt_candidate", *_synthetic(temp_h=296.0, temp_s=300.0))
    check("S warmer than cold H is not temp_bad", not r["temp_bad"] and r["temp_ok"])
    verdict("wide S", "inconclusive_or_invalid", *_synthetic(jitter_s=0.006))
    verdict("smoke", "inconclusive_or_invalid", *base, smoke=True)

    def mutated(name: str, **fields: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        units, results = base
        check(f"unit {name} exists", name in units)
        return units, {**results, name: {**results[name], **fields}}

    s3a_s, s3a_h = "traj_s3a_hybrid_g0_dt1_S_s0", "traj_s3a_hybrid_g0_dt1_H_s0"
    s2_h = "traj_s2_hybrid_g0_dt1_H_s0"
    verdict("misroute", "inconclusive_or_invalid", *mutated("ctl_s3a_hybrid_g0_dt1", misroute_tripped=False))
    r = verdict("side active_S", "inconclusive_or_invalid", *mutated("ctl_s2_hybrid_g0_dt1", active_s=False))
    check("side active_S blocks only secondary", r["controls_ok"] and not r["secondary_ok"])
    r = verdict("side H", "inconclusive_or_invalid", *mutated(s2_h, bond=np.array([1e-3])))
    check("side H failure", r["controls_ok"] and not r["secondary_ok"] and not r["shake_broken"])
    units, results = base
    verdict("missing", "inconclusive_or_invalid", units, {k: v for k, v in results.items() if k != s3a_h})
    nan = np.array([False])
    r = verdict("NaN in S", "unsafe", *mutated(s3a_s, finite=nan))
    check("NaN in S is shake_broken", r["shake_broken"])
    r = verdict("NaN in H", "inconclusive_or_invalid", *mutated(s3a_h, finite=nan))
    check("NaN in H is not shake_broken", not r["shake_broken"] and not r["controls_ok"])
    r = verdict("S0 S only", "unsafe", units, {k: v for k, v in results.items() if k != "s0c_hybrid_S"},
                {"s0c_hybrid_S": "crash"})  # fmt: skip
    check("S0 crash is shake_broken", r["shake_broken"])
    r = verdict("S0 S timeout", "adopt_candidate", units,
                {k: v for k, v in results.items() if k != "s0c_hybrid_S"}, {"s0c_hybrid_S": "timeout"})  # fmt: skip
    check("timeout never sets shake_broken", not r["shake_broken"])
    verdict("S0 both crash", "adopt_candidate", units,
            {k: v for k, v in results.items() if not k.startswith("s0c_hybrid")},
            {"s0c_hybrid_S": "crash", "s0c_hybrid_H": "crash"})  # fmt: skip
    r = verdict("S velocity", "unsafe", *mutated(s3a_s, vres=np.array([1e-4])))
    check("velocity", r["shake_broken"])
    verdict("S velocity under floor", "adopt_candidate", *mutated(s3a_s, vres=np.array([5e-7])))
    verdict("control S bond", "adopt_candidate", *mutated("traj_s3a_hybrid_g0_dt1_N_s0", bond=np.array([1.0])))
    verdict("skipped GPU test", "inconclusive_or_invalid",
            *mutated(f"s0t_{GPU_TEST}", passed=1, skipped=1))  # fmt: skip
    verdict("S4 routing", "inconclusive_or_invalid", *mutated("s4_route", dist_s_h=0.0))
    r = verdict("S4 S bond", "unsafe", *mutated("s4_speed", bond_s=1.0))
    check("S4 S failure is shake_broken", r["shake_broken"])
    r = verdict("S4 H bond", "inconclusive_or_invalid", *mutated("s4_speed", bond_h=1.0))
    check("S4 H failure", not r["shake_broken"] and not r["controls_ok"])
    r = verdict("nothing ran", "inconclusive_or_invalid", units, {})
    check("missing values are sentinels", r["speed_ratio_hi"] == MISSING and not r["controls_ok"])
    check(f"all outcomes exercised: {set(outcomes) - seen}", set(outcomes) <= seen)
    check(f"schema keys not emitted: {sorted(schema - emitted)}", schema <= emitted)

    # --- AST guard ------------------------------------------------------------------------------
    n_calls = ast_guard(SCRIPT.read_text())
    check(f"AST guard saw {n_calls} calls", n_calls == 3)

    # --- wall-time projection -------------------------------------------------------------------
    small, full = plan_units(8, True), plan_units(24, False)
    every_unit = required_units(full, STAGES)
    measured = dict.fromkeys(required_units(small, STAGES), (10.0, 0.001))
    totals, over = project_jobs(full, every_unit, small, measured)
    check(f"projection covers every unit: {over}", not over)
    check("s0 is projected", math.isclose(totals[0], 10.0 * sum(u["stage"] == "s0" for u in full.values())))
    check("extra steps counted", totals[2] > 10.0 * sum(u["stage"] in ("s3a", "pilot") for u in full.values()))
    check("missing timing is reported", project_jobs(full, every_unit, small, {})[1])
    slow = dict.fromkeys(measured, (10.0, 10.0))
    check("slow unit is reported", project_jobs(full, every_unit, small, slow)[1])

    # --- resume ---------------------------------------------------------------------------------
    check("exit kinds", [classify_exit(c) for c in (0, 1, -6, -11, 3, 4, -9, -15)]
          == ["ok", "crash", "crash", "crash", "harness", "saturated", "killed", "killed"])  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        calls: list[str] = []

        def fake(cmd: list[str], env: dict[str, str], timeout_s: float) -> str:
            spec = json.loads(cmd[cmd.index("--unit") + 1])
            calls.append(spec["name"])
            w4071._save_unit(Path(tmp), spec["name"], cmd[cmd.index("--input-sha") + 1], {
                "x": np.zeros(1),
                "meta": np.array(json.dumps({"env": spec["record_env"], "gpu": spec["record_gpu"]})),
            })  # fmt: skip
            return "ok"

        units = plan_units(8, False)
        for env, want in (({"JAX_X": "1"}, 1), ({"JAX_X": "1"}, 1), ({"JAX_X": "2"}, 2)):
            store = Store(Path(tmp), units, env, "gpu-a", runner=fake)
            check("unit ensured", store.ensure("ic_droplet") is not None)
            check(f"resume runs={len(calls)} want {want}", len(calls) == want)
        for root in ("/checkout/a", "/checkout/b"):
            env = {"JAX_X": "2", "PROLIX_ROOT": root}
            Store(Path(tmp), units, env, "gpu-a", runner=fake).ensure("ic_droplet")
        check("PROLIX_ROOT does not rerun", len(calls) == 2)
        check("loaded with recorded env", "ic_droplet" in load_units(Path(tmp), units)[0])
        (Path(tmp) / "ic_droplet.npz").write_bytes(b"truncated")
        Store(Path(tmp), units, {"JAX_X": "2"}, "gpu-a", runner=fake).ensure("ic_droplet")
        check("bad artifact rerun", len(calls) == 3)
        store = Store(Path(tmp), units, {}, "gpu-a", runner=lambda *_: "timeout")
        check("failure recorded", store.ensure("s0c_hybrid_S") is None)
        check("failure kind", load_units(Path(tmp), units)[1] == {"s0c_hybrid_S": "timeout"})

    check("jax not imported", "jax" not in sys.modules)
    logger.info("self-test passed (%d sidecar outcomes)", len(outcomes))


def _np_shake(old: np.ndarray, new: np.ndarray, iters: int = 12) -> np.ndarray:
    """Independent numpy SHAKE along the old bonds, (W, 3, 3). Self-test only."""
    inc = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]])
    mass = np.array([MASS_O, MASS_H, MASS_H])
    lengths = np.array([ROH, ROH, RHH])
    coupling = (inc / mass) @ inc.T
    s = inc @ old
    g = np.zeros((len(new), 3))
    for _ in range(iters):
        r = inc @ (new + (inc.T @ (g[..., None] * s)) / mass[:, None])
        jac = 2.0 * coupling * (r @ np.swapaxes(s, -1, -2))
        g = g - np.linalg.solve(jac, (np.sum(r * r, axis=-1) - lengths**2)[..., None])[..., 0]
    return new + (inc.T @ (g[..., None] * s)) / mass[:, None]


def _np_rigid_fit(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Mass-weighted rigid fit of the old geometry onto ``new`` (the Horn solver). Self-test only."""
    mass = np.array([MASS_O, MASS_H, MASS_H])
    out = np.empty_like(new)
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        ca, cb = mass @ a / mass.sum(), mass @ b / mass.sum()
        u, _, vt = np.linalg.svd((mass[:, None] * (a - ca)).T @ (b - cb))
        d = np.sign(np.linalg.det(u @ vt))
        out[i] = (a - ca) @ (u @ np.diag([1.0, 1.0, d]) @ vt) + cb
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", help=f"comma separated: {', '.join(STAGES)}, aggregate, all")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--unit-dir", type=Path, help="per-unit results (resume state); no default")
    parser.add_argument("--job-limit-s", type=float, default=43200.0, help="slurm --time, for --smoke")
    parser.add_argument("--smoke", action="store_true", help="every selected unit briefly; gate")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--unit", help=argparse.SUPPRESS)
    parser.add_argument("--input-sha", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)

    if args.self_test:
        self_test()
        return 0
    if args.unit_dir is None:
        parser.error("--unit-dir is required")
    if args.unit:
        return run_unit(json.loads(args.unit), args.unit_dir, args.input_sha)
    if args.out is None:
        parser.error("--out is required")
    stages: list[str] = [*STAGES]
    if args.stage != "all" and not (args.smoke and not args.stage):
        stages = str(args.stage or "").split(",")
    unknown = [s for s in stages if s not in (*STAGES, "aggregate")]
    if unknown:
        parser.error(f"unknown --stage {unknown}")
    return run_stages(stages, args.unit_dir.resolve(), args.out, args.smoke, args.job_limit_s)


if __name__ == "__main__":
    raise SystemExit(main())
