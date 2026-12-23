"""DHFR NVE drift of reference-SHAKE Prolix against OpenMM CUDA (D-25 to D-28, debt 4071).

Spec: ``.praxia/docs/specs/261223_dhfr-nve-drift.md`` (r4). The band and the outcome rules are in the
sidecar ``bench_dhfr_nve_drift.bth.toml``, registered before this file; ``decide`` evaluates those
conditions, so there is no second copy of them here.

It is an add-on to ``bench_water_solver_old_vs_new.py`` (imported, never edited): it copies that
run's Horn and reference-SHAKE units, adds seeds with the same unit code, and adds an OpenMM
reference from the same initial states (``bench_dhfr_nve_drift_openmm.py``).

Stages (``--stage``): ``stage1`` force gate and OpenMM O and ON on the water seeds (plus the 0.5 fs
control when the water S3b cell is absent); ``stage2`` added Prolix units and the other OpenMM
seeds, launched only if the stage rule allows; ``aggregate`` (no GPU). Every invocation writes the
full result over the finished units.

Directories have no defaults: ``--water-dir`` is read only, ``--unit-dir`` holds this spec's Prolix
units, ``--omm-unit-dir`` the system export and the OpenMM units.

The parent process never imports jax. ``--self-test`` uses numpy and fake unit runners. ``--smoke``
is standalone (it reads no water directory; ``--water-dir``, if
given, only guards against writing into it): every unit kind briefly, timings and pass or fail, no drift.
"""

from __future__ import annotations

import argparse
import ast
import copy
import functools
import importlib.metadata
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.benchmarks import bench_water_constraint_4071 as w4071  # noqa: E402
from scripts.benchmarks import bench_water_solver_old_vs_new as h  # noqa: E402

logger = logging.getLogger("dhfr_nve_drift")

SCRIPT = Path(__file__).resolve()
SIDECAR = SCRIPT.with_name(SCRIPT.stem + ".bth.toml")
WORKER = SCRIPT.with_name(SCRIPT.stem + "_openmm.py")
GUARD = SCRIPT.with_name("openmm_cuda_guard.py")
OMM_SHELL = ROOT / "scripts" / "slurm" / "openmm_cuda_python.sh"
BUILDER = ROOT / "scripts" / "benchmarks" / "bench_v34_system_ladder.py"
SCHEMA_VERSION = "dhfr_nve_drift_v1"

# --- Registered constants (sidecar [rules]) ----------------------------------------------------
BAND = 0.001  # kcal/(mol ns dof), D-26
BAND_DESCRIPTIVE = 0.005
FORCE_GATE, FORCE_REPORT = 1e-3, 5e-4
N_MIN, N_MAX = 8, 32
N_DOF = 48381
BOND_TOL = 1e-6
PS = 100.0
AKMA_TIME_UNIT_FS = 48.88821291839  # the export child asserts it equals prolix's value
DTS = {"1": 1.0, "05": 0.5}
FORCE_SEEDS = (0, 1, 2, 3)
BOOTSTRAP_N, BOOTSTRAP_SEED = 10000, 20261223
OMM_TIMEOUT_S = 1800.0
SMOKE_MARKER = ".dhfr_nve_drift_smoke"
CHILD_TIMEOUT_S = 1800.0
CONTROL_KEYS = ("active_s", "active_h", "misroute_tripped")
# The repository files in the harness's code_digests; used for the "no diff since" check.
HASHED_PATHS = (
    "src/prolix",
    "scripts/benchmarks/bench_water_solver_old_vs_new.py",
    "scripts/benchmarks/bench_water_constraint_4071.py",
    "scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py",
    "scripts/benchmarks/openmm_cuda_guard.py",
    "scripts/experiments/bench_dhfr_parity.py",
    "uv.lock",
    "data/pdb/dhfr_jac_benchmark.pdb",
    "data/pdb/dhfr_jac_benchmark_system.xml",
    h.TEST_FILE,
    "tests/conftest.py",
    "tests/physics/conftest.py",
)


HarnessError = h.HarnessError


class Refuse(RuntimeError):
    """The run must not start or continue. Raised before anything is written where FR-2 says so."""


# ================================================================================================
# Statistics
# ================================================================================================


@functools.lru_cache(maxsize=None)
def t_quantile(p: float, df: int) -> float:
    """Student t quantile for ``p`` >= 0.5: Simpson integral of the density, then bisection."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def mass(t: float) -> float:  # P(0 < T < t)
        grid = np.linspace(0.0, t, 2001)
        y = c * (1.0 + grid**2 / df) ** (-(df + 1) / 2)
        return float((grid[1] - grid[0]) / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))

    lo, hi = 0.0, 64.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mass(mid) < p - 0.5 else (lo, mid)
    return 0.5 * (lo + hi)


def interval(values: np.ndarray | None, level: float = 0.95) -> tuple[Any, Any, Any, Any]:
    """``(mean, sd, lo, hi)`` of a two-sided t interval; all None if it cannot be computed."""
    if values is None or len(values) < 2 or not np.all(np.isfinite(values)):
        return None, None, None, None
    n = len(values)
    m, sd = float(np.mean(values)), float(np.std(values, ddof=1))
    half = t_quantile(0.5 + level / 2, n - 1) * sd / math.sqrt(n)
    return m, sd, m - half, m + half


def seed_count(sd: float) -> tuple[int, bool]:
    """FR-3: smallest n in [8, 32] with t * sqrt(2) * s / sqrt(n) <= band/2, else 32, underpowered."""
    if math.isfinite(sd):
        for n in range(N_MIN, N_MAX + 1):
            if t_quantile(0.975, n - 1) * math.sqrt(2.0) * sd / math.sqrt(n) <= BAND / 2.0:
                return n, False
    return N_MAX, True


def bootstrap_indices(n: int) -> np.ndarray:
    return np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, size=(BOOTSTRAP_N, n))


def gain_fields(d_h: np.ndarray | None, d_s: np.ndarray | None) -> tuple[Any, Any, Any, Any]:
    """FR-8: ``|mean D_H| - |mean D_S|``, its paired bootstrap 95% interval and label."""
    if d_h is None or d_s is None:
        return None, None, None, None
    idx = bootstrap_indices(len(d_h))
    boot = np.abs(d_h[idx].mean(axis=1)) - np.abs(d_s[idx].mean(axis=1))
    lo, hi = (float(q) for q in np.quantile(boot, [0.025, 0.975]))
    mean = float(abs(d_h.mean()) - abs(d_s.mean()))
    if lo > BAND:
        label = "gain"
    elif hi < -BAND:
        label = "worse"
    else:
        label = "equivalent" if lo >= -BAND and hi <= BAND else "unclear"
    return mean, lo, hi, label


def ratio_fields(d05: np.ndarray | None, d1: np.ndarray | None) -> tuple[Any, Any, Any]:
    """FR-8: ``|mean D_0.5| / |mean D_1|``; null when the 1 fs interval includes zero.

    Single-seed absolute values are never averaged (FR-7).
    """
    if d05 is None or d1 is None:
        return None, None, None
    _, _, lo1, hi1 = interval(d1)
    if lo1 is None or lo1 <= 0.0 <= hi1:
        return None, None, None
    idx = bootstrap_indices(len(d1))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.abs(d05[idx].mean(axis=1)) / np.abs(d1[idx].mean(axis=1))
    lo, hi = (float(q) for q in np.quantile(boot, [0.025, 0.975]))
    return float(abs(d05.mean()) / abs(d1.mean())), lo, hi


# ================================================================================================
# Decision: the sidecar's own conditions, with SQL three-valued logic
# ================================================================================================


def _tri(node: ast.AST, fields: dict[str, Any]) -> Any:
    """Evaluate one node of a condition; None is SQL NULL."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return fields[node.id]
    if isinstance(node, ast.UnaryOp):
        value = _tri(node.operand, fields)
        if value is None:
            return None
        return (not value) if isinstance(node.op, ast.Not) else -value
    if isinstance(node, ast.BoolOp):
        values = [_tri(v, fields) for v in node.values]
        decisive = isinstance(node.op, ast.Or)  # True decides OR, False decides AND
        if any(v is not None and bool(v) is decisive for v in values):
            return decisive
        return None if any(v is None for v in values) else not decisive
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        a, b = _tri(node.left, fields), _tri(node.comparators[0], fields)
        if a is None or b is None:
            return None
        ops = {ast.Eq: a == b, ast.Gt: a > b, ast.Lt: a < b, ast.GtE: a >= b, ast.LtE: a <= b}
        return ops[type(node.ops[0])]
    raise ValueError(f"unsupported condition node {ast.dump(node)}")


def condition_holds(condition: str, fields: dict[str, Any]) -> bool:
    expr = condition
    for sql, py in ((" = ", " == "), ("AND", "and"), ("OR", "or"), ("NOT", "not"), ("TRUE", "True"),
                    ("true", "True"), ("false", "False")):  # fmt: skip
        expr = expr.replace(sql, py)
    return _tri(ast.parse(expr, mode="eval").body, fields) is True


def decide(r: dict[str, Any], band: float = BAND) -> str:
    """First sidecar outcome that holds. ``band`` other than 0.001 is descriptive only (FR-8)."""
    for name, spec in tomllib.loads(SIDECAR.read_text())["outcomes"].items():
        if condition_holds(spec["condition"].replace(f"{BAND:g}", f"{band:g}"), r):
            return name
    raise HarnessError("no outcome holds; the residual condition is missing")


def band_flags(r: dict[str, Any], band: float) -> dict[str, Any]:
    """The FR-7 predicates at another band (descriptive)."""

    def inside(q: str) -> bool | None:
        vals = [r[f"{q}_dt{t}_{s}"] for t in DTS for s in ("lo95", "hi95")]
        if any(v is None for v in vals):
            return None
        return all(-band <= v <= band for v in vals)

    def beyond(q: str, t: str, pct: str) -> int:
        lo, hi = r.get(f"{q}_dt{t}_lo{pct}"), r.get(f"{q}_dt{t}_hi{pct}")
        if lo is None or hi is None:
            return 0
        return 1 if lo > band else (-1 if hi < -band else 0)

    ref_in, s_c, s_d = inside("D_O"), inside("C_S"), inside("D_S")
    h_c, h_d = inside("C_H"), inside("D_H")
    have_s = all(r.get(f"{q}_dt{t}_lo975") is not None for q in ("C_S", "D_S") for t in DTS)
    hi1 = r["C_H_dt1_hi95"]
    return {
        "band005_reference_ok": ref_in,
        "band005_ref_out": None if ref_in is None else any(beyond("D_O", t, "95") != 0 for t in DTS),
        "band005_residual_S": any(
            beyond("C_S", t, "975") != 0 and beyond("C_S", t, "975") == beyond("D_S", t, "975")
            for t in DTS
        ) if have_s else None,
        "band005_S_in": None if s_c is None or s_d is None else s_c and s_d,
        "band005_H_in": None if h_c is None or h_d is None else h_c and h_d,
        "band005_H1_out": None if hi1 is None else hi1 < -band,
    }  # fmt: skip


# ================================================================================================
# Plan
# ================================================================================================


def pilot_units() -> dict[str, dict[str, Any]]:
    return {k: v for k, v in h.plan_units(8, False).items() if v["stage"] == "pilot"}


def ic_name(k: int) -> str:
    return f"ic_dhfr_s{k}"


def traj_name(t: str, arm: str, k: int) -> str:
    if arm == "N":
        return f"traj_s3a_hybrid_g0_dt1_N1e-3_s{k}"
    stage = "s3a" if t == "1" else "s3b"
    return f"traj_{stage}_hybrid_g0_dt{DTS[t]:g}_{arm}_s{k}"


CTL_1 = "ctl_s3a_hybrid_g0_dt1"
CTL_05 = "ctl_s3b_hybrid_g0_dt0.5"


def prolix_units(n: int, smoke: bool = False) -> dict[str, dict[str, Any]]:
    """The harness plan for ``n`` seeds plus this spec's added entries (FR-4)."""
    units = h.plan_units(n, smoke)
    count = 1 if smoke else n
    for k in range(count):
        ic = ic_name(k)
        if ic not in units:
            raise HarnessError(f"{ic} is not in the harness plan")
        for t, arm in (("05", "H"), ("05", "S")):
            name = traj_name(t, arm, k)
            if name not in units:
                entry = copy.deepcopy(units[traj_name(t, arm, 0)])
                entry.update(name=name, seeds=[k], deps=[ic])
                units[name] = entry
        drain = copy.deepcopy(units[f"traj_s3a_hybrid_g0_dt1_N_s{k}"])
        drain.update(name=traj_name("1", "N", k), delta=BAND)
        units[drain["name"]] = drain
    return units


def s3b_cell() -> list[str]:
    """The water units of the 0.5 fs cell, control first."""
    return [CTL_05, *(traj_name("05", a, k) for a in "HS" for k in range(4))]


def water_dependencies(n_water: int) -> list[str]:
    """FR-2: required water units, without the optional S3b cell."""
    pilot = [n for n, u in pilot_units().items() if u["kind"] == "traj"]
    s3a = [traj_name("1", a, k) for a in "HS" for k in range(n_water)]
    return [*pilot, *s3a, CTL_1]


def closure(units: dict[str, dict[str, Any]], names: list[str]) -> list[str]:
    """``names`` with all dependencies, dependencies first."""
    out: list[str] = []

    def visit(name: str) -> None:
        if name not in out:
            for dep in units[name]["deps"]:
                visit(dep)
            out.append(name)

    for name in names:
        visit(name)
    return out


def added_names(n: int, n_water: int, s3b_local: bool) -> list[str]:
    """Stage 2 Prolix trajectories (the 0.5 fs control of an absent cell belongs to stage 1)."""
    names = [traj_name("1", a, k) for a in "HS" for k in range(n_water, n)]
    names += [traj_name("05", a, k) for a in "HS" for k in range(0 if s3b_local else 4, n)]
    return names + [traj_name("1", "N", k) for k in range(n)]


def omm_units(seeds: range, ps: float = PS) -> list[dict[str, Any]]:
    scale = math.exp(-(BAND / h.KT) * h.SAMPLE_FS * 1e-6)  # g per ns over one 100 fs interval
    return [
        {"name": f"omm_{arm}_dt{t}_s{k}", "arm": arm, "dt_fs": dt, "seed": k, "ps": ps,
         "sample_fs": h.SAMPLE_FS, "velocity_scale": scale if arm == "ON" else 1.0}
        for t, dt in DTS.items() for arm in ("O", "ON") for k in seeds
    ]  # fmt: skip


# ================================================================================================
# Runtime and execution
# ================================================================================================


@dataclass
class Runtime:
    """Everything the parent takes from the machine, so the self-test can replace it."""

    env: dict[str, str]
    gpu: str
    omm_python: str | None = None
    prolix_runner: Callable[[list[str], dict[str, str], float], str] = h.run_child
    child_runner: Callable[[list[str], dict[str, str], float], str] = h.run_child
    omm_runner: Callable[[list[str], dict[str, str], float], str] = h.run_child
    omm_version: str | None = None
    git_same: Callable[[str], bool] | None = None

    def omm_env(self) -> dict[str, str]:
        env = dict(self.env)
        if self.omm_python:
            env["PROLIX_OPENMM_PYTHON"] = self.omm_python  # the worker subprocess only
        return env

    def openmm_version(self) -> str:
        if self.omm_version is None:
            out = subprocess.run(
                ["bash", str(OMM_SHELL), str(WORKER), "--probe"], env=self.omm_env(), cwd=ROOT,
                capture_output=True, text=True, check=True, timeout=300,
            ).stdout  # fmt: skip
            self.omm_version = json.loads(out.strip().splitlines()[-1])["openmm_version"]
        return self.omm_version

    def same_since(self, sha: str) -> bool:
        if self.git_same is not None:
            return self.git_same(sha)
        cmd = ["git", "-C", str(ROOT), "diff", "--quiet", sha, "--", *HASHED_PATHS]
        return subprocess.run(cmd, check=False, timeout=120).returncode == 0


def check_environment(env: dict[str, str]) -> None:
    h.check_parent_env(env)
    if "PROLIX_OPENMM_PYTHON" in env:
        raise Refuse("unset PROLIX_OPENMM_PYTHON; pass --omm-python (FR-2: it would enter the hash)")


def check_paths(water_dir: Path, *others: Path) -> None:
    """FR-2: no output may equal, contain or lie inside the water directory."""
    w = water_dir.resolve()
    for other in others:
        o = other.resolve()
        if o == w or o.is_relative_to(w) or w.is_relative_to(o):
            raise Refuse(f"{other} overlaps the water directory {water_dir}")


def dependency_shas(
    unit_dir: Path, units: dict[str, dict[str, Any]], names: list[str], env: dict[str, str], gpu: str
) -> dict[str, str]:
    """Read-only check with the current environment and GPU, as ``Store.ensure`` computes it."""
    shas: dict[str, str] = {}
    for name in closure(units, names):
        unit = units[name]
        sha = h.unit_input_sha(
            unit, {d: shas[d] for d in unit["deps"]}, h.child_env(unit, env), gpu
        )
        found = w4071._load_unit(unit_dir, name, sha)
        if found is None:
            raise Refuse(
                f"water unit {name} is missing or does not match this environment (GPU {gpu!r}, "
                "PROLIX_*, JAX_*, XLA_FLAGS, code, lock, venv location). Nothing was written."
            )
        shas[name] = found[1]
    return shas


def read_water_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text())
    bad = [k for k, want in (("smoke", False), ("controls_ok", True), ("shake_broken", False),
                             ("unsafe", False)) if result.get(k) is not want]  # fmt: skip
    if bad:
        raise Refuse(f"water result is not clean: {', '.join(f'{k}={result.get(k)!r}' for k in bad)}")
    return result


def controls_show(unit_dir: Path, name: str) -> bool:
    with np.load(unit_dir / f"{name}.npz") as z:
        return all(bool(z[k]) for k in CONTROL_KEYS)


def take_water(
    water_dir: Path, water_result: Path, unit_dir: Path, rt: Runtime
) -> tuple[int, int, bool, bool]:
    """FR-2 and FR-10: check everything, then copy. Returns ``(n, n_water, underpowered, s3b_local)``."""
    result = read_water_result(water_result)
    if result.get("schema_version") != h.SCHEMA_VERSION:
        raise Refuse(f"water schema_version {result.get('schema_version')!r}")
    pilot = pilot_units()
    n_pilot, sd, _ = h.pilot_result(h.load_units(water_dir, pilot)[0], pilot, False)
    n_water = result.get("n_seeds_dhfr")
    if n_pilot is None or n_water != n_pilot:
        raise Refuse(f"water result n_seeds_dhfr={n_water} does not belong to {water_dir} (pilot {n_pilot})")
    if not rt.same_since(str(result.get("git_sha"))):
        raise Refuse(f"hashed files differ from the water result's git_sha {result.get('git_sha')}")
    n_star, under = seed_count(sd)
    n = max(n_star, n_water)

    units = prolix_units(n)
    cell = s3b_cell()
    present = [c for c in cell if any((water_dir / f"{c}{ext}").exists()
                                      for ext in (".npz", ".json", ".fail.json"))]  # fmt: skip
    s3b_local = not present
    names = water_dependencies(n_water) + ([] if s3b_local else cell)
    shas = dependency_shas(water_dir, units, names, rt.env, rt.gpu)
    for ctl in [CTL_1] + ([] if s3b_local else [CTL_05]):
        if not controls_show(water_dir, ctl):
            raise Refuse(f"water control {ctl} does not show {', '.join(CONTROL_KEYS)}")

    # Nothing has been written up to here. Check existing copies before the first write.
    for name, sha in shas.items():
        dst = unit_dir / f"{name}.npz"
        if dst.is_file() and h._sha_file(dst) != sha:
            raise Refuse(f"{dst} differs from the water unit; refusing to replace it")
    unit_dir.mkdir(parents=True, exist_ok=True)
    for name in shas:
        for ext in (".npz", ".json"):
            w4071._atomic_write(unit_dir / f"{name}{ext}", (water_dir / f"{name}{ext}").read_bytes())
    record = {"water_dir": str(water_dir.resolve()), "units": list(shas), "s3b_local": s3b_local}
    w4071._atomic_write(unit_dir / "water_units.json", json.dumps(record).encode())
    return n, n_water, under, s3b_local


def export_input_sha() -> str:
    try:
        openmm = importlib.metadata.version("openmm")
    except importlib.metadata.PackageNotFoundError:
        openmm = "absent"
    payload = {"code": h.code_digests(), "builder": h._sha_file(BUILDER), "driver": h._sha_file(SCRIPT),
               "openmm": openmm, "jax": importlib.metadata.version("jax")}  # fmt: skip
    return w4071._sha256(json.dumps(payload, sort_keys=True).encode())


def load_export(omm_dir: Path) -> tuple[dict[str, Any], str] | None:
    """Arrays of the export unit (with ``xml_sha256``), if its stamp and the XML agree."""
    found = w4071._load_unit(omm_dir, "export", export_input_sha())
    xml = omm_dir / "system.xml"
    if found is None or not xml.is_file() or h._sha_file(xml) != str(found[0]["xml_sha256"]):
        return None
    return found


def ensure_export(omm_dir: Path, rt: Runtime) -> None:
    omm_dir.mkdir(parents=True, exist_ok=True)
    if load_export(omm_dir) is None:
        cmd = [sys.executable, str(SCRIPT), "--child", "export", "--child-dir", str(omm_dir),
               "--input-sha", export_input_sha()]  # fmt: skip
        kind = rt.child_runner(cmd, rt.env, CHILD_TIMEOUT_S)
        if kind != "ok" or load_export(omm_dir) is None:
            raise HarnessError(f"system export failed: {kind}")


FORCE_UNIT = {"name": "force_prolix", "kind": "force", "path": "hybrid", "deps": [ic_name(k) for k in FORCE_SEEDS]}


def artifact_sha(directory: Path, name: str) -> str | None:
    path = directory / f"{name}.npz"
    return h._sha_file(path) if path.is_file() else None


def force_prolix_sha(unit_dir: Path, env: dict[str, str], gpu: str) -> str | None:
    deps = {d: artifact_sha(unit_dir, d) for d in FORCE_UNIT["deps"]}
    if any(v is None for v in deps.values()):
        return None
    unit = {**FORCE_UNIT, "driver": h._sha_file(SCRIPT)}
    return h.unit_input_sha(unit, {k: str(v) for k, v in deps.items()}, env, gpu)


def ensure_force_prolix(unit_dir: Path, rt: Runtime) -> str:
    """Run the Prolix half of the force gate unless its stamp matches. Returns a failure or ''."""
    sha = force_prolix_sha(unit_dir, rt.env, rt.gpu)
    if sha is None:
        return "force_prolix inputs-missing"
    if w4071._load_unit(unit_dir, "force_prolix", sha) is None:
        cmd = [sys.executable, str(SCRIPT), "--child", "force", "--child-dir", str(unit_dir),
               "--input-sha", sha, "--child-env", json.dumps({"env": h.hashed_env(rt.env), "gpu": rt.gpu})]  # fmt: skip
        kind = rt.child_runner(cmd, rt.env, CHILD_TIMEOUT_S)
        if kind != "ok" or w4071._load_unit(unit_dir, "force_prolix", sha) is None:
            logger.error("unit force_prolix failed: %s", kind)
            return f"force_prolix {'harness' if kind == 'ok' else kind}"
    return ""


def omm_state(ic_dir: Path, omm_dir: Path, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
    """``(positions nm, velocities nm/ps)`` of one initial state, shaped (1, atoms, 3)."""
    export = load_export(omm_dir)
    path = ic_dir / f"{ic_name(seed)}.npz"
    if export is None or not path.is_file():
        return None
    x, p = h.load_ic(ic_dir, ic_name(seed))
    masses = export[0]["masses"]
    pos = np.asarray(x[0], dtype=np.float64) / 10.0
    vel = np.asarray(p[0], dtype=np.float64) / masses[:, None] / (0.01 * AKMA_TIME_UNIT_FS)
    return pos[None], vel[None]


def omm_job(
    unit: dict[str, Any], ic_dir: Path, omm_dir: Path, gpu: str, version: str
) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """The job of an OpenMM unit and its input arrays; ``input_sha`` covers all of them (FR-9)."""
    seeds = list(FORCE_SEEDS) if unit["name"] == "force_omm" else [unit["seed"]]
    states = [omm_state(ic_dir, omm_dir, k) for k in seeds]
    export = load_export(omm_dir)
    if export is None or any(s is None for s in states):
        return None
    arrays = {"pos_nm": np.concatenate([s[0] for s in states]),
              "vel_nm_ps": np.concatenate([s[1] for s in states])}  # fmt: skip
    precision = "double" if unit["name"] == "force_omm" else "mixed"
    payload = {
        "worker": h._sha_file(WORKER), "guard": h._sha_file(GUARD), "xml": str(export[0]["xml_sha256"]),
        "ic": [artifact_sha(ic_dir, ic_name(k)) for k in seeds],
        "pos": w4071._sha256(arrays["pos_nm"].tobytes()), "vel": w4071._sha256(arrays["vel_nm_ps"].tobytes()),
        "unit": unit, "openmm": version, "gpu": gpu, "precision": precision,
    }  # fmt: skip
    job = {
        **unit, "mode": "forces" if unit["name"] == "force_omm" else "traj", "precision": precision,
        "xml": str(omm_dir / "system.xml"), "xml_sha256": str(export[0]["xml_sha256"]), "gpu": gpu,
        "out_dir": str(omm_dir), "input_sha": w4071._sha256(json.dumps(payload, sort_keys=True).encode()),
    }  # fmt: skip
    return job, arrays


def ensure_omm(unit: dict[str, Any], ic_dir: Path, omm_dir: Path, rt: Runtime) -> str:
    """Run one OpenMM unit in its own process unless its stamp matches. Returns a failure or ''."""
    built = omm_job(unit, ic_dir, omm_dir, rt.gpu, rt.openmm_version())
    name = unit["name"]
    if built is None:
        return f"{name} inputs-missing"
    job, arrays = built
    if w4071._load_unit(omm_dir, name, job["input_sha"]) is not None:
        return ""
    inputs = omm_dir / f".{name}.inputs.npz"
    w4071._atomic_write(inputs, w4071._npz_bytes(arrays))
    job_path = omm_dir / f".{name}.job.json"
    w4071._atomic_write(job_path, json.dumps({**job, "inputs": str(inputs)}).encode())
    logger.info("running unit %s", name)
    t0 = time.perf_counter()
    cmd = ["bash", str(OMM_SHELL), str(WORKER), "--job", str(job_path)]
    kind = rt.omm_runner(cmd, rt.omm_env(), OMM_TIMEOUT_S)
    wall = time.perf_counter() - t0
    inputs.unlink(missing_ok=True)
    job_path.unlink(missing_ok=True)
    if kind != "ok" or w4071._load_unit(omm_dir, name, job["input_sha"]) is None:
        logger.error("unit %s failed: %s", name, kind)
        return f"{name} {'harness' if kind == 'ok' else kind}"
    w4071._atomic_write(omm_dir / f"{name}.wall.json", json.dumps({"seconds": wall}).encode())
    return ""


FORCE_OMM = {"name": "force_omm"}


def load_omm(
    units: list[dict[str, Any]], ic_dir: Path, omm_dir: Path
) -> dict[str, dict[str, Any]]:
    """Valid OpenMM results, checked with the GPU and version recorded in each (no GPU needed)."""
    out: dict[str, dict[str, Any]] = {}
    for unit in units:
        path = omm_dir / f"{unit['name']}.npz"
        if not path.is_file():
            continue
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
        built = omm_job(unit, ic_dir, omm_dir, meta["gpu"], meta["openmm_version"])
        if built is None:
            continue
        found = w4071._load_unit(omm_dir, unit["name"], built[0]["input_sha"])
        if found is not None:
            out[unit["name"]] = found[0]
    return out


# ================================================================================================
# Aggregation (numpy only)
# ================================================================================================


def schema_keys() -> list[str]:
    return list(tomllib.loads(SIDECAR.read_text())["result_schema"])


def empty_result(smoke: bool) -> dict[str, Any]:
    """Every schema field, null where nothing was measured (FR-1)."""
    sidecar = tomllib.loads(SIDECAR.read_text())
    r: dict[str, Any] = dict.fromkeys(sidecar["result_schema"])
    reg = sidecar["registration"]
    sha, dirty = h.resolve_git_provenance(ROOT)
    r.update(
        schema_version=SCHEMA_VERSION, smoke=smoke, stage_reached=1, ref_gate_ok=False,
        system_ok=False, controls_ok=False, damping_controls_ok=False, water_controls_ok=False,
        s3a_seen_before_registration=reg["s3a_seen_before_registration"],
        s3b_seen_before_registration=reg["s3b_seen_before_registration"],
        prospective_1fs=not reg["s3a_seen_before_registration"],
        prospective_05fs=not reg["s3b_seen_before_registration"],
        git_sha=sha or "unknown", git_dirty=dirty,
        jax_version=importlib.metadata.version("jax"), reused_units=[], failed_units=[],
    )  # fmt: skip
    return r


def aggregate(
    water_result: Path, unit_dir: Path, omm_dir: Path, *, stage2: bool, failed: list[str] | None = None
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Result fields and per-seed series over finished units. ``stage2`` selects the unit set."""
    r = empty_result(False)
    r["failed_units"] = list(failed or [])
    series: dict[str, np.ndarray] = {}
    water = json.loads(water_result.read_text())
    record_path = unit_dir / "water_units.json"
    if not record_path.is_file():
        r["verdict"] = decide(r)
        return r, series
    record = json.loads(record_path.read_text())
    pilot = pilot_units()
    n_pilot, sd, _ = h.pilot_result(h.load_units(unit_dir, pilot)[0], pilot, False)
    n_water = water.get("n_seeds_dhfr")
    if n_pilot is None or n_water != n_pilot:
        r["verdict"] = decide(r)
        return r, series
    n_star, under = seed_count(sd)
    n = max(n_star, n_water)
    r.update(stage_reached=2 if stage2 else 1, n_seeds=n, n_seeds_water=n_water, pilot_sd=sd,
             underpowered=under, water_git_sha=water.get("git_sha"))  # fmt: skip

    # --- units of the launched stages ------------------------------------------------------------
    units = prolix_units(n)
    s3b_local = bool(record["s3b_local"])
    names = list(record["units"]) + ([CTL_05] if s3b_local else [])
    if stage2:
        names += added_names(n, n_water, s3b_local)
    names = closure(units, names)
    results = h.load_units(unit_dir, {k: units[k] for k in names})[0]
    seeds = range(n if stage2 else n_water)
    plan = omm_units(seeds)
    omm = load_omm([*plan, FORCE_OMM], unit_dir, omm_dir)
    export = load_export(omm_dir)
    force = None
    fp = unit_dir / "force_prolix.npz"
    if fp.is_file():
        with np.load(fp) as z:
            meta = json.loads(str(z["meta"]))
        sha = force_prolix_sha(unit_dir, meta["env"], meta["gpu"])
        force = None if sha is None else w4071._load_unit(unit_dir, "force_prolix", sha)

    planned = [*names, "export", "force_prolix", "force_omm", *(u["name"] for u in plan)]
    done = set(results) | set(omm) | ({"export"} if export else set()) | ({"force_prolix"} if force else set())
    r["planned_cells"] = len(planned)
    r["completed_cells"] = len(done & set(planned))
    missing = sorted(set(planned) - done - {f.split()[0] for f in r["failed_units"]})
    r["failed_units"] += [f"{m} missing" for m in missing]
    r["reused_units"] = [f"{name} from {Path(record['water_dir']) / (name + '.npz')}" for name in record["units"]]
    if export:
        r["system_xml_sha256"] = str(export[0]["xml_sha256"])

    # --- force gate ------------------------------------------------------------------------------
    force_ok = False
    if force is not None and "force_omm" in omm:
        f_p, f_o = force[0]["forces"], omm["force_omm"]["forces"]
        rel = np.linalg.norm((f_p - f_o).reshape(len(f_o), -1), axis=1) / np.linalg.norm(
            f_o.reshape(len(f_o), -1), axis=1
        )
        if np.all(np.isfinite(rel)) and len(rel) == len(FORCE_SEEDS):
            r["force_rel_l2_max"] = float(rel.max())
            r["force_le_5e4"] = bool(rel.max() <= FORCE_REPORT)
            force_ok = bool(rel.max() <= FORCE_GATE)

    # --- drifts ----------------------------------------------------------------------------------
    def cell(engine: str, t: str, arm: str, half: int = 0) -> np.ndarray | None:
        """Per-seed drift of one arm over the planned seeds, or None if any seed is unusable."""
        if engine == "prolix":
            return h._slopes(results, [traj_name(t, arm, k) for k in seeds], N_DOF, False, half=half)
        return h._slopes(omm, [f"omm_{arm}_dt{t}_s{k}" for k in seeds], N_DOF, False, half=half)

    slopes: dict[tuple[str, str], np.ndarray | None] = {}
    for t in DTS:
        slopes["O", t], slopes["ON", t] = cell("omm", t, "O"), cell("omm", t, "ON")
        # A stage 1 report has no Prolix drift: the copied 1 fs units must not yield a contrast.
        slopes["H", t] = cell("prolix", t, "H") if stage2 else None
        slopes["S", t] = cell("prolix", t, "S") if stage2 else None
    n_drain = cell("prolix", "1", "N") if stage2 else None

    for t in DTS:
        d_o = slopes["O", t]
        quantities = {"D_S": slopes["S", t], "D_H": slopes["H", t], "D_O": d_o}
        for q, arm in (("C_S", "S"), ("C_H", "H")):
            a = slopes[arm, t]
            quantities[q] = None if a is None or d_o is None else a - d_o
        for q, v in quantities.items():
            m, s, lo, hi = interval(v)
            r.update({f"{q}_dt{t}_mean": m, f"{q}_dt{t}_sd": s, f"{q}_dt{t}_lo95": lo,
                      f"{q}_dt{t}_hi95": hi})  # fmt: skip
            if q in ("D_S", "C_S"):
                _, _, r[f"{q}_dt{t}_lo975"], r[f"{q}_dt{t}_hi975"] = interval(v, 0.975)
        for c, q in (("CS", "C_S"), ("CH", "C_H")):
            v = quantities[q]
            if v is not None:
                k = len(v)
                unit = r[f"{q}_dt{t}_sd"] / math.sqrt(k)
                r[f"halfwidth_{c}_dt{t}"] = t_quantile(0.975, k - 1) * unit
                r[f"mde_{c}_dt{t}"] = (t_quantile(0.975, k - 1) + t_quantile(0.80, k - 1)) * unit
        mean, lo, hi, label = gain_fields(slopes["H", t], slopes["S", t])
        r.update({f"gain_dt{t}_mean": mean, f"gain_dt{t}_lo95": lo, f"gain_dt{t}_hi95": hi,
                  f"gain_dt{t}_label": label})  # fmt: skip
        for arm, engine in (("H", "prolix"), ("S", "prolix"), ("O", "omm")):
            for half in (1, 2):
                v = cell(engine, t, arm, half) if engine == "omm" or stage2 else None
                r[f"D_{arm}_dt{t}_half{half}"] = None if v is None else float(v.mean())
    for arm in ("H", "S", "O"):
        key = f"ratio_{arm}_05_over_1"
        r[key], r[f"{key}_lo95"], r[f"{key}_hi95"] = ratio_fields(slopes[arm, "05"], slopes[arm, "1"])

    # --- damping controls ------------------------------------------------------------------------
    def damping(tag: str, drained: np.ndarray | None, plain: np.ndarray | None) -> None:
        if drained is None or plain is None:
            r[f"damp_{tag}_ok"] = None
            return
        m, _, lo, hi = interval(drained - plain)
        ratio = m / -BAND
        r.update({f"damp_{tag}_mean": m, f"damp_{tag}_lo95": lo, f"damp_{tag}_hi95": hi,
                  f"damp_{tag}_ratio": ratio,
                  f"damp_{tag}_ok": bool(hi < 0 and h.NEG_RATIO_LO <= ratio <= h.NEG_RATIO_HI)})  # fmt: skip

    damping("prolix_dt1", n_drain, slopes["S", "1"])
    damping("omm_dt1", slopes["ON", "1"], slopes["O", "1"])
    damping("omm_dt05", slopes["ON", "05"], slopes["O", "05"])
    r["damping_controls_ok"] = all(
        r[f"damp_{d}_ok"] is True for d in ("prolix_dt1", "omm_dt1", "omm_dt05")
    )

    # --- flags -----------------------------------------------------------------------------------
    def complete(res: dict[str, dict[str, Any]], unit_names: list[str]) -> bool:
        return all(name in res and h._finite(res, name) for name in unit_names)

    def shows(name: str) -> bool:
        return name in results and all(bool(results[name][k]) for k in CONTROL_KEYS)

    water_clean = all(water.get(k) is w for k, w in (("smoke", False), ("controls_ok", True),
                                                     ("shake_broken", False), ("unsafe", False)))  # fmt: skip
    water_ctl = [CTL_1] + ([] if s3b_local else [CTL_05])
    r["water_controls_ok"] = bool(water_clean and all(shows(c) for c in water_ctl))
    worker_ok = bool(omm) and all(json.loads(str(v["meta"]))["assertions_ok"] for v in omm.values())
    r["ref_gate_ok"] = bool(
        force_ok and worker_ok and complete(omm, [u["name"] for u in plan if u["arm"] == "O"])
    )
    prolix_hs = [traj_name(t, a, k) for t in DTS for a in "HS" for k in range(n)]
    prolix_all = [v for v in results.values() if "bond" in v]
    r["system_ok"] = bool(
        stage2 and r["ref_gate_ok"] and r["water_controls_ok"] and shows(CTL_1) and shows(CTL_05)
        and complete(results, prolix_hs)
        and complete(omm, [u["name"] for u in omm_units(range(n)) if u["arm"] == "O"])
        and all(float(np.max(v["bond"])) <= BOND_TOL for v in prolix_all)
    )
    r["controls_ok"] = bool(
        r["system_ok"] and r["damping_controls_ok"]
        and complete(results, [traj_name("1", "N", k) for k in range(n)])
        and complete(omm, [u["name"] for u in plan if u["arm"] == "ON"])
    )

    # --- provenance, verdict, series -------------------------------------------------------------
    metas = [json.loads(str(v["meta"])) for v in omm.values()]
    if metas:
        r["openmm_platform"] = ",".join(sorted({m["platform"] for m in metas}))
        precisions = {json.loads(str(v["meta"]))["precision"] for k, v in omm.items() if k != "force_omm"}
        r["openmm_precision"] = ",".join(sorted(precisions)) or None
        r["openmm_version"] = ",".join(sorted({m["openmm_version"] for m in metas}))
    gpus = {m["gpu"] for m in metas}
    gpus |= {json.loads(str(v["meta"])).get("gpu") for v in results.values() if "meta" in v} - {None}
    r["gpu_model"] = ",".join(sorted(gpus)) or None
    r.update(band_flags(r, BAND_DESCRIPTIVE))
    r["band005_verdict"] = decide(r, BAND_DESCRIPTIVE)
    r["verdict"] = decide(r)
    for name, v in {**{k: results[k] for k in results if k.startswith("traj_")}, **omm}.items():
        for key in ("t_ps", "etot", "epot", "ekin"):
            if key in v:
                series[f"{name}__{key}"] = np.asarray(v[key])
    return r, series


def write_result(r: dict[str, Any], series: dict[str, np.ndarray], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if series:
        data = w4071._npz_bytes(series)
        w4071._atomic_write(out.parent / "series.npz", data)
        r["series_sha256"] = w4071._sha256(data)
    payload = json.dumps(w4071._json_safe(r), indent=2, allow_nan=False).encode()
    w4071._atomic_write(out, payload)
    if os.environ.get("BTH_RESULTS_PATH"):
        w4071._atomic_write(Path(os.environ["BTH_RESULTS_PATH"]), payload)


def stage_rule(r: dict[str, Any]) -> list[str]:
    """Reasons stage 2 must not launch, from a stage 1 view. Reads no Prolix drift."""
    bad = []
    if not r["ref_gate_ok"]:
        bad.append("ref_gate_ok is false")
    ref_out = [t for t in DTS if r[f"D_O_dt{t}_lo95"] is None
               or r[f"D_O_dt{t}_lo95"] > BAND or r[f"D_O_dt{t}_hi95"] < -BAND]  # fmt: skip
    if ref_out:
        bad.append(f"ref_out or unmeasured at dt {', '.join(ref_out)}")
    if not r["water_controls_ok"]:
        bad.append("water controls")
    return bad


def run_stage(
    stage: str, *, water_dir: Path, water_result: Path, unit_dir: Path, omm_dir: Path, out: Path,
    rt: Runtime,
) -> int:  # fmt: skip
    check_paths(water_dir, unit_dir, omm_dir, out, out.parent / "series.npz")
    if stage == "aggregate":
        marker = (unit_dir / "stage2.json").is_file()
        r, series = aggregate(water_result, unit_dir, omm_dir, stage2=marker)
        write_result(r, series, out)
        logger.info("verdict=%s completed=%s/%s", r["verdict"], r["completed_cells"], r["planned_cells"])
        return 0

    check_environment(rt.env)
    n, n_water, _, s3b_local = take_water(water_dir, water_result, unit_dir, rt)
    units = prolix_units(n)
    store = h.Store(unit_dir, units, rt.env, rt.gpu, runner=rt.prolix_runner)
    failed: list[str] = []
    launched2 = (unit_dir / "stage2.json").is_file()

    ensure_export(omm_dir, rt)
    if s3b_local:
        store.ensure(CTL_05)
    failed.append(ensure_force_prolix(unit_dir, rt))
    for unit in [FORCE_OMM, *omm_units(range(n_water))]:
        failed.append(ensure_omm(unit, unit_dir, omm_dir, rt))

    if stage == "stage2":
        view, _ = aggregate(water_result, unit_dir, omm_dir, stage2=False)
        reasons = stage_rule(view)
        if s3b_local and not (
            (unit_dir / f"{CTL_05}.npz").is_file() and controls_show(unit_dir, CTL_05)
        ):
            reasons.append(f"{CTL_05} did not pass")
        if reasons:
            logger.error("stage 2 not launched: %s", "; ".join(reasons))
        else:
            marker = {"n": n, "n_water": n_water}
            w4071._atomic_write(unit_dir / "stage2.json", json.dumps(marker).encode())
            launched2 = True
            for name in added_names(n, n_water, s3b_local):
                store.ensure(name)
            for unit in omm_units(range(n_water, n)):
                failed.append(ensure_omm(unit, unit_dir, omm_dir, rt))

    failed = [f for f in failed if f] + store.failed
    r, series = aggregate(water_result, unit_dir, omm_dir, stage2=launched2, failed=failed)
    r["reused_units"] = list(dict.fromkeys(r["reused_units"] + store.reused))
    write_result(r, series, out)
    logger.info("verdict=%s ref_gate_ok=%s controls_ok=%s completed=%s/%s", r["verdict"],
                r["ref_gate_ok"], r["controls_ok"], r["completed_cells"], r["planned_cells"])  # fmt: skip
    return 1 if failed else 0


# ================================================================================================
# Child processes (jax is imported only here)
# ================================================================================================


def child_export(out_dir: Path, input_sha: str) -> None:
    """FR-5: build the OpenMM system from the DHFR bundle and write its XML."""
    bundle = h.dhfr_bundle("hybrid")

    from prolix.simulate import AKMA_TIME_UNIT_FS as prolix_akma
    from scripts.benchmarks.bench_v34_system_ladder import _build_openmm_explicit_system

    if not math.isclose(float(prolix_akma), AKMA_TIME_UNIT_FS, rel_tol=1e-12):
        raise HarnessError(f"AKMA time unit {prolix_akma} != {AKMA_TIME_UNIT_FS}")
    _, _, xml = _build_openmm_explicit_system(
        bundle, electrostatic_method="pme", pme_grid_dims=(h.DHFR_GRID,) * 3
    )
    w4071._atomic_write(out_dir / "system.xml", xml.encode())
    w4071._save_unit(out_dir, "export", input_sha, {
        "xml_sha256": np.array(w4071._sha256(xml.encode())),
        "masses": np.asarray(bundle.masses, dtype=np.float64)[: int(bundle.n_atoms)],
    })  # fmt: skip


def child_force(unit_dir: Path, input_sha: str, record: dict[str, Any]) -> None:
    """FR-6: Prolix forces on the initial states, through the trajectory force path."""
    jax = h._init_jax({"path": "hybrid"})
    system = h.Periodic(jax, "dhfr", "hybrid", h.HORN)
    forces = []
    for k in FORCE_SEEDS:
        x, p = h.load_ic(unit_dir, ic_name(k))
        carry = system.init(x, p, [7000 + k], h.akma(1.0), h.KT, 1.0)
        h.check_pairs(system, carry)
        morton = np.stack([np.asarray(carry[c], dtype=np.float64).reshape(-1) for c in ("fx", "fy", "fz")], axis=-1)
        inv = np.asarray(carry["tp"].inv_perm).reshape(-1)[: system.n_real]
        forces.append(morton[inv])
    meta = {**record, "backend": jax.default_backend(), "plan_backend": "pallas", "jax": jax.__version__}
    w4071._save_unit(unit_dir, "force_prolix", input_sha,
                     {"forces": np.stack(forces), "meta": np.array(json.dumps(meta))})  # fmt: skip


# ================================================================================================
# Smoke (standalone: its own initial state, no water directory, no drift)
# ================================================================================================


def smoke_prolix_names(units: dict[str, dict[str, Any]]) -> list[str]:
    return [CTL_1, CTL_05, traj_name("1", "H", 0), traj_name("1", "S", 0), traj_name("1", "N", 0),
            traj_name("05", "H", 0), traj_name("05", "S", 0)]  # fmt: skip


def projected_jobs(unit_s: dict[str, float], ctl_s: float) -> dict[str, float]:
    """Worst-case stage wall time from projected full unit times (n = 32, n_water 8 to 24)."""
    stage1, stage2 = 0.0, 0.0
    for n_water in range(8, 25):
        omm = sum(unit_s[f"omm_{arm}_dt{t}"] for t in DTS for arm in ("O", "ON"))
        extra = N_MAX - n_water
        stage1 = max(stage1, n_water * omm + ctl_s + unit_s["force"])
        stage2 = max(stage2, extra * omm + extra * (unit_s["ic"] + unit_s["H1"] + unit_s["S1"])
                     + N_MAX * (unit_s["H05"] + unit_s["S05"] + unit_s["N1"]))  # fmt: skip
    return {"stage1": stage1, "stage2": stage2}


def check_smoke_dirs(*directories: Path) -> None:
    """Refuse a directory holding units this driver did not make, such as the water run's."""
    for d in directories:
        ours = (d / "water_units.json").is_file()
        foreign = not ours and any(not p.name.startswith(("omm_", "export", "force_")) for p in d.glob("*.npz"))
        scratch = d / "smoke"
        taken = scratch.is_dir() and any(scratch.iterdir()) and not (scratch / SMOKE_MARKER).is_file()
        if foreign or taken:
            raise Refuse(f"{d} holds units this driver did not create; give --smoke its own directory")


def run_smoke(
    unit_dir: Path, omm_dir: Path, out: Path, rt: Runtime, job_limit_s: float, water_dir: Path | None = None
) -> int:
    check_environment(rt.env)
    if water_dir is not None:  # the overlap check only; smoke reads nothing from it
        check_paths(water_dir, unit_dir, omm_dir, out)
    check_smoke_dirs(unit_dir, omm_dir)
    for d in (unit_dir, omm_dir):
        w4071._atomic_write(d / "smoke" / SMOKE_MARKER, b"")
    unit_dir, omm_dir = unit_dir / "smoke", omm_dir / "smoke"
    units = prolix_units(8, smoke=True)
    full = prolix_units(8)
    store = h.Store(unit_dir, units, rt.env, rt.gpu, runner=rt.prolix_runner)
    bad: list[str] = []
    ensure_export(omm_dir, rt)
    for name in smoke_prolix_names(units):
        store.ensure(name)
    bad += store.failed
    for k in FORCE_SEEDS[1:]:  # the force gate takes four states; smoke has one, repeated
        for ext in (".npz", ".json"):
            src = unit_dir / f"{ic_name(0)}{ext}"
            if src.is_file():
                w4071._atomic_write(unit_dir / f"{ic_name(k)}{ext}", src.read_bytes())
    t0 = time.perf_counter()
    bad.append(ensure_force_prolix(unit_dir, rt))
    bad.append(ensure_omm(FORCE_OMM, unit_dir, omm_dir, rt))
    force_s = time.perf_counter() - t0
    plan = omm_units(range(1), ps=0.5)
    bad += [ensure_omm(u, unit_dir, omm_dir, rt) for u in plan]
    bad = [b for b in bad if b]

    results = h.load_units(unit_dir, units)[0]
    omm = load_omm([*plan, FORCE_OMM], unit_dir, omm_dir)
    unit_s: dict[str, float] = {"force": force_s}

    def project(name: str, res: dict[str, Any], directory: Path, steps: float, full_steps: float,
                timeout: float) -> float:  # fmt: skip
        wall_path = directory / f"{name}.wall.json"
        per_step = json.loads(str(res["meta"])).get("s_per_step_total")
        if not wall_path.is_file() or per_step is None or not math.isfinite(per_step):
            bad.append(f"{name}: no timing to project from")
            return math.nan
        total = json.loads(wall_path.read_text())["seconds"] + per_step * max(0.0, full_steps - steps)
        if not total <= h.WALL_MARGIN * timeout:
            bad.append(f"{name}: projected {total:.0f} s against timeout {timeout:.0f} s")
        return total

    for key, name in (("H1", traj_name("1", "H", 0)), ("S1", traj_name("1", "S", 0)),
                      ("N1", traj_name("1", "N", 0)), ("H05", traj_name("05", "H", 0)),
                      ("S05", traj_name("05", "S", 0))):  # fmt: skip
        res = results.get(name)
        if res is None or not (np.all(res["finite"]) and float(np.max(res["bond"])) <= BOND_TOL):
            bad.append(f"{name}: missing, non-finite or bond error above {BOND_TOL:g}")
            continue
        unit_s[key] = project(name, res, unit_dir, h.timed_steps(units[name]), h.timed_steps(full[name]),
                              units[name]["timeout"])  # fmt: skip
    for name in (CTL_1, CTL_05):
        if name not in results or not all(bool(results[name][k]) for k in CONTROL_KEYS):
            bad.append(f"{name}: control does not show {', '.join(CONTROL_KEYS)}")
    name = ic_name(0)
    if name in results:
        unit_s["ic"] = project(name, results[name], unit_dir, h.timed_steps(units[name]),
                               h.timed_steps(full[name]), units[name]["timeout"])  # fmt: skip
    for unit in plan:
        res = omm.get(unit["name"])
        if res is None or not np.all(res["finite"]):
            bad.append(f"{unit['name']}: missing or non-finite")
            continue
        steps = round(unit["ps"] * 1000.0 / unit["dt_fs"])
        key = unit["name"].rsplit("_", 1)[0]
        unit_s[key] = project(unit["name"], res, omm_dir, steps, round(PS * 1000.0 / unit["dt_fs"]),
                              OMM_TIMEOUT_S)  # fmt: skip
    fp = w4071._load_unit(unit_dir, "force_prolix", force_prolix_sha(unit_dir, rt.env, rt.gpu) or "")
    force_max = None
    if fp is None or "force_omm" not in omm:
        bad.append("force gate: not measured")
    else:
        f_p, f_o = fp[0]["forces"], omm["force_omm"]["forces"]
        force_max = float(np.max(np.linalg.norm((f_p - f_o).reshape(len(f_o), -1), axis=1)
                                 / np.linalg.norm(f_o.reshape(len(f_o), -1), axis=1)))  # fmt: skip
        if not force_max <= FORCE_GATE:
            bad.append(f"force gate: relative L2 {force_max:.2e} above {FORCE_GATE:g}")
    jobs: dict[str, float] = {}
    needed = {"force", "ic", "H1", "S1", "N1", "H05", "S05"} | {u["name"].rsplit("_", 1)[0] for u in plan}
    if needed <= set(unit_s):
        ctl_wall = unit_dir / f"{CTL_05}.wall.json"
        ctl_s = json.loads(ctl_wall.read_text())["seconds"] if ctl_wall.is_file() else 0.0
        jobs = projected_jobs(unit_s, ctl_s)
        bad += [f"job {k}: {v:.0f} s against limit {job_limit_s:.0f} s" for k, v in jobs.items()
                if not v <= h.WALL_MARGIN * job_limit_s]  # fmt: skip
    else:
        bad.append(f"no job projection: missing {sorted(needed - set(unit_s))}")

    r = empty_result(True)
    r.update(force_rel_l2_max=force_max, gpu_model=rt.gpu, failed_units=bad)
    r["verdict"] = decide(r)
    r.update(smoke_pass=not bad, smoke_reasons=bad, smoke_unit_seconds=unit_s, smoke_job_seconds=jobs)
    write_result(r, {}, out)
    if bad:
        logger.error("smoke gate failed:\n%s", "\n".join(bad))
    return 1 if bad else 0


# ================================================================================================
# Self-test (numpy only; fake unit runners, no jax, no OpenMM)
# ================================================================================================

_FAKE_ATOMS = 6


class _World:
    """True drifts per (arm, dt) as (mean, sd) and fake runners that write units from them."""

    def __init__(self, **over: Any) -> None:
        self.truth = {(a, t): (0.0, 2e-4) for a in ("H", "S", "O") for t in DTS}
        self.truth["H", "1"] = (-6e-3, 2e-4)
        self.pilot_sd = 2e-4
        self.drain_prolix = self.drain_omm = 1.0
        self.nonfinite: set[str] = set()
        self.xml = "<System a/>"
        self.calls: list[str] = []
        for key, value in over.items():
            setattr(self, key, value)

    def drift(self, arm: str, t: str, seed: int) -> float:
        mean, sd = self.truth[arm, t]
        z = np.arange(8.0) - 3.5
        z = z / z.std(ddof=1)
        # Each arm gets its own order so paired contrasts keep a spread.
        return float(mean + sd * z[(seed * (3 if arm == "S" else 5 if arm == "O" else 1)) % 8])

    @staticmethod
    def series(drift: float) -> dict[str, np.ndarray]:
        t_ps = np.linspace(0.0, 100.0, 101)
        return {"t_ps": t_ps, "etot": (drift * N_DOF * t_ps * 1e-3)[:, None]}

    def prolix_arrays(self, unit: dict[str, Any], env: dict[str, str], gpu: str) -> dict[str, Any]:
        meta = np.array(json.dumps({"env": env, "gpu": gpu, "s_per_step_total": 1e-4}))
        if unit["kind"] == "ic":
            seed = unit["seeds"][0]
            x = np.arange(3.0 * _FAKE_ATOMS).reshape(1, _FAKE_ATOMS, 3) + seed
            return {"x": x, "p": 0.1 * x, "meta": meta}
        if unit["kind"] == "control":
            return {**{k: np.array(True) for k in CONTROL_KEYS}, "meta": meta}
        k, arm = unit["seeds"][0], unit["arm"]
        t = "1" if unit["dt"] == 1.0 else "05"
        if unit["stage"] == "pilot":
            z = np.arange(4.0) - 1.5
            drift = float(self.pilot_sd * z[k - 100] / z.std(ddof=1))
        elif arm == "N":
            drift = self.drift("S", "1", k) - self.drain_prolix * unit["delta"]
        elif unit["dt"] == 2.0:
            drift = 0.0
        else:
            drift = self.drift(arm, t, k)
        return {**self.series(drift), "finite": np.array([unit["name"] not in self.nonfinite]),
                "bond": np.array([1e-9]), "meta": meta}  # fmt: skip

    def prolix(self, cmd: list[str], env: dict[str, str], timeout: float) -> str:
        unit = json.loads(cmd[cmd.index("--unit") + 1])
        self.calls.append(unit["name"])
        arrays = self.prolix_arrays(unit, unit["record_env"], unit["record_gpu"])
        w4071._save_unit(Path(cmd[cmd.index("--unit-dir") + 1]), unit["name"],
                         cmd[cmd.index("--input-sha") + 1], arrays)  # fmt: skip
        return "ok"

    def child(self, cmd: list[str], env: dict[str, str], timeout: float) -> str:
        kind = cmd[cmd.index("--child") + 1]
        directory = Path(cmd[cmd.index("--child-dir") + 1])
        sha = cmd[cmd.index("--input-sha") + 1]
        self.calls.append(kind)
        if kind == "export":
            w4071._atomic_write(directory / "system.xml", self.xml.encode())
            w4071._save_unit(directory, "export", sha, {
                "xml_sha256": np.array(w4071._sha256(self.xml.encode())), "masses": np.ones(_FAKE_ATOMS)})  # fmt: skip
        else:
            record = json.loads(cmd[cmd.index("--child-env") + 1])
            w4071._save_unit(directory, "force_prolix", sha, {
                "forces": np.ones((4, _FAKE_ATOMS, 3)), "meta": np.array(json.dumps(record))})  # fmt: skip
        return "ok"

    def omm(self, cmd: list[str], env: dict[str, str], timeout: float) -> str:
        job = json.loads(Path(cmd[-1]).read_text())
        name = job["name"]
        self.calls.append(name)
        meta = np.array(json.dumps({
            "openmm_version": "8.3.1", "gpu": job["gpu"], "platform": "CUDA",
            "precision": job["precision"], "assertions_ok": True, "s_per_step_total": 1e-4}))  # fmt: skip
        if job["mode"] == "forces":
            arrays = {"forces": np.ones((4, _FAKE_ATOMS, 3)) * (1.0 + 1e-5), "meta": meta}
        else:
            _, arm, dt, seed = name.split("_")
            t, k = dt[2:], int(seed[1:])
            drift = self.drift("O", t, k) - (self.drain_omm * BAND if arm == "ON" else 0.0)
            arrays = {**self.series(drift), "finite": np.array([name not in self.nonfinite]), "meta": meta}
        w4071._save_unit(Path(job["out_dir"]), name, job["input_sha"], arrays)
        return "ok"


class _Case:
    """One temporary water directory and the three output locations of a run."""

    def __init__(self, root: Path, world: _World, s3b: bool = True) -> None:
        self.world, self.root = world, root
        self.water, self.unit, self.omm = root / "water", root / "unit", root / "omm"
        self.out, self.result = root / "out" / "result.json", root / "water.json"
        self.rt = self.runtime()
        units = prolix_units(8)
        names = water_dependencies(8) + (s3b_cell() if s3b else [])
        shas: dict[str, str] = {}
        self.water.mkdir(parents=True)
        for name in closure(units, names):
            unit = units[name]
            sha = h.unit_input_sha(unit, {d: shas[d] for d in unit["deps"]}, self.rt.env, self.rt.gpu)
            arrays = world.prolix_arrays(unit, h.hashed_env(self.rt.env), self.rt.gpu)
            w4071._save_unit(self.water, name, sha, arrays)
            shas[name] = h._sha_file(self.water / f"{name}.npz")
        self.write_water_result()

    def write_water_result(self, **over: Any) -> None:
        record = {"smoke": False, "controls_ok": True, "shake_broken": False, "unsafe": False,
                  "schema_version": h.SCHEMA_VERSION, "n_seeds_dhfr": 8, "git_sha": "abc", **over}  # fmt: skip
        self.result.write_text(json.dumps(record))

    def runtime(self, env: dict[str, str] | None = None, gpu: str = "FakeGPU") -> Runtime:
        w = self.world
        return Runtime(env={"XLA_FLAGS": "--fake", **(env or {})}, gpu=gpu, prolix_runner=w.prolix,
                       child_runner=w.child, omm_runner=w.omm, omm_version="8.3.1",
                       git_same=lambda sha: sha == "abc")  # fmt: skip

    def run(self, stage: str, rt: Runtime | None = None, **paths: Path) -> int:
        args = {"water_dir": self.water, "water_result": self.result, "unit_dir": self.unit,
                "omm_dir": self.omm, "out": self.out, **paths}  # fmt: skip
        return run_stage(stage, rt=rt or self.rt, **args)

    def full(self) -> dict[str, Any]:
        h.check("stage1 exit", self.run("stage1") == 0)
        h.check("stage2 exit", self.run("stage2") == 0)
        return self.read()

    def read(self) -> dict[str, Any]:
        return json.loads(self.out.read_text())

    def refused(self, label: str, stage: str = "stage1", **kw: Any) -> None:
        """The run is refused and nothing is written anywhere."""
        def snapshot() -> dict[str, str]:
            return {str(p.relative_to(self.root)): h._sha_file(p) for p in self.root.rglob("*") if p.is_file()}

        before = snapshot()
        try:
            self.run(stage, **kw)
        except (Refuse, SystemExit) as exc:
            logger.info("self-test %s refused: %s", label, exc)
        else:
            h.check(f"{label}: not refused", False)
        h.check(f"{label}: something was written", snapshot() == before)


def _holding(r: dict[str, Any]) -> list[str]:
    outcomes = tomllib.loads(SIDECAR.read_text())["outcomes"]
    return [n for n, s in outcomes.items() if not s["is_residual"] and condition_holds(s["condition"], r)]


def _check_statistics() -> None:
    for df in range(1, 32):
        h.check(f"t975 df={df}", abs(t_quantile(0.975, df) - w4071._T975[df]) < 2e-5)
        h.check(f"t95 df={df}", abs(t_quantile(0.95, df) - h._T95[df]) < 2e-5)
    for p, df, want in ((0.9875, 7, 2.841244), (0.9875, 30, 2.359562), (0.80, 7, 0.896030),
                        (0.80, 30, 0.853767)):  # fmt: skip
        h.check(f"t({p}, {df})", abs(t_quantile(p, df) - want) < 2e-5)
    h.check("seed floor", seed_count(1e-4) == (8, False))
    h.check("seed cap", seed_count(1.0) == (32, True) and seed_count(math.nan) == (32, True))
    n, under = seed_count(5e-4)
    half = lambda k: t_quantile(0.975, k - 1) * math.sqrt(2) * 5e-4 / math.sqrt(k)  # noqa: E731
    h.check("seed minimal", n > 8 and not under and half(n) <= BAND / 2 < half(n - 1))
    flat = np.array([-1.0, 1.0] * 4) * 1e-3
    h.check("ratio null when D_1 includes zero", ratio_fields(flat, flat) == (None, None, None))
    d = np.full(8, 4e-3)
    h.check("ratio", math.isclose(ratio_fields(d / 4, d)[0], 0.25))
    h.check("gain labels", [gain_fields(a * d, b * d)[3] for a, b in ((1, 0), (0, 1), (1, 1))]
            == ["gain", "worse", "equivalent"])  # fmt: skip


def _check_plan() -> None:
    units, plan = prolix_units(11), h.plan_units(11, False)
    h.check("plan entries unchanged", all(units[k] == v for k, v in plan.items()))
    name = "traj_s3b_hybrid_g0_dt0.5_S_s7"
    want = {**plan["traj_s3b_hybrid_g0_dt0.5_S_s0"], "name": name, "seeds": [7], "deps": ["ic_dhfr_s7"]}
    h.check("0.5 fs entry", units[name] == want)
    name = "traj_s3a_hybrid_g0_dt1_N1e-3_s10"
    want = {**plan["traj_s3a_hybrid_g0_dt1_N_s10"], "name": name, "delta": BAND}
    h.check("drain entry", units[name] == want)
    h.check("water names in plan", set(water_dependencies(8) + s3b_cell()) <= set(plan))
    h.check("hashed paths", all(p == "src/prolix" or p in h.code_digests() for p in HASHED_PATHS))
    h.check("n_dof", h.N_DOF["dhfr"] == N_DOF)


def _check_outcomes(root: Path) -> None:
    types = {"float": (float, int), "bool": bool, "str": str, "int": int, "list": list}
    schema = tomllib.loads(SIDECAR.read_text())["result_schema"]

    def run(label: str, expected: str, s3b: bool = True, **over: Any) -> tuple[_Case, dict[str, Any]]:
        case = _Case(root / label, _World(**over), s3b)
        r = case.full()
        h.check(f"{label}: verdict {r['verdict']} != {expected}", r["verdict"] == expected)
        h.check(f"{label}: exclusive {_holding(r)}", _holding(r) == ([] if expected == "inconclusive_or_invalid" else [expected]))
        h.check(f"{label}: schema", set(schema) <= set(r))
        bad = [k for k, t in schema.items() if r[k] is not None and not isinstance(r[k], types[t])]
        h.check(f"{label}: types {bad}", not bad)
        return case, r

    base = _World().truth

    def truth(**cells: tuple[float, float]) -> dict[tuple[str, str], tuple[float, float]]:
        return {**base, **{(k.split("_")[0], k.split("_")[1]): v for k, v in cells.items()}}

    case, r = run("match", "shake_matches_openmm")
    h.check("match numbers", r["stage_reached"] == 2 and r["n_seeds"] == 8 and r["controls_ok"]
            and r["planned_cells"] == r["completed_cells"] and r["mde_CS_dt1"] > 0
            and r["series_sha256"] and r["system_xml_sha256"] and r["gain_dt1_label"] == "gain"
            and r["force_rel_l2_max"] < 1e-4 and r["water_controls_ok"])  # fmt: skip
    n_calls = len(case.world.calls)
    h.check("resume reuses all", case.run("stage2") == 0 and len(case.world.calls) == n_calls)
    h.check("resume same verdict", case.read()["verdict"] == r["verdict"])
    h.check("aggregate", case.run("aggregate") == 0 and case.read()["verdict"] == r["verdict"]
            and case.read()["series_sha256"] == r["series_sha256"] and len(case.world.calls) == n_calls)  # fmt: skip
    # A changed XML hash: the export and every OpenMM unit run again.
    (case.omm / "system.xml").write_text("tampered")
    case.world.xml, case.world.calls = "<System b/>", []
    h.check("xml resume", case.run("stage2") == 0)
    redone = [c for c in case.world.calls if c.startswith("omm_") or c in ("export", "force_omm")]
    h.check(f"xml change reruns OpenMM ({len(redone)})", len(redone) == 2 + 32)
    h.check("xml change keeps Prolix", not any(c.startswith(("traj_", "ic_")) for c in case.world.calls))
    # A missing unit and a tampered copy.
    (case.omm / "omm_O_dt05_s3.npz").unlink()
    case.run("aggregate")
    miss = case.read()
    h.check("missing unit", miss["verdict"] == "inconclusive_or_invalid" and not miss["system_ok"]
            and miss["D_O_dt05_lo95"] is None and miss["completed_cells"] < miss["planned_cells"])  # fmt: skip
    (case.unit / f"{CTL_1}.npz").write_bytes(b"other")
    case.refused("tampered copy")

    run("horn_also", "horn_also_matches", truth=truth(H_1=(0.0, 2e-4)))
    _, r = run("resid", "shake_residual_drift", truth=truth(S_05=(3e-3, 2e-4)))
    _, r = run("resid_h_in", "shake_residual_drift", truth=truth(H_1=(0.0, 2e-4), S_1=(3e-3, 2e-4)))
    case, r = run("ref_invalid", "reference_invalid", truth=truth(O_1=(3e-3, 2e-4)))
    h.check("stop at stage 1", r["stage_reached"] == 1 and r["D_S_dt1_mean"] is None and r["D_H_dt1_mean"] is None
            and not (case.unit / "stage2.json").exists() and r["planned_cells"] == r["completed_cells"]
            and not any(c.startswith("traj_") for c in case.world.calls))  # fmt: skip
    run("ref_straddles", "inconclusive_or_invalid", truth=truth(O_1=(1e-3, 2e-4)))
    # Beyond the band at 95% but not at 97.5%: two time steps are tested, so no residual drift.
    _, r = run("resid_975", "inconclusive_or_invalid", truth=truth(S_1=(1.185e-3, 2e-4), O_1=(0.0, 0.0)))
    h.check("97.5% guards residual_S", r["C_S_dt1_lo95"] > BAND > r["C_S_dt1_lo975"])
    _, r = run("noisy_s", "inconclusive_or_invalid", truth=truth(H_1=(-6e-3, 2e-4), S_1=(0.0, 3e-3), O_1=(0.0, 1e-5)))
    h.check("noise is not a residual drift", r["verdict"] != "shake_residual_drift")
    _, r = run("opposite", "inconclusive_or_invalid", truth=truth(S_1=(8e-4, 2e-5), O_1=(-8e-4, 2e-5)))
    h.check("opposite signs", r["C_S_dt1_lo95"] > BAND and r["D_S_dt1_hi95"] < BAND)
    _, r = run("no_drain", "inconclusive_or_invalid", drain_prolix=0.0)
    h.check("drain not tripped", r["system_ok"] and not r["controls_ok"] and r["damp_prolix_dt1_ok"] is False)
    run("no_drain_gross", "shake_residual_drift", drain_prolix=0.0, truth=truth(S_1=(5e-3, 2e-4)))
    _, r = run("no_omm_drain", "inconclusive_or_invalid", drain_omm=0.0)
    h.check("a failed OpenMM drain blocks a match, not stage 2", r["stage_reached"] == 2
            and r["damp_omm_dt1_ok"] is False and r["system_ok"] and not r["controls_ok"])  # fmt: skip
    _, r = run("no_omm_drain_gross", "shake_residual_drift", drain_omm=0.0, truth=truth(S_1=(5e-3, 2e-4)))
    _, r = run("nonfinite", "inconclusive_or_invalid", nonfinite={"traj_s3b_hybrid_g0_dt0.5_S_s2"})
    h.check("non-finite series", r["D_S_dt05_mean"] is None and not r["system_ok"])
    case, r = run("more_seeds", "shake_matches_openmm", pilot_sd=5e-4)
    n = seed_count(5e-4)[0]
    h.check("added seeds", r["n_seeds"] == n > r["n_seeds_water"] == 8 and f"omm_ON_dt05_s{n - 1}" in case.world.calls
            and f"traj_s3a_hybrid_g0_dt1_S_s{n - 1}" in case.world.calls)  # fmt: skip
    case = _Case(root / "no_s3b", _World(), s3b=False)
    h.check("no_s3b stage1", case.run("stage1") == 0)
    ran = [c for c in case.world.calls if c.startswith(("traj_", "ctl_"))]
    h.check(f"stage 1 runs only the 0.5 fs control: {ran}", ran == [CTL_05])
    h.check("no_s3b stage2", case.run("stage2") == 0 and case.read()["verdict"] == "shake_matches_openmm")
    h.check("no_s3b seeds", "traj_s3b_hybrid_g0_dt0.5_H_s0" in case.world.calls)


def _check_refusals(root: Path) -> None:
    case = _Case(root / "refuse", _World())
    case.refused("XLA_FLAGS", rt=case.runtime(env={"XLA_FLAGS": "--other"}))
    case.refused("GPU model", rt=case.runtime(gpu="OtherGPU"))
    case.refused("PROLIX_OPENMM_PYTHON", rt=case.runtime(env={"PROLIX_OPENMM_PYTHON": "/x"}))
    case.refused("FFI flag", rt=case.runtime(env={"PROLIX_FFI_SPME": "1"}))
    case.refused("out inside water", out=case.water / "result.json")
    case.refused("unit dir inside water", unit_dir=case.water / "sub")
    case.refused("omm dir contains water", omm_dir=case.root)
    for label, over in (("unsafe water", {"unsafe": True}), ("smoke water", {"smoke": True}),
                        ("other directory", {"n_seeds_dhfr": 9}), ("other code", {"git_sha": "def"})):  # fmt: skip
        case.write_water_result(**over)
        case.refused(label)
    case.write_water_result()
    (case.water / "traj_s3b_hybrid_g0_dt0.5_H_s1.npz").unlink()
    case.refused("partial S3b cell")
    case = _Case(root / "missing", _World())
    (case.water / "traj_s3a_hybrid_g0_dt1_S_s5.npz").unlink()
    case.refused("missing water unit")
    case = _Case(root / "s3bctl", _World())
    sha = json.loads((case.water / f"{CTL_05}.json").read_text())["input_sha256"]
    arrays = {**{k: np.array(k != "active_s") for k in CONTROL_KEYS},
              "meta": np.array(json.dumps({"env": h.hashed_env(case.rt.env), "gpu": case.rt.gpu}))}  # fmt: skip
    w4071._save_unit(case.water, CTL_05, sha, arrays)
    case.refused("failed S3b control")


def _check_smoke(root: Path) -> None:
    def smoke(label: str, **over: Any) -> tuple[int, dict[str, Any], _Case]:
        case = _Case(root / label, _World(**over))
        rc = run_smoke(case.unit, case.omm, case.out, case.rt, 86400.0)
        return rc, case.read(), case

    rc, r, case = smoke("ok")
    h.check(f"smoke passes: {r['smoke_reasons']}", rc == 0 and r["smoke_pass"] and r["smoke"])
    drifts = [k for k in r if k.startswith(("D_", "C_", "gain_", "ratio_", "damp_")) and r[k] is not None]
    h.check(f"smoke reports no drift: {drifts}", not drifts and r["verdict"] == "inconclusive_or_invalid")
    h.check("smoke is standalone", not (case.unit / "water_units.json").exists())
    rc, r, _ = smoke("nonfinite", nonfinite={"omm_O_dt05_s0"})
    h.check("smoke fails on a non-finite unit", rc == 1 and not r["smoke_pass"])

    case = _Case(root / "guard", _World())  # case.water stands for the water unit directory
    for label, unit_dir, water_dir in (("water dir as unit dir", case.water, None),
                                       ("unit dir inside water dir", case.water / "sub", case.water)):  # fmt: skip
        before = sorted(case.root.rglob("*"))
        try:
            run_smoke(unit_dir, case.omm, case.out, case.rt, 86400.0, water_dir)
        except Refuse:
            pass
        else:
            h.check(f"smoke {label}: not refused", False)
        h.check(f"smoke {label}: something was written", sorted(case.root.rglob("*")) == before)


def _check_worker_errors() -> None:
    from scripts.benchmarks import bench_dhfr_nve_drift_openmm as worker

    class FakeError(Exception):
        pass

    def raising(message: str) -> Callable[[int], bool]:
        def sample(k: int) -> bool:
            if k == 2:
                raise FakeError(message)
            return True

        return sample

    h.check("finite run", worker.integrate(lambda k: True, 3, FakeError))
    for message in ("Particle coordinate is NaN.  For more information, see ...", "Energy is nan"):
        h.check(f"NaN is a non-finite unit: {message}", not worker.integrate(raising(message), 3, FakeError))
    for message in ("Error invoking kernel: CUDA_ERROR_ILLEGAL_ADDRESS (700)",
                    "Cutoff is larger than half the box of 2.4 nanometers"):  # fmt: skip
        try:
            worker.integrate(raising(message), 3, FakeError)
        except FakeError:
            pass
        else:
            h.check(f"not re-raised: {message}", False)


def self_test() -> None:
    saved = os.environ.pop("BTH_RESULTS_PATH", None)
    level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        _check_statistics()
        _check_plan()
        _check_worker_errors()
        h.check("null comparison", not condition_holds("x > 1", {"x": None}))
        h.check("NOT null", not condition_holds("NOT (x > 1)", {"x": None}))
        h.check("null OR true", condition_holds("x > 1 OR y = true", {"x": None, "y": True}))
        with tempfile.TemporaryDirectory() as tmp:
            _check_outcomes(Path(tmp) / "outcomes")
            _check_refusals(Path(tmp) / "refusals")
            _check_smoke(Path(tmp) / "smoke")
        h.check("jax was imported", "jax" not in sys.modules)
    finally:
        logger.setLevel(level)
        if saved is not None:
            os.environ["BTH_RESULTS_PATH"] = saved
    logger.warning("self-test passed")


# ================================================================================================
# CLI
# ================================================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("stage1", "stage2", "aggregate"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--water-dir", type=Path, help="water unit directory, read only; no default")
    parser.add_argument("--water-result", type=Path, help="water result JSON; no default")
    parser.add_argument("--unit-dir", type=Path, help="this spec's Prolix units; no default")
    parser.add_argument("--omm-unit-dir", type=Path, help="export and OpenMM units; no default")
    parser.add_argument("--omm-python", help="interpreter for the OpenMM worker subprocess only")
    parser.add_argument("--job-limit-s", type=float, default=86400.0, help="slurm --time, for --smoke")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--child", choices=("export", "force"), help=argparse.SUPPRESS)
    parser.add_argument("--child-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--input-sha", help=argparse.SUPPRESS)
    parser.add_argument("--child-env", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)

    if args.self_test:
        self_test()
        return 0
    if args.child == "export":
        child_export(args.child_dir, args.input_sha)
        return 0
    if args.child == "force":
        child_force(args.child_dir, args.input_sha, json.loads(args.child_env))
        return 0
    need = ["out", "unit_dir", "omm_unit_dir"]
    if not args.smoke:
        need += ["stage", "water_dir", "water_result"]
    elif args.water_result or args.stage:
        parser.error("--smoke is standalone: no --stage or --water-result")
    missing = [f"--{n.replace('_', '-')}" for n in need if getattr(args, n) is None]
    if missing:
        parser.error(f"required: {', '.join(missing)}")
    rt = Runtime(env=dict(os.environ), gpu=h.gpu_model(), omm_python=args.omm_python)
    try:
        if args.smoke:
            return run_smoke(args.unit_dir.resolve(), args.omm_unit_dir.resolve(), args.out, rt,
                             args.job_limit_s, args.water_dir)  # fmt: skip
        return run_stage(
            args.stage, water_dir=args.water_dir.resolve(), water_result=args.water_result,
            unit_dir=args.unit_dir.resolve(), omm_dir=args.omm_unit_dir.resolve(), out=args.out, rt=rt,
        )  # fmt: skip
    except Refuse as exc:
        logger.error("refused: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
