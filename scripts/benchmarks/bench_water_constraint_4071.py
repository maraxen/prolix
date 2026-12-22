"""Debt #4071: does the production water constraint step drift in float64 NVE?

System: ``N_WATERS`` rigid TIP3P molecules, open boundary, no cutoff, all intermolecular pairs,
harmonic restraint ``0.5 * K * |r_O|^2`` on each oxygen. Forces are ``jax.grad`` of one energy
function, so they are exactly conservative. Everything is float64 on the CPU backend.

Arms (same initial state per seed, both dt):

* ``A`` production water step at gamma=0 (mapping below).
* ``B`` positive control: velocity Verlet, SHAKE along the OLD bond vectors (fixed-iteration
  Newton, residual recorded), then an exact RATTLE velocity solve.
* ``C`` ``A`` plus a rigid velocity projection before each half drift
  (``settle.project_tip3p_waters_momentum_rigid``). Not gating.
* ``D`` ``A`` with only the Horn rigid fit replaced by the SHAKE of ``B`` (reference = geometry
  at the start of each half drift). Added because A and B differ in the splitting as well as in
  the constraint direction, and D separates the two: ``supported`` requires D to be null.
* ``N`` negative control: ``B`` with momenta scaled by ``exp(-g*dt)`` each step.

Arm A, line by line (``src/prolix/physics/settle.py`` at commit 473ed9a). The production NVE path
is ``_pallas_baoab_pre_force_batch`` then forces then ``_pallas_baoab_post_force_batch``. Arm A
calls the SAME helper functions those kernels call, with ``use_f32_math=False`` and no box, and
transcribes the kernel glue around them:

===================================  =====================================================
kernel lines                         here (``_water_step``)
===================================  =====================================================
7306-7326 O-local frame              ``q0 = x - x_O``
7350-7364 B half kick                ``p1 = p + h*f``
7366-7381 first half drift           ``qu1 = q0 + h*p1/m``
7382-7386 ``_settle_water_vec3``     ``qc1 = constrain(q0, qu1)``
7387-7393 ``_r_step_and_am_vec3``    ``pm = r_step(qu1, qc1, p1)``
7395-7396 gamma == 0: no O step,     nothing (``pm`` is used as is)
          no rigid projection
7475-7489 second half drift          ``qu2 = qc1 + h*pm/m``
7491-7502 SETTLE + R step            ``qc2``, ``pf``
7521-7524 store absolute positions   ``x = x_O(start) + qc2``
8330-8345 second half kick           ``p2 = pf + h*f(x)``
8346-8360 ``_settle_vel_and_am_vec3``  velocity constraint at the new geometry
===================================  =====================================================

The Pallas load/store layer, block/grid iteration, padding masks, periodic wrapping and the
solute and RATTLE-cluster kernels are not part of the transcription. The ``fidelity`` unit runs
the two real batch kernels (``interpret=True``, gamma=0, no box, f64) beside the transcription
and reports the largest difference. The verdict is invalid if it exceeds ``PARITY_TOL``.

Where the production path differs from the other JAX reference in the repo: ``settle_langevin``'s
pure-JAX ``apply_fn`` calls ``_langevin_step_o_constrained`` even at gamma=0, which projects the
mid-step momenta onto rigid motion. The Pallas kernel does not (line 7395). Arm A follows the
kernel. It also calls ``_settle_water_vec3``, not ``_settle_water_batch``/``settle_positions``.

Not covered by this test: float32 forces, the hybrid float32 SETTLE/RATTLE algebra used when
``PROLIX_BAOAB_F64_INTERNAL`` is unset, periodic boundaries, PME, neighbor lists and solute.

Resume: each unit (initial state, fidelity, each arm and dt) runs in its own process with a
timeout and writes ``<unit>.npz`` plus a stamp. A unit is reused only when the input sha256
(config, code digests, initial-state sha256) and the artifact sha256 both match.

``--smoke`` runs every unit briefly at production shapes and exits nonzero if parity, constraints
or finiteness fail, or if the projected wall time does not fit the unit timeout or the job limit.

``--self-test`` checks the statistics and the decision rule with numpy only (no jax import).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("water_constraint_4071")

ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = (
    Path(__file__).resolve(),
    ROOT / "src" / "prolix" / "physics" / "settle.py",
    ROOT / "src" / "prolix" / "constants.py",
    ROOT / "src" / "prolix" / "simulate.py",  # AKMA_TIME_UNIT_FS
)

SCHEMA_VERSION = "water_constraint_4071_v1"
ARMS = ("A", "B", "C", "D", "N")
DTS: dict[str, float] = {"dt1": 1.0, "dt05": 0.5}

# Physics (TIP3P; geometry constants are read from prolix at run time).
Q_O, Q_H = -0.834, 0.417
SIGMA_O, EPS_O = 3.15061, 0.1521
MASS_O, MASS_H = 15.999, 1.008
K_RESTRAINT = 0.05  # kcal/mol/A^2, on oxygens
TEMPERATURE_K = 300.0
KB = 0.00198720425864083
LATTICE_SPACING = 3.1

# Fixed analysis constants. The sidecar [outcomes] repeats the decision numbers.
NULL_BAND = 0.001  # kcal/(mol ns dof)
EFFECT_MIN = 0.005
NEG_TARGET = 0.01  # |expected drift| of arm N
NEG_RATIO_LO, NEG_RATIO_HI = 0.5, 1.5
PARITY_TOL = 1e-10
BOND_TOL_SETTLE = 1e-8  # A, C, D
BOND_TOL_SHAKE = 1e-11  # B, N, measured on absolute coordinates
SHAKE_RESIDUAL_TOL = 1e-12  # B, D, N solver residual
SHAKE_ITERS = 8
WALL_MARGIN = 0.8  # projected wall time must be under this share of each limit
MISSING = -9999.0  # written for numeric fields that could not be computed
SAMPLE_FS = 100.0

# Two-sided 95% Student t critical values, index = degrees of freedom.
_T975 = (
    math.nan, 12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912, 2.364624, 2.306004,
    2.262157, 2.228139, 2.200985, 2.178813, 2.160369, 2.144787, 2.131450, 2.119905, 2.109816,
    2.100922, 2.093024, 2.085963, 2.079614, 2.073873, 2.068658, 2.063899, 2.059539, 2.055529,
    2.051831, 2.048407, 2.045230, 2.042272, 2.039513,
)  # fmt: skip


# --------------------------------------------------------------------------------------------
# Statistics and decision (numpy only)
# --------------------------------------------------------------------------------------------


def drift_per_seed(t_ps: np.ndarray, etot: np.ndarray, n_dof: int) -> np.ndarray:
    """Least-squares slope of total energy per dof, kcal/(mol ns dof), one value per seed."""
    t_ns = np.asarray(t_ps, dtype=np.float64) * 1e-3
    y = (np.asarray(etot, dtype=np.float64) - etot[0]) / float(n_dof)  # (samples, seeds)
    tc = t_ns - t_ns.mean()
    return tc @ (y - y.mean(axis=0)) / float(tc @ tc)


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and two-sided 95% t interval over seeds. NaN triple if any value is non-finite."""
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    if n < 2 or n - 1 >= len(_T975) or not np.all(np.isfinite(v)):
        return math.nan, math.nan, math.nan
    m = float(v.mean())
    half = _T975[n - 1] * float(v.std(ddof=1)) / math.sqrt(n)
    return m, m - half, m + half


def accumulate_diff(worst: float, a: Any, b: Any) -> float:
    """Running max of ``|a - b|``. NaN, and it stays NaN, once either side is non-finite.

    Python ``max(worst, nan)`` returns ``worst``, which would let a NaN kernel pass parity.
    """
    a, b = np.asarray(a), np.asarray(b)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return math.nan
    return float(np.maximum(worst, np.max(np.abs(a - b))))


def parity_result(pos_diff: Any, mom_diff: Any) -> tuple[float, float, bool]:
    """Largest position and momentum differences and the gate. Any non-finite value fails."""
    pos, mom = float(np.max(pos_diff)), float(np.max(mom_diff))  # np.max propagates NaN
    ok = math.isfinite(pos) and math.isfinite(mom) and pos <= PARITY_TOL and mom <= PARITY_TOL
    return pos, mom, bool(ok)


def _within_band(lo: float, hi: float) -> bool:
    return lo >= -NULL_BAND and hi <= NULL_BAND


def decide(r: dict[str, Any]) -> dict[str, Any]:
    """Controls and verdict from the flat fields. Mirrors the sidecar ``[outcomes]``."""

    def num(key: str) -> float:
        v = r.get(key)
        return math.nan if v is None else float(v)

    pos = all(_within_band(num(f"drift_B_{d}_ci_lo"), num(f"drift_B_{d}_ci_hi")) for d in DTS)
    neg = all(
        num(f"nmb_{d}_ci_hi") < 0.0 and NEG_RATIO_LO <= num(f"nmb_{d}_ratio") <= NEG_RATIO_HI
        for d in DTS
    )
    valid = bool(
        r.get("all_finite") and r.get("parity_ok") and r.get("constraints_ok") and pos and neg
        and not r.get("smoke")
    )
    a1 = num("drift_A_dt1_mean")
    b1 = num("drift_B_dt1_mean")
    cooling = a1 < -EFFECT_MIN and num("drift_A_dt1_ci_hi") < b1
    heating = a1 > EFFECT_MIN and num("drift_A_dt1_ci_lo") > b1
    fit_isolated = _within_band(num("drift_D_dt1_ci_lo"), num("drift_D_dt1_ci_hi")) and (
        num("amd_dt1_ci_hi") < 0.0 or num("amd_dt1_ci_lo") > 0.0
    )
    if not valid:
        verdict = "invalid"
    elif cooling:
        verdict = "supported" if fit_isolated else "not_isolated"
    elif heating:
        verdict = "heating"
    elif all(_within_band(num(f"drift_A_{d}_ci_lo"), num(f"drift_A_{d}_ci_hi")) for d in DTS):
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    return {
        "positive_control_ok": bool(pos),
        "negative_control_ok": bool(neg),
        "valid": valid,
        "verdict": verdict,
    }


def _sign_str(x: float) -> str:
    if not math.isfinite(x):
        return "nan"
    return "positive" if x > 0 else "negative" if x < 0 else "zero"


def summarise(cells: dict[str, dict[str, Any]], n_waters: int, smoke: bool) -> dict[str, Any]:
    """Flat result fields from per-unit arrays. Missing units leave nulls (verdict invalid)."""
    n_dof = 6 * n_waters  # external restraint: centre of mass is not conserved, so no -3
    out: dict[str, Any] = {"n_dof": n_dof, "n_waters": n_waters, "smoke": smoke}
    finite = True
    cons_ok = True
    slopes: dict[tuple[str, str], np.ndarray] = {}
    for arm in ARMS:
        for d in DTS:
            cell = cells.get(f"{arm}_{d}")
            key = f"drift_{arm}_{d}"
            for suffix in ("mean", "ci_lo", "ci_hi"):
                out[f"{key}_{suffix}"] = None
            out[f"sign_{arm}_{d}"] = None
            for prefix in ("temp_mean", "max_bond_err", "max_vel_residual", "max_shake_residual"):
                out[f"{prefix}_{arm}_{d}"] = None
            if cell is None:
                finite = cons_ok = False
                continue
            etot = np.asarray(cell["etot"])
            finite = finite and bool(np.all(np.isfinite(etot)))
            slopes[arm, d] = drift_per_seed(cell["t_ps"], etot, n_dof)
            m, lo, hi = mean_ci(slopes[arm, d])
            out[f"{key}_mean"], out[f"{key}_ci_lo"], out[f"{key}_ci_hi"] = m, lo, hi
            out[f"sign_{arm}_{d}"] = _sign_str(m)
            temp = float(2.0 * np.mean(cell["ke"]) / (n_dof * KB))
            bond = float(cell["max_bond_err"])
            shake = float(cell["max_shake_residual"])
            out[f"temp_mean_{arm}_{d}"] = temp
            out[f"max_bond_err_{arm}_{d}"] = bond
            out[f"max_vel_residual_{arm}_{d}"] = float(cell["max_vel_residual"])
            out[f"max_shake_residual_{arm}_{d}"] = shake
            tol = BOND_TOL_SHAKE if arm in ("B", "N") else BOND_TOL_SETTLE
            cons_ok = cons_ok and bond <= tol and (arm in ("A", "C") or shake <= SHAKE_RESIDUAL_TOL)
    for arm, label in (("A", "amb"), ("C", "cmb"), ("D", "dmb"), ("N", "nmb")):
        for d in DTS:
            m = lo = hi = math.nan
            if (arm, d) in slopes and ("B", d) in slopes:
                m, lo, hi = mean_ci(slopes[arm, d] - slopes["B", d])  # paired by seed
            out[f"{label}_{d}_mean"], out[f"{label}_{d}_ci_lo"], out[f"{label}_{d}_ci_hi"] = m, lo, hi
    for d in DTS:
        m = lo = hi = math.nan
        if ("A", d) in slopes and ("D", d) in slopes:
            m, lo, hi = mean_ci(slopes["A", d] - slopes["D", d])  # paired by seed
        out[f"amd_{d}_mean"], out[f"amd_{d}_ci_lo"], out[f"amd_{d}_ci_hi"] = m, lo, hi
    g_ns = NEG_TARGET / (KB * TEMPERATURE_K)
    for d in DTS:
        temp = out[f"temp_mean_N_{d}"]
        expected = None if temp is None else -g_ns * KB * temp
        out[f"nmb_{d}_expected"] = expected
        out[f"nmb_{d}_ratio"] = None if not expected else out[f"nmb_{d}_mean"] / expected
    out["all_finite"] = finite
    out["constraints_ok"] = bool(cons_ok)
    return out


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def fill_missing(r: dict[str, Any]) -> dict[str, Any]:
    """Replace nulls so a failed run still passes the schema and reaches the residual outcome.

    Applied after ``decide``. A null only arises from a missing or non-finite value, which already
    sets ``all_finite``, ``parity_ok`` or ``constraints_ok`` to False.
    """
    return {
        k: ("missing" if k.startswith("sign_") else MISSING) if v is None else v for k, v in r.items()
    }


# --------------------------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _npz_bytes(arrays: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _unit_input_sha(unit: str, cfg: dict[str, Any], ic_sha: str | None) -> str:
    payload = {
        "unit": unit,
        "cfg": cfg,
        "code": {p.name: _sha256(p.read_bytes()) for p in CODE_FILES},
        "jax": importlib.metadata.version("jax"),
        "ic_sha": ic_sha,
    }
    return _sha256(json.dumps(payload, sort_keys=True).encode())


def _load_unit(unit_dir: Path, unit: str, input_sha: str) -> tuple[dict[str, Any], str] | None:
    """Arrays and artifact sha256 of a finished unit, or None if it cannot be reused."""
    stamp_path, data_path = unit_dir / f"{unit}.json", unit_dir / f"{unit}.npz"
    if not (stamp_path.is_file() and data_path.is_file()):
        return None
    stamp = json.loads(stamp_path.read_text())
    data = data_path.read_bytes()
    if stamp.get("input_sha256") != input_sha or stamp.get("artifact_sha256") != _sha256(data):
        return None
    with np.load(io.BytesIO(data)) as z:
        return {k: z[k] for k in z.files}, stamp["artifact_sha256"]


def _save_unit(unit_dir: Path, unit: str, input_sha: str, arrays: dict[str, Any]) -> None:
    data = _npz_bytes(arrays)
    _atomic_write(unit_dir / f"{unit}.npz", data)
    stamp = {"input_sha256": input_sha, "artifact_sha256": _sha256(data)}
    _atomic_write(unit_dir / f"{unit}.json", json.dumps(stamp).encode())


# --------------------------------------------------------------------------------------------
# Dynamics (jax; imported only inside unit processes)
# --------------------------------------------------------------------------------------------


def _build_engine(n_waters: int) -> dict[str, Any]:
    """Energy, constraint and step functions. State arrays are (seeds, waters, 3 atoms, xyz)."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "1"
    os.environ["PROLIX_BAOAB_F64_INTERNAL"] = "1"
    sys.path.insert(0, str(ROOT / "src"))

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from prolix.constants import COULOMB_CONSTANT
    from prolix.physics import settle
    from prolix.simulate import AKMA_TIME_UNIT_FS

    r_oh, r_hh = float(settle.TIP3P_ROH), float(settle.TIP3P_RHH)
    masses = jnp.asarray([MASS_O, MASS_H, MASS_H], dtype=jnp.float64)
    m = masses[:, None]  # broadcasts over (..., 3 atoms, xyz)
    inv_m = 1.0 / m

    n_atoms = 3 * n_waters
    iu, ju = np.triu_indices(n_atoms, k=1)
    inter = (iu // 3) != (ju // 3)
    iu, ju = iu[inter], ju[inter]
    charges = np.tile([Q_O, Q_H, Q_H], n_waters)
    qq = jnp.asarray(COULOMB_CONSTANT * charges[iu] * charges[ju])
    oo = (iu % 3 == 0) & (ju % 3 == 0)
    ou, ov = jnp.asarray(iu[oo]), jnp.asarray(ju[oo])
    ii, jj = jnp.asarray(iu), jnp.asarray(ju)

    def energy_one(x: Any) -> Any:
        r = x.reshape(n_atoms, 3)
        d = r[ii] - r[jj]
        coul = jnp.sum(qq / jnp.sqrt(jnp.sum(d * d, axis=-1)))
        d_oo = r[ou] - r[ov]
        s6 = (SIGMA_O**2 / jnp.sum(d_oo * d_oo, axis=-1)) ** 3
        lj = jnp.sum(4.0 * EPS_O * (s6 * s6 - s6))
        rest = 0.5 * K_RESTRAINT * jnp.sum(x[:, 0, :] ** 2)
        return coul + lj + rest

    energy = jax.vmap(energy_one)
    grad = jax.vmap(jax.grad(energy_one))

    def force(x: Any) -> Any:
        return -grad(x)

    def comps(a: Any, atom: int) -> tuple[Any, Any, Any]:
        return (a[..., atom, 0], a[..., atom, 1], a[..., atom, 2])

    def pack(o: Any, h1: Any, h2: Any) -> Any:
        return jnp.stack([jnp.stack(o, -1), jnp.stack(h1, -1), jnp.stack(h2, -1)], axis=-2)

    def rel_o(x: Any) -> Any:
        return x - x[..., 0:1, :]

    def mass_lanes(a: Any) -> tuple[Any, Any, Any]:
        shape = a.shape[:-2]
        return tuple(jnp.full(shape, mm, dtype=jnp.float64) for mm in (MASS_O, MASS_H, MASS_H))

    # ---- repo helpers, exactly as the Pallas kernel calls them --------------------------
    def horn(q_ref: Any, q_unc: Any) -> tuple[Any, Any]:
        o, h1, h2 = settle._settle_water_vec3(
            comps(q_ref, 0), comps(q_ref, 1), comps(q_ref, 2),
            comps(q_unc, 0), comps(q_unc, 1), comps(q_unc, 2),
            r_oh, r_hh, MASS_O, MASS_H, None, False, use_f32_math=False,
        )  # fmt: skip
        return pack(o, h1, h2), jnp.zeros((), dtype=jnp.float64)

    def r_step(q_unc: Any, q_con: Any, p_pre: Any, h: Any) -> Any:
        mo, m1, m2 = mass_lanes(p_pre)
        o, h1, h2 = settle._r_step_and_am_vec3(
            comps(q_unc, 0), comps(q_unc, 1), comps(q_unc, 2),
            comps(q_con, 0), comps(q_con, 1), comps(q_con, 2),
            comps(p_pre, 0), comps(p_pre, 1), comps(p_pre, 2),
            mo, m1, m2, h, MASS_O, MASS_H, None, False, use_f32_math=False,
            inv_half_dt_in=1.0 / h,
        )  # fmt: skip
        return pack(o, h1, h2)

    def settle_vel(p: Any, q: Any) -> Any:
        mo, m1, m2 = mass_lanes(p)
        o, h1, h2 = settle._settle_vel_and_am_vec3(
            comps(p, 0), comps(p, 1), comps(p, 2),
            comps(q, 0), comps(q, 1), comps(q, 2),
            mo, m1, m2, MASS_O, MASS_H, jnp.ones(mo.shape, dtype=bool),
            use_f32_math=False, box_xyz=None,
        )  # fmt: skip
        return pack(o, h1, h2)

    # ---- textbook reference: SHAKE along old bonds, exact RATTLE ------------------------
    incidence = jnp.asarray([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0]])  # OH1, OH2, HH
    coupling = (incidence / masses) @ incidence.T
    lengths = jnp.asarray([r_oh, r_oh, r_hh], dtype=jnp.float64)

    def solve3(a: Any, b: Any) -> Any:
        """Closed-form 3x3 solve. Not jnp.linalg.solve: see the hang note at settle.py 802-809."""
        r0, r1, r2 = a[..., 0, :], a[..., 1, :], a[..., 2, :]
        c0, c1, c2 = jnp.cross(r1, r2), jnp.cross(r2, r0), jnp.cross(r0, r1)
        det = jnp.sum(r0 * c0, axis=-1, keepdims=True)
        return (b[..., 0:1] * c0 + b[..., 1:2] * c1 + b[..., 2:3] * c2) / det

    def shake(q_ref: Any, q_unc: Any) -> tuple[Any, Any]:
        s = incidence @ q_ref  # old bond vectors, (..., 3 constraints, xyz)

        def position(g: Any) -> Any:
            return q_unc + inv_m * (incidence.T @ (g[..., None] * s))

        def newton(_i: int, g: Any) -> Any:
            r = incidence @ position(g)
            sigma = jnp.sum(r * r, axis=-1) - lengths**2
            jac = 2.0 * coupling * (r @ jnp.swapaxes(s, -1, -2))
            return g - solve3(jac, sigma)

        g = jax.lax.fori_loop(0, SHAKE_ITERS, newton, jnp.zeros(q_unc.shape[:-1]))
        q = position(g)
        r = incidence @ q
        return q, jnp.max(jnp.abs(jnp.linalg.norm(r, axis=-1) - lengths))

    def rattle(p: Any, q: Any) -> Any:
        r = incidence @ q
        rv = jnp.sum(r * (incidence @ (p * inv_m)), axis=-1)
        a = coupling * (r @ jnp.swapaxes(r, -1, -2))
        mu = solve3(a, -rv)
        return p + incidence.T @ (mu[..., None] * r)

    def rigid_projection(p: Any, q: Any) -> Any:
        """The repo's rigid-body velocity projection on flattened (N, 3) arrays."""
        flat_n = int(np.prod(p.shape[:-1]))
        wi = jnp.arange(flat_n).reshape(-1, 3)
        mass_flat = jnp.tile(masses, flat_n // 3)
        out = settle.project_tip3p_waters_momentum_rigid(
            p.reshape(-1, 3), q.reshape(-1, 3), mass_flat, wi
        )
        return out.reshape(p.shape)

    # ---- steps ---------------------------------------------------------------------------
    def _water_step(x: Any, p: Any, f: Any, dt: Any, constrain: Any, project: bool) -> Any:
        h = 0.5 * dt
        q0 = rel_o(x)
        p1 = p + h * f
        if project:
            p1 = rigid_projection(p1, q0)
        qu1 = q0 + h * p1 * inv_m
        qc1, res1 = constrain(q0, qu1)
        pm = r_step(qu1, qc1, p1, h)
        if project:
            pm = rigid_projection(pm, qc1)
        qu2 = qc1 + h * pm * inv_m
        qc2, res2 = constrain(qc1, qu2)
        pf = r_step(qu2, qc2, pm, h)
        x_new = x[..., 0:1, :] + qc2
        f_new = force(x_new)
        p_new = settle_vel(pf + h * f_new, rel_o(x_new))
        return x_new, p_new, f_new, jnp.maximum(res1, res2)

    def _verlet_step(x: Any, p: Any, f: Any, dt: Any, damping: Any) -> Any:
        h = 0.5 * dt
        q0 = rel_o(x)
        ph = p + h * f
        qu = q0 + dt * ph * inv_m
        qc, res = shake(q0, qu)
        ph = ph + m * (qc - qu) / dt
        x_new = x[..., 0:1, :] + qc
        f_new = force(x_new)
        p_new = rattle(ph + h * f_new, rel_o(x_new))
        return x_new, p_new * damping, f_new, res

    def make_step(arm: str, dt_akma: float, dt_fs: float) -> Any:
        dt = jnp.asarray(dt_akma, dtype=jnp.float64)
        damping = jnp.asarray(1.0, dtype=jnp.float64)
        if arm == "N":
            g_ns = NEG_TARGET / (KB * TEMPERATURE_K)
            damping = jnp.asarray(math.exp(-g_ns * dt_fs * 1e-6), dtype=jnp.float64)
        if arm in ("B", "N"):
            return lambda x, p, f: _verlet_step(x, p, f, dt, damping)
        constrain = shake if arm == "D" else horn
        return lambda x, p, f: _water_step(x, p, f, dt, constrain, arm == "C")

    def kinetic(p: Any) -> Any:
        return 0.5 * jnp.sum(p * p * inv_m, axis=(1, 2, 3))

    def bond_error(x: Any) -> Any:
        return jnp.max(jnp.abs(jnp.linalg.norm(incidence @ x, axis=-1) - lengths))

    def velocity_residual(x: Any, p: Any) -> Any:
        r = incidence @ x
        r_hat = r / jnp.linalg.norm(r, axis=-1, keepdims=True)
        return jnp.max(jnp.abs(jnp.sum(r_hat * (incidence @ (p * inv_m)), axis=-1)))

    return {
        "jax": jax,
        "jnp": jnp,
        "settle": settle,
        "akma_fs": float(AKMA_TIME_UNIT_FS),
        "masses": masses,
        "r_oh": r_oh,
        "r_hh": r_hh,
        "energy": energy,
        "force": force,
        "rattle": rattle,
        "rel_o": rel_o,
        "make_step": make_step,
        "kinetic": kinetic,
        "bond_error": bond_error,
        "velocity_residual": velocity_residual,
    }


def _template(r_oh: float, r_hh: float) -> np.ndarray:
    half = r_hh / 2.0
    mid = math.sqrt(r_oh**2 - half**2)
    xyz = np.array([[0.0, 0.0, 0.0], [half, -mid, 0.0], [-half, -mid, 0.0]])
    mass = np.array([MASS_O, MASS_H, MASS_H])
    return xyz - mass @ xyz / mass.sum()


def _initial_lattice(n_waters: int, seeds: int, r_oh: float, r_hh: float) -> np.ndarray:
    side = np.arange(-3, 4) * LATTICE_SPACING
    grid = np.array(np.meshgrid(side, side, side, indexing="ij")).reshape(3, -1).T
    centres = grid[np.argsort(np.sum(grid**2, axis=1), kind="stable")[:n_waters]]
    tmpl = _template(r_oh, r_hh)
    out = []
    for seed in range(seeds):
        q = np.random.default_rng(1000 + seed).normal(size=(n_waters, 4))
        w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        ).transpose(2, 0, 1)
        out.append(centres[:, None, :] + np.einsum("wij,aj->wai", rot, tmpl))
    return np.stack(out)


def unit_initial_state(cfg: dict[str, Any]) -> dict[str, Any]:
    """Equilibrate every seed with the reference integrator plus velocity rescaling."""
    eng = _build_engine(cfg["n_waters"])
    jax, jnp = eng["jax"], eng["jnp"]
    seeds, n_w = cfg["n_seeds"], cfg["n_waters"]
    target_ke = 0.5 * 6 * n_w * KB * TEMPERATURE_K
    x = jnp.asarray(_initial_lattice(n_w, seeds, eng["r_oh"], eng["r_hh"]))
    raw = np.stack([np.random.default_rng(2000 + s).normal(size=(n_w, 3, 3)) for s in range(seeds)])
    p = jnp.asarray(raw) * jnp.sqrt(eng["masses"][:, None] * KB * TEMPERATURE_K)
    p = eng["rattle"](p, eng["rel_o"](x))

    def rescale(mom: Any) -> Any:
        return mom * jnp.sqrt(target_ke / eng["kinetic"](mom))[:, None, None, None]

    p = rescale(p)
    step = eng["make_step"]("B", 0.5 / eng["akma_fs"], 0.5)
    every = 100
    n_blocks = max(1, round(cfg["equil_ps"] * 1000.0 / 0.5 / every))

    def block(carry: Any, _: Any) -> Any:
        def body(_i: int, c: Any) -> Any:
            return step(*c)[:3]

        x_b, p_b, f_b = jax.lax.fori_loop(0, every, body, carry)
        return (x_b, rescale(p_b), f_b), None

    (x, p, _f), _ = jax.jit(lambda c: jax.lax.scan(block, c, None, length=n_blocks))(
        (x, p, eng["force"](x))
    )
    if x.dtype != jnp.float64 or p.dtype != jnp.float64:
        raise RuntimeError(f"expected float64, got {x.dtype} / {p.dtype}")
    if not (bool(jnp.all(jnp.isfinite(x))) and bool(jnp.all(jnp.isfinite(p)))):
        raise RuntimeError("equilibration produced non-finite state")
    return {"x": np.asarray(x), "p": np.asarray(p)}


def unit_fidelity(cfg: dict[str, Any], ic: dict[str, Any]) -> dict[str, Any]:
    """Arm A transcription against the real Pallas batch kernels (interpret mode, gamma=0)."""
    eng = _build_engine(cfg["n_waters"])
    jax, jnp, settle = eng["jax"], eng["jnp"], eng["settle"]
    b, n_w = 2, cfg["n_waters"]
    n = 3 * n_w
    x = jnp.asarray(ic["x"][:b])
    p = jnp.asarray(ic["p"][:b])
    masses = jnp.tile(eng["masses"], n_w)
    wi = jnp.arange(n, dtype=jnp.int32).reshape(n_w, 3)
    wm = jnp.ones((n_w,), dtype=jnp.int32)
    seeds = jnp.zeros((b, 2), dtype=jnp.uint32)
    pre_batched = (True, True, True, False, True, False, False, False, True, True)
    post_batched = (True, True, True, False, False, False, True)
    pos_diff, mom_diff = [], []
    for dt_fs in DTS.values():
        dt_akma = dt_fs / eng["akma_fs"]
        dt_b = jnp.full((b,), dt_akma, dtype=jnp.float64)
        kt_b = jnp.zeros((b,), dtype=jnp.float64)
        step = jax.jit(eng["make_step"]("A", dt_akma, dt_fs))

        @jax.jit
        def pre(xk: Any, pk: Any, fk: Any, dt_b: Any = dt_b, kt_b: Any = kt_b) -> Any:
            return settle._pallas_baoab_pre_force_batch(
                b, pre_batched, xk, pk, fk, masses, seeds, wi, wm, None, dt_b, kt_b, 0.0,
                eng["r_oh"], eng["r_hh"], MASS_O, MASS_H, False, True, True,
                f64_accumulators=True,
            )  # fmt: skip

        @jax.jit
        def post(xk: Any, pk: Any, fk: Any, dt_b: Any = dt_b) -> Any:
            return settle._pallas_baoab_post_force_batch(
                b, post_batched, xk, pk, fk, masses, wi, wm, dt_b, MASS_O, MASS_H, True,
                f64_accumulators=True,
            )  # fmt: skip

        xa, pa, fa = x, p, eng["force"](x)
        xk, pk, fk = x.reshape(b, n, 3), p.reshape(b, n, 3), fa.reshape(b, n, 3)
        worst_x = worst_p = 0.0
        for _ in range(cfg["parity_steps"]):
            xa, pa, fa, _res = step(xa, pa, fa)
            xk, pk = pre(xk, pk, fk)
            fk = eng["force"](xk.reshape(b, n_w, 3, 3)).reshape(b, n, 3)
            pk = post(xk, pk, fk)
            if xk.dtype != jnp.float64 or pk.dtype != jnp.float64:
                raise RuntimeError(f"kernel returned {xk.dtype} / {pk.dtype}, expected float64")
            worst_x = accumulate_diff(worst_x, xk, xa.reshape(b, n, 3))
            worst_p = accumulate_diff(worst_p, pk, pa.reshape(b, n, 3))
        pos_diff.append(worst_x)
        mom_diff.append(worst_p)
    return {"pos_diff": np.asarray(pos_diff), "mom_diff": np.asarray(mom_diff)}


def unit_trajectory(cfg: dict[str, Any], ic: dict[str, Any], arm: str, dt_key: str) -> dict[str, Any]:
    """One NVE arm at one dt, all seeds batched, sampled every ``SAMPLE_FS``."""
    eng = _build_engine(cfg["n_waters"])
    jax, jnp = eng["jax"], eng["jnp"]
    dt_fs = DTS[dt_key]
    step = eng["make_step"](arm, dt_fs / eng["akma_fs"], dt_fs)
    every = round(SAMPLE_FS / dt_fs)
    n_samples = round(cfg["ps"] * 1000.0 / SAMPLE_FS)
    x0, p0 = jnp.asarray(ic["x"]), jnp.asarray(ic["p"])

    def sample(x: Any, p: Any) -> tuple[Any, Any]:
        ke = eng["kinetic"](p)
        return eng["energy"](x) + ke, ke

    def block(carry: Any, _: Any) -> Any:
        def body(_i: int, c: Any) -> Any:
            x, p, f, bond, vres, sres = c
            x, p, f, res = step(x, p, f)
            return (
                x, p, f,
                jnp.maximum(bond, eng["bond_error"](x)),
                jnp.maximum(vres, eng["velocity_residual"](x, p)),
                jnp.maximum(sres, res),
            )  # fmt: skip

        carry = jax.lax.fori_loop(0, every, body, carry)
        return carry, sample(carry[0], carry[1])

    zero = jnp.asarray(0.0, dtype=jnp.float64)
    carry0 = (x0, p0, eng["force"](x0), zero, zero, zero)
    run = jax.jit(lambda c: jax.lax.scan(block, c, None, length=n_samples))
    carry, (etot, ke) = jax.block_until_ready(run(carry0))
    seconds_per_step = math.nan
    if cfg.get("project_ps"):  # smoke only: time the already-compiled trajectory
        start = time.perf_counter()
        jax.block_until_ready(run(carry0))
        seconds_per_step = (time.perf_counter() - start) / (n_samples * every)
    e0, ke0 = sample(x0, p0)
    if etot.dtype != jnp.float64 or carry[0].dtype != jnp.float64:
        raise RuntimeError(f"expected float64, got {etot.dtype} / {carry[0].dtype}")
    return {
        "t_ps": np.arange(n_samples + 1) * SAMPLE_FS * 1e-3,
        "etot": np.concatenate([np.asarray(e0)[None], np.asarray(etot)]),
        "ke": np.concatenate([np.asarray(ke0)[None], np.asarray(ke)]),
        "max_bond_err": np.asarray(carry[3]),
        "max_vel_residual": np.asarray(carry[4]),
        "max_shake_residual": np.asarray(carry[5]),
        "seconds_per_step": np.asarray(seconds_per_step),
    }


def run_unit(unit: str, cfg: dict[str, Any], unit_dir: Path, input_sha: str) -> None:
    if unit == "ic":
        arrays = unit_initial_state(cfg)
    else:
        with np.load(unit_dir / "ic.npz") as z:
            ic = {k: z[k] for k in z.files}
        if unit == "fidelity":
            arrays = unit_fidelity(cfg, ic)
        else:
            arm, dt_key = unit.split("_")
            arrays = unit_trajectory(cfg, ic, arm, dt_key)
    _save_unit(unit_dir, unit, input_sha, arrays)


# --------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _ensure_unit(
    unit: str, cfg: dict[str, Any], unit_dir: Path, ic_sha: str | None, timeout_s: float,
    log: dict[str, list[str]],
) -> tuple[dict[str, Any], str] | None:  # fmt: skip
    """Reuse a stamped unit, else run it in its own process. None if it failed."""
    input_sha = _unit_input_sha(unit, cfg, ic_sha)
    found = _load_unit(unit_dir, unit, input_sha)
    if found is not None:
        log["reused"].append(f"{unit} from {unit_dir / (unit + '.npz')}")
        return found
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--unit", unit, "--cfg", json.dumps(cfg),
        "--unit-dir", str(unit_dir), "--input-sha", input_sha,
    ]  # fmt: skip
    logger.info("running unit %s", unit)
    try:
        code = subprocess.run(cmd, timeout=timeout_s, check=False).returncode
    except subprocess.TimeoutExpired:
        code = -1
    found = _load_unit(unit_dir, unit, input_sha) if code == 0 else None
    if found is None:
        logger.error("unit %s failed (exit %d)", unit, code)
        log["failed"].append(f"{unit} exit {code}")
    return found


def smoke_gate(
    result: dict[str, Any], cells: dict[str, dict[str, Any]], project_ps: float, unit_limit_s: float,
    job_limit_s: float,
) -> list[str]:  # fmt: skip
    """Reasons the registered run must not start. Also logs the projected wall time."""
    bad = [k for k in ("parity_ok", "constraints_ok", "all_finite") if not result[k]]
    total_s = 0.0
    for unit, cell in cells.items():
        per_step = float(cell["seconds_per_step"])
        unit_s = per_step * project_ps * 1000.0 / DTS[unit.split("_")[1]]
        total_s += unit_s
        logger.info("projected %s: %.3f ms/step, %.2f h", unit, per_step * 1e3, unit_s / 3600.0)
        if not unit_s <= WALL_MARGIN * unit_limit_s:  # also catches NaN
            bad.append(f"{unit} projected {unit_s:.0f} s against unit timeout {unit_limit_s:.0f} s")
    logger.info("projected total %.2f h", total_s / 3600.0)
    if not total_s <= WALL_MARGIN * job_limit_s:
        bad.append(f"projected total {total_s:.0f} s against job limit {job_limit_s:.0f} s")
    return bad


def run_all(
    cfg: dict[str, Any], unit_dir: Path, out: Path, timeout_s: float, smoke: bool, job_limit_s: float
) -> int:
    log: dict[str, list[str]] = {"reused": [], "failed": []}
    cells: dict[str, dict[str, Any]] = {}
    parity: tuple[dict[str, Any], str] | None = None
    ic = _ensure_unit("ic", cfg, unit_dir, None, timeout_s, log)
    if ic is not None:
        ic_sha = ic[1]
        parity = _ensure_unit("fidelity", cfg, unit_dir, ic_sha, timeout_s, log)
        for arm in ARMS:
            for dt_key in DTS:
                unit = f"{arm}_{dt_key}"
                found = _ensure_unit(unit, cfg, unit_dir, ic_sha, timeout_s, log)
                if found is not None:
                    cells[unit] = found[0]

    result = summarise(cells, cfg["n_waters"], smoke)
    pos, mom, parity_ok = math.nan, math.nan, False
    if parity is not None:
        pos, mom, parity_ok = parity_result(parity[0]["pos_diff"], parity[0]["mom_diff"])
    result.update(
        schema_version=SCHEMA_VERSION,
        git_sha=_git_sha(),
        n_seeds=cfg["n_seeds"],
        ps=cfg["ps"],
        equil_ps=cfg["equil_ps"],
        parity_max_pos_diff=pos,
        parity_max_mom_diff=mom,
        parity_ok=parity_ok,
        n_failed_units=len(log["failed"]),
        failed_units=log["failed"],
        reused_units=log["reused"],
    )
    result = _json_safe(result)
    result.update(decide(result))
    result = fill_missing(result)
    payload = json.dumps(result, indent=2, allow_nan=False).encode()
    _atomic_write(out, payload)
    results_path = os.environ.get("BTH_RESULTS_PATH")
    if results_path:
        _atomic_write(Path(results_path), payload)
    logger.info("verdict=%s valid=%s failed=%d", result["verdict"], result["valid"], len(log["failed"]))
    if smoke:
        reasons = smoke_gate(result, cells, cfg["project_ps"], timeout_s, job_limit_s)
        if reasons:
            logger.error("smoke gate failed: %s", "; ".join(reasons))
            return 1
    return 1 if log["failed"] else 0


# --------------------------------------------------------------------------------------------
# Self-test (numpy only)
# --------------------------------------------------------------------------------------------


def _synthetic_cells(
    a: float, b: float, n: float | None = None, noise: float = 0.0, bond: float = 1e-13,
    d_arm: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Cells with chosen drifts (kcal/(mol ns dof)) for 16 seeds of 32 waters."""
    rng = np.random.default_rng(0)
    n_dof, seeds = 6 * 32, 16
    t_ps = np.linspace(0.0, 200.0, 401)
    drifts = {"A": a, "B": b, "C": a, "D": b if d_arm is None else d_arm,
              "N": b - NEG_TARGET if n is None else n}  # fmt: skip
    cells = {}
    for arm in ARMS:
        for d in DTS:
            jitter = noise * rng.normal(size=seeds)
            etot = -100.0 + (t_ps * 1e-3)[:, None] * (drifts[arm] + jitter)[None, :] * n_dof
            cells[f"{arm}_{d}"] = {
                "t_ps": t_ps,
                "etot": etot,
                "ke": np.full((t_ps.size, seeds), 0.5 * n_dof * KB * TEMPERATURE_K),
                "max_bond_err": bond,
                "max_vel_residual": 1e-13,
                "max_shake_residual": 1e-14,
            }
    return cells


def self_test(emit_dir: Path | None = None) -> None:
    def check(name: str, cond: bool) -> None:
        if not cond:
            raise SystemExit(f"self-test failed: {name}")

    t = np.linspace(0.0, 100.0, 11)
    e = np.stack([5.0 + 2.0 * t * 1e-3 * 4, 7.0 - 3.0 * t * 1e-3 * 4], axis=1)
    check("slope", np.allclose(drift_per_seed(t, e, 4), [2.0, -3.0]))
    m, lo, hi = mean_ci(np.arange(8.0))
    half = 2.364624 * math.sqrt(6.0) / math.sqrt(8.0)
    check("t interval", math.isclose(m, 3.5) and math.isclose(hi - m, half) and math.isclose(m - lo, half))
    check("nan interval", math.isnan(mean_ci(np.array([1.0, math.nan]))[0]))
    zeros = np.zeros(3)
    for bad in (math.nan, math.inf):
        poisoned = np.array([0.0, bad, 0.0])
        for a_, b_ in ((poisoned, zeros), (zeros, poisoned), (poisoned, poisoned)):
            worst = accumulate_diff(0.0, a_, b_)
            check(f"non-finite {bad} parity", math.isnan(worst))
            check("NaN stays", math.isnan(accumulate_diff(worst, zeros, zeros)))
            check("NaN fails gate", not parity_result([0.0, worst], [0.0, 0.0])[2])
            check("NaN fails gate (momentum)", not parity_result([0.0, 0.0], [worst, 0.0])[2])
    check("parity pass", parity_result([accumulate_diff(0.0, zeros, zeros)], [0.0])[2])
    check("parity over tolerance", not parity_result([1e-6], [0.0])[2])

    def run(cells: dict[str, Any], parity: bool = True, smoke: bool = False) -> dict[str, Any]:
        r = summarise(cells, 32, smoke)
        r.update(
            parity_ok=parity, schema_version=SCHEMA_VERSION, git_sha="synthetic", n_seeds=16,
            ps=200.0, equil_ps=20.0, parity_max_pos_diff=0.0, parity_max_mom_diff=0.0,
            n_failed_units=0, failed_units=[], reused_units=[],
        )  # fmt: skip
        r = _json_safe(r)
        r.update(decide(r))
        return fill_missing(r)

    def with_nan(arm: str) -> dict[str, dict[str, Any]]:
        cells = _synthetic_cells(-0.02, 0.0)
        cells[f"{arm}_dt1"]["etot"][5, 0] = math.nan
        return cells

    def make(a_drift: float, **kw: Any) -> dict[str, Any]:
        return run(_synthetic_cells(a_drift, 0.0, **kw))

    missing = _synthetic_cells(-0.02, 0.0)
    del missing["B_dt05"]
    cases = {
        "supported": ("supported", make(-0.02, noise=1e-4)),
        "not_isolated_d_like_a": ("not_isolated", make(-0.02, d_arm=-0.02, noise=1e-4)),
        "not_isolated_d_partial": ("not_isolated", make(-0.02, d_arm=-0.004, noise=1e-4)),
        "heating": ("heating", make(0.02, noise=1e-4)),
        "heating_d_like_a": ("heating", make(0.02, d_arm=0.02, noise=1e-4)),
        "refuted": ("refuted", make(2e-4, noise=1e-4)),
        "inconclusive_cooling": ("inconclusive", make(-0.003, noise=1e-4)),
        "inconclusive_heating": ("inconclusive", make(0.003, noise=1e-4)),
        "invalid_positive_control": ("invalid", run(_synthetic_cells(-0.02, -0.004))),
        "invalid_underpowered": ("invalid", make(2e-4, noise=0.01)),
        "invalid_negative_control": ("invalid", make(-0.02, n=0.0)),
        "invalid_parity": ("invalid", run(_synthetic_cells(-0.02, 0.0), parity=False)),
        "invalid_bonds": ("invalid", make(-0.02, bond=1e-6)),
        "invalid_nan_bonds": ("invalid", make(-0.02, bond=math.nan)),
        "invalid_nan_energy_a": ("invalid", run(with_nan("A"))),
        "invalid_nan_energy_d": ("invalid", run(with_nan("D"))),
        "invalid_missing_unit": ("invalid", run(missing)),
        "invalid_smoke": ("invalid", run(_synthetic_cells(-0.02, 0.0), smoke=True)),
    }
    for name, (expected, res) in cases.items():
        check(f"{name}: got {res['verdict']}", res["verdict"] == expected)
        if emit_dir is not None:
            _atomic_write(emit_dir / f"{name}.json", json.dumps(res, allow_nan=False).encode())
    check("jax not imported", "jax" not in sys.modules)
    logger.info("self-test passed (%d decision cases)", len(cases))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--unit-dir", type=Path, help="per-unit results (resume state)")
    parser.add_argument("--n-waters", type=int, default=32)
    parser.add_argument("--n-seeds", type=int, default=16)
    parser.add_argument("--ps", type=float, default=200.0)
    parser.add_argument("--equil-ps", type=float, default=20.0)
    parser.add_argument("--parity-steps", type=int, default=20)
    parser.add_argument("--unit-timeout-s", type=float, default=7200.0)
    parser.add_argument("--job-limit-s", type=float, default=43200.0, help="slurm --time, for the smoke gate")
    parser.add_argument(
        "--smoke", action="store_true",
        help="short run of every unit at production shapes: gates parity, constraints and wall time",
    )  # fmt: skip
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--emit-synthetic", type=Path, help="with --self-test: write result JSONs")
    parser.add_argument("--unit", help=argparse.SUPPRESS)
    parser.add_argument("--cfg", help=argparse.SUPPRESS)
    parser.add_argument("--input-sha", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)

    if args.self_test:
        self_test(args.emit_synthetic)
        return 0
    if args.unit_dir is None:
        parser.error("--unit-dir is required")
    if args.unit:
        run_unit(args.unit, json.loads(args.cfg), args.unit_dir, args.input_sha)
        return 0
    if args.out is None:
        parser.error("--out is required")
    cfg: dict[str, Any] = {
        "n_waters": args.n_waters,
        "n_seeds": args.n_seeds,
        "ps": args.ps,
        "equil_ps": args.equil_ps,
        "parity_steps": args.parity_steps,
    }
    if args.smoke:
        # Seeds and waters stay at production values so the timing is representative.
        cfg.update(ps=0.5, equil_ps=0.5, parity_steps=3, project_ps=args.ps)
    elif args.n_seeds < 8 or args.ps < 50.0 or args.n_seeds > len(_T975):
        parser.error("registered run needs 8 <= --n-seeds <= 32 and --ps >= 50")
    return run_all(
        cfg, args.unit_dir.resolve(), args.out, args.unit_timeout_s, args.smoke, args.job_limit_s
    )


if __name__ == "__main__":
    raise SystemExit(main())
