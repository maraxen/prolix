#!/usr/bin/env python3
"""Exact Ewald k-sum against smooth PME (orders 4 and 5) on the 1vii gold arrays (backlog 5703).

Run ``29d1497c`` localized the 1vii neighbor-list residual to the reciprocal term: Prolix
-155788.842957 and OpenMM Reference -155780.243770 kcal/mol at a 32^3 grid. This script computes,
in NumPy only and without importing prolix, JAX or OpenMM:

* the reciprocal-space Ewald energy by the exact k-sum, at increasing spherical cutoffs;
* smooth PME (Essmann et al. 1995) at spline orders 4 and 5 on 32^3, 64^3 and 128^3 grids.

"Reciprocal" here means what both engines report under that name: mesh (or k-sum) + Ewald self
energy + neutralising background. The -erf exclusion term is not part of it.

The B-spline weights and moduli are built by recursion for a general order, deliberately not copied
from ``src/prolix/physics/pme.py``. The one convention taken from an engine is the replacement of a
vanishing modulus (order 5 at Nyquist) by the mean of its neighbours, as in OpenMM 8.3.1
``ReferencePME.cpp::pme_calculate_bsplines_moduli``.

Exit status: 0 a registered answer (spline_order or prolix_suspect), 1 complete but inconclusive,
2 incomplete or a control failed. ``--out`` holds ``run_complete = 0`` until the run finishes.

Self-test (synthetic systems only)::

    python3 scripts/experiments/nl_1vii_recip_discriminate.py --self-test

Run (cluster; see scripts/slurm/nl_1vii_recip_discriminate.slurm)::

    bth run --output-paths "$OUT" -- uv run --no-sync python \\
      scripts/experiments/nl_1vii_recip_discriminate.py --out "$OUT"
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

log = logging.getLogger("nl_1vii_recip_discriminate")

_REPO = Path(__file__).resolve().parents[2]
_GOLD = _REPO / "data" / "oracles" / "openmm_8.3.1" / "nl_1vii.json"
_CONSTANTS = _REPO / "src" / "prolix" / "constants.py"
# data/oracles/openmm_8.3.1/MANIFEST
GOLD_SHA256 = "f5791309c6f299be9c49eec8c29dfe21efee8e5e64536db7d5fdaacb9f8b614d"

# src/prolix/constants.py (checked against the file at run time).
COULOMB_CONSTANT = 332.06371329919216

# Reciprocal + self + background, kcal/mol, 32^3 grid. Run 29d1497c (job 34166883).
PROLIX_REF_KCAL = -155788.842957
OPENMM_REF_KCAL = -155780.243770

ENGINE_GRID = 32
GRIDS = (32, 64, 128)
ORDERS = (4, 5)
KSUM_CUTOFFS = (16, 20, 24, 28, 32)

# Tolerances, kcal/mol. Fixed before any value on the gold arrays; reasons in the sidecar.
OPENMM_TOL = 0.02
PROLIX_TOL = 0.2
PROLIX_SUSPECT_MIN = 1.0
KSUM_CONV_TOL = 1e-3
FINE_GRID_TOL = 0.25
MADELUNG_TOL = 1e-6
ALPHA_INVARIANCE_TOL = 1e-6
FACTORIZATION_TOL = 1e-7
NEUTRAL_TOL_E = 1e-8

NACL_MADELUNG = 1.747564594633182
MODULUS_FLOOR = 1e-7
MISSING = -9999.0


# --------------------------------------------------------------------------- Ewald pieces
def self_energy(q: np.ndarray, alpha: float) -> float:
    return float(-alpha / math.sqrt(math.pi) * COULOMB_CONSTANT * np.sum(q * q))


def background_energy(q: np.ndarray, alpha: float, volume: float) -> float:
    return float(-math.pi * np.sum(q) ** 2 / (2.0 * alpha**2 * volume) * COULOMB_CONSTANT)


def ksum_mesh(
    pos: np.ndarray, q: np.ndarray, length: float, alpha: float, cutoffs: tuple[int, ...]
) -> dict[int, float]:
    """Exact reciprocal sum over 0 < |n| <= cutoff in a cubic box, for each cutoff.

    ``exp(2 pi i n.s)`` factorizes per axis, so each n_x is one (M, N) @ (N, M) product with
    M = 2 nmax + 1. Only n_x >= 0 is visited (S(-n) = conj S(n)). Memory is O(M N).
    """
    nmax = max(cutoffs)
    n = np.arange(-nmax, nmax + 1)
    s = pos / length
    ex, ey, ez = (np.exp(2j * np.pi * np.outer(n, s[:, d])) for d in range(3))
    n2_yz = n[:, None] ** 2 + n[None, :] ** 2
    total = dict.fromkeys(cutoffs, 0.0)
    for nx in range(nmax + 1):
        sf = (ey * (q * ex[nx + nmax])) @ ez.T
        n2 = nx * nx + n2_yz
        m2 = np.where(n2 > 0, n2, 1) / length**2
        term = np.where(n2 > 0, np.exp(-(np.pi**2) * m2 / alpha**2) / m2, 0.0)
        term *= sf.real**2 + sf.imag**2
        weight = 1.0 if nx == 0 else 2.0
        for c in cutoffs:
            total[c] += weight * float(term[n2 <= c * c].sum())
    pref = COULOMB_CONSTANT / (2.0 * np.pi * length**3)
    return {c: pref * v for c, v in total.items()}


def ksum_mesh_naive(
    pos: np.ndarray, q: np.ndarray, length: float, alpha: float, cutoff: int
) -> float:
    """Same sum without factorization or symmetry. Small systems only."""
    n = np.arange(-cutoff, cutoff + 1)
    vecs = np.stack(np.meshgrid(n, n, n, indexing="ij"), axis=-1).reshape(-1, 3)
    n2 = np.sum(vecs**2, axis=1)
    vecs = vecs[(n2 > 0) & (n2 <= cutoff * cutoff)]
    sf = np.exp(2j * np.pi * (vecs @ pos.T) / length) @ q
    m2 = np.sum(vecs**2, axis=1) / length**2
    terms = np.exp(-(np.pi**2) * m2 / alpha**2) / m2 * np.abs(sf) ** 2
    return float(COULOMB_CONSTANT / (2.0 * np.pi * length**3) * terms.sum())


def real_space_energy(pos: np.ndarray, q: np.ndarray, length: float, alpha: float) -> float:
    """erfc pair sum over periodic images until erfc(alpha r) < 3e-17. Small systems only."""
    reach = math.ceil(6.0 / alpha / length) + 1
    shifts = np.arange(-reach, reach + 1) * length
    images = np.stack(np.meshgrid(shifts, shifts, shifts, indexing="ij"), axis=-1).reshape(-1, 3)
    delta = pos[:, None, None, :] - pos[None, :, None, :] + images[None, None, :, :]
    r = np.sqrt(np.sum(delta**2, axis=-1))
    keep = (r > 1e-12) & (r < 6.0 / alpha)
    qq = np.broadcast_to((q[:, None] * q[None, :])[:, :, None], r.shape)[keep]
    erfc = np.vectorize(math.erfc, otypes=[np.float64])(alpha * r[keep])
    return float(0.5 * COULOMB_CONSTANT * np.sum(qq * erfc / r[keep]))


def ewald_total(pos: np.ndarray, q: np.ndarray, length: float, alpha: float, nmax: int) -> float:
    return (
        real_space_energy(pos, q, length, alpha)
        + ksum_mesh(pos, q, length, alpha, (nmax,))[nmax]
        + self_energy(q, alpha)
        + background_energy(q, alpha, length**3)
    )


# --------------------------------------------------------------------------- smooth PME
def bspline(order: int, x: np.ndarray) -> np.ndarray:
    """Cardinal B-spline M_order(x), support (0, order), by the Cox-de Boor recursion."""
    if order == 2:
        return np.maximum(0.0, 1.0 - np.abs(x - 1.0))
    lower = x * bspline(order - 1, x) + (order - x) * bspline(order - 1, x - 1.0)
    return lower / (order - 1)


def spline_moduli(k: int, order: int) -> np.ndarray:
    """|sum_j M_order(j) exp(2 pi i m j / k)|^2 for m in 0..k-1, with OpenMM's Nyquist rule."""
    j = np.arange(1, order)
    values = bspline(order, j.astype(np.float64))
    mod = np.abs(np.exp(2j * np.pi * np.outer(np.arange(k), j) / k) @ values) ** 2
    for i in np.flatnonzero(mod < MODULUS_FLOOR):
        mod[i] = 0.5 * (mod[(i - 1) % k] + mod[(i + 1) % k])
    return mod


def spme_mesh(
    pos: np.ndarray,
    q: np.ndarray,
    length: float,
    alpha: float,
    k: int,
    order: int,
    *,
    deconvolve: bool = True,
) -> float:
    """Smooth PME mesh energy in a cubic box. ``deconvolve=False`` is a negative control."""
    frac = np.mod(pos / length, 1.0) * k
    base = np.floor(frac).astype(np.int64)
    offsets = np.arange(order)
    w = bspline(order, (frac - base)[:, :, None] + offsets)  # (N, 3, order)
    idx = (base[:, :, None] - offsets) % k
    flat = (
        idx[:, 0, :, None, None] * k + idx[:, 1, None, :, None]
    ) * k + idx[:, 2, None, None, :]
    weights = (
        q[:, None, None, None]
        * w[:, 0, :, None, None]
        * w[:, 1, None, :, None]
        * w[:, 2, None, None, :]
    )
    grid = np.bincount(flat.ravel(), weights.ravel(), minlength=k**3).reshape(k, k, k)
    fq = np.fft.rfftn(grid)
    mx = np.fft.fftfreq(k) * k / length
    mz = np.fft.rfftfreq(k) * k / length
    m2 = mx[:, None, None] ** 2 + mx[None, :, None] ** 2 + mz[None, None, :] ** 2
    m2[0, 0, 0] = 1.0
    green = np.exp(-(np.pi**2) * m2 / alpha**2) / m2
    green[0, 0, 0] = 0.0
    if deconvolve:
        mod = spline_moduli(k, order)
        green /= mod[:, None, None] * mod[None, :, None] * mod[None, None, : mz.size]
    # rfft keeps half of the z axis: interior planes count twice.
    hermitian = np.full(mz.size, 2.0)
    hermitian[0] = 1.0
    if k % 2 == 0:
        hermitian[-1] = 1.0
    total = np.sum(green * (fq.real**2 + fq.imag**2) * hermitian[None, None, :])
    return float(COULOMB_CONSTANT / (2.0 * np.pi * length**3) * total)


# --------------------------------------------------------------------------- controls
def synthetic_water(length: float, n_mol: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Neutral, off-grid water-like charges (random orientation; overlaps are irrelevant here)."""
    rng = np.random.default_rng(seed)
    o = rng.uniform(0.0, length, (n_mol, 3))
    d = rng.normal(size=(n_mol, 2, 3))
    d *= 0.9572 / np.linalg.norm(d, axis=-1, keepdims=True)
    pos = np.concatenate([o[:, None, :], o[:, None, :] + d], axis=1).reshape(-1, 3)
    return pos, np.tile([-0.834, 0.417, 0.417], n_mol)


def nacl_cell(a: float) -> tuple[np.ndarray, np.ndarray]:
    basis = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.float64)
    cation = basis * a / 2.0
    anion = (cation + np.array([a / 2.0, 0.0, 0.0])) % a
    return np.concatenate([cation, anion]), np.repeat([1.0, -1.0], 4)


def analytic_controls() -> tuple[dict[str, bool], dict[str, float]]:
    """Controls of the k-sum, self term and prefactor against references it was not built from."""
    a = 5.64
    pos, q = nacl_cell(a)
    madelung = -4.0 * NACL_MADELUNG * COULOMB_CONSTANT / (a / 2.0)
    d_madelung = ewald_total(pos, q, a, 1.0, 16) - madelung

    # Off-lattice, neutral and charged: the total must not depend on the splitting parameter.
    rng = np.random.default_rng(5703)
    length = 12.0
    pos = rng.uniform(0.0, length, (16, 3))
    q = rng.uniform(-1.0, 1.0, 16)
    q -= q.mean()
    d_alpha = ewald_total(pos, q, length, 0.6, 24) - ewald_total(pos, q, length, 0.9, 24)
    charged = q + 0.1
    d_alpha_charged = ewald_total(pos, charged, length, 0.6, 24) - ewald_total(
        pos, charged, length, 0.9, 24
    )
    d_fact = ksum_mesh(pos, q, length, 0.6, (10,))[10] - ksum_mesh_naive(pos, q, length, 0.6, 10)

    values = {
        "madelung_error_kcal": d_madelung,
        "alpha_invariance_error_kcal": d_alpha,
        "alpha_invariance_charged_error_kcal": d_alpha_charged,
        "factorization_error_kcal": d_fact,
    }
    controls = {
        "control_madelung": abs(d_madelung) <= MADELUNG_TOL,
        "control_alpha_invariance": max(abs(d_alpha), abs(d_alpha_charged))
        <= ALPHA_INVARIANCE_TOL,
        "control_ksum_factorization": abs(d_fact) <= FACTORIZATION_TOL,
    }
    return controls, values


def converges(errors: list[float]) -> bool:
    """Errors against the k-sum shrink along the grid ladder and end inside FINE_GRID_TOL."""
    shrinking = all(
        abs(b) < max(abs(a), FINE_GRID_TOL) for a, b in itertools.pairwise(errors)
    )
    return shrinking and abs(errors[-1]) <= FINE_GRID_TOL


# --------------------------------------------------------------------------- measurement
def measure(
    pos: np.ndarray,
    q: np.ndarray,
    length: float,
    alpha: float,
    grids: tuple[int, ...],
    cutoffs: tuple[int, ...],
) -> tuple[dict[str, bool], dict[str, float]]:
    """k-sum ladder and SPME ladders, each as mesh + self + background."""
    offset = self_energy(q, alpha) + background_energy(q, alpha, length**3)
    log.info("exact k-sum, cutoffs %s", cutoffs)
    ks = ksum_mesh(pos, q, length, alpha, cutoffs)
    exact = ks[cutoffs[-1]]
    row: dict[str, float] = {f"ksum_n{c}_kcal": v + offset for c, v in ks.items()}
    row["ksum_kcal"] = exact + offset
    row["ksum_last_step_kcal"] = exact - ks[cutoffs[-2]]
    controls = {"control_ksum_converged": abs(exact - ks[cutoffs[-2]]) <= KSUM_CONV_TOL}
    for order in ORDERS:
        errors = []
        for k in grids:
            log.info("SPME order %d grid %d", order, k)
            mesh = spme_mesh(pos, q, length, alpha, k, order)
            row[f"spme{order}_g{k}_kcal"] = mesh + offset
            row[f"spme{order}_g{k}_error_kcal"] = mesh - exact
            errors.append(mesh - exact)
        controls[f"control_spme{order}_converges"] = converges(errors)
    return controls, row


def incomplete_row(reason: str) -> dict:
    """Row for a run that did not finish; run_complete = 0 keeps it out of every passing outcome."""
    return {
        "run_complete": 0,
        "controls_ok": 0,
        "verdict": "incomplete",
        "error": reason,
        "abs_spme4_minus_prolix_kcal": MISSING,
        "abs_spme5_minus_openmm_kcal": MISSING,
    }


def evaluate_gate(spme4: float, spme5: float, controls: dict[str, bool]) -> dict:
    """Turn the two engine-grid energies and the controls into the result row. Pure."""
    if not (controls and math.isfinite(spme4) and math.isfinite(spme5)):
        return incomplete_row("missing controls or non-finite energy")
    d4 = abs(spme4 - PROLIX_REF_KCAL)
    d5 = abs(spme5 - OPENMM_REF_KCAL)
    ok = all(controls.values())
    if not ok:
        verdict = "invalid"
    elif d5 <= OPENMM_TOL and d4 <= PROLIX_TOL:
        verdict = "spline_order"
    elif d5 <= OPENMM_TOL and d4 >= PROLIX_SUSPECT_MIN:
        verdict = "prolix_suspect"
    else:
        verdict = "inconclusive"
    return {
        "run_complete": 1,
        "controls_ok": int(ok),
        "verdict": verdict,
        "error": "",
        "abs_spme4_minus_prolix_kcal": d4,
        "abs_spme5_minus_openmm_kcal": d5,
        "spme4_minus_prolix_kcal": spme4 - PROLIX_REF_KCAL,
        "spme5_minus_openmm_kcal": spme5 - OPENMM_REF_KCAL,
        **{k: int(v) for k, v in controls.items()},
    }


def exit_code(row: dict) -> int:
    return {"spline_order": 0, "prolix_suspect": 0, "inconclusive": 1}.get(row["verdict"], 2)


def constant_from_source() -> float:
    for line in _CONSTANTS.read_text().splitlines():
        if line.startswith("COULOMB_CONSTANT"):
            return float(line.split("=")[1].split("#")[0])
    raise RuntimeError("COULOMB_CONSTANT not found in prolix/constants.py")


def run(gold: Path) -> dict:
    raw = gold.read_bytes()
    rec = json.loads(raw)
    pos = np.asarray(rec["positions_A"], dtype=np.float64)
    q = np.asarray(rec["charges"], dtype=np.float64)
    box = np.asarray(rec["box_A"], dtype=np.float64)
    alpha = float(rec["pme_alpha_per_angstrom"])
    if not np.all(box == box[0]):
        raise RuntimeError("box is not cubic; this script handles cubic boxes only")
    if not (np.isfinite(pos).all() and np.isfinite(q).all()):
        raise RuntimeError("non-finite positions or charges")
    length = float(box[0])

    controls, values = analytic_controls()
    m_controls, m_row = measure(pos, q, length, alpha, GRIDS, KSUM_CUTOFFS)
    controls.update(m_controls)
    controls.update(
        {
            "control_gold_sha256": hashlib.sha256(raw).hexdigest() == GOLD_SHA256,
            "control_gold_settings": alpha == 0.34
            and int(rec["pme_grid_points"]) == ENGINE_GRID
            and pos.shape == (int(rec["n_atoms"]), 3),
            "control_neutral": abs(float(q.sum())) <= NEUTRAL_TOL_E,
            "control_coulomb_constant": constant_from_source() == COULOMB_CONSTANT,
        }
    )
    row = evaluate_gate(
        m_row[f"spme4_g{ENGINE_GRID}_kcal"], m_row[f"spme5_g{ENGINE_GRID}_kcal"], controls
    )
    row.update(values)
    row.update(m_row)

    # Diagnostics; none of these enters the gate.
    q32 = q.astype(np.float32).astype(np.float64)
    pos32 = pos.astype(np.float32).astype(np.float64)
    row.update(
        {
            "spme4_g32_float32_inputs_kcal": spme_mesh(pos32, q32, length, alpha, ENGINE_GRID, 4)
            + self_energy(q32, alpha)
            + background_energy(q32, alpha, length**3),
            "spme4_minus_spme5_g64_kcal": m_row["spme4_g64_kcal"] - m_row["spme5_g64_kcal"],
            "prolix_minus_openmm_g64_run_29d1497c_kcal": -0.286,
            "prolix_minus_ksum_kcal": PROLIX_REF_KCAL - m_row["ksum_kcal"],
            "openmm_minus_ksum_kcal": OPENMM_REF_KCAL - m_row["ksum_kcal"],
            "self_energy_kcal": self_energy(q, alpha),
            "background_energy_kcal": background_energy(q, alpha, length**3),
            "net_charge_e": float(q.sum()),
            "prolix_ref_kcal": PROLIX_REF_KCAL,
            "openmm_ref_kcal": OPENMM_REF_KCAL,
            "oracle_sha256": hashlib.sha256(raw).hexdigest(),
        }
    )
    return row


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
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }


def write_json_atomic(path: Path, row: dict) -> None:
    """Write via a per-process temporary file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def self_test() -> int:
    """Synthetic systems only; never reads the gold arrays."""
    checks: list[tuple[str, bool]] = []
    controls, values = analytic_controls()
    log.info("analytic control errors: %s", values)
    checks += list(controls.items())

    # Partition of unity and the two exact moduli at Nyquist (1/9 for order 4; 0 for order 5).
    u = np.linspace(0.0, 0.999, 11)
    for order in ORDERS:
        total = bspline(order, u[:, None] + np.arange(order)).sum(axis=1)
        checks.append((f"order {order} partition of unity", bool(np.allclose(total, 1.0))))
    checks.append(("order 4 Nyquist modulus", abs(spline_moduli(32, 4)[16] - 1.0 / 9.0) < 1e-12))
    m5 = spline_moduli(32, 5)
    checks.append(("order 5 Nyquist rule", abs(m5[16] - 0.5 * (m5[15] + m5[17])) < 1e-15))

    # A 1/64-volume analogue of 1vii: same alpha and grid spacing (8, 16, 32 <-> 32, 64, 128).
    length = 43.30948498633194 / 4.0
    pos, q = synthetic_water(length, 39, 0)
    m_controls, row = measure(pos, q, length, 0.34, (8, 16, 32), (8, 10, 12, 14))
    for order in ORDERS:
        errs = [row[f"spme{order}_g{k}_error_kcal"] for k in (8, 16, 32)]
        log.info("synthetic order %d errors (8,16,32), x64 for 1vii size: %s",
                 order, [64.0 * e for e in errs])
    checks += list(m_controls.items())

    exact = row["ksum_n14_kcal"] - self_energy(q, 0.34)
    raw = [spme_mesh(pos, q, length, 0.34, k, 4, deconvolve=False) - exact for k in (8, 16, 32)]
    checks.append(("NEG no deconvolution fails convergence", not converges(raw)))
    pos_n, q_n = nacl_cell(5.64)
    no_self = ewald_total(pos_n, q_n, 5.64, 1.0, 16) - self_energy(q_n, 1.0)
    madelung = -4.0 * NACL_MADELUNG * COULOMB_CONSTANT / 2.82
    checks.append(("NEG dropped self term misses Madelung", abs(no_self - madelung) > 1.0))

    p, o, good = PROLIX_REF_KCAL, OPENMM_REF_KCAL, {"x": True}
    cases = [
        ("spline_order", evaluate_gate(p, o, good), "spline_order"),
        ("prolix_suspect", evaluate_gate(p + 8.0, o, good), "prolix_suspect"),
        ("NEG swapped orders", evaluate_gate(o, p, good), "inconclusive"),
        ("NEG gray band", evaluate_gate(p + 0.5, o, good), "inconclusive"),
        ("NEG OpenMM not reproduced", evaluate_gate(p + 8.0, o + 1.0, good), "inconclusive"),
        ("NEG failed control", evaluate_gate(p, o, {"x": False}), "invalid"),
        ("NEG NaN", evaluate_gate(float("nan"), o, good), "incomplete"),
        ("NEG no controls", evaluate_gate(p, o, {}), "incomplete"),
    ]
    checks += [(name, r["verdict"] == want) for name, r, want in cases]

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
        write_json_atomic(args.out, row)
    except Exception as exc:
        write_json_atomic(args.out, incomplete_row(f"{type(exc).__name__}: {exc}"))
        log.exception("run failed")
        return 2
    log.info("verdict=%s d4=%s d5=%s", row["verdict"],
             row["abs_spme4_minus_prolix_kcal"], row["abs_spme5_minus_openmm_kcal"])
    return exit_code(row)


if __name__ == "__main__":
    raise SystemExit(main())
