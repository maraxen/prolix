#!/usr/bin/env python3
"""Stage 0A static falsification study for MTT / effective-resistance sparse electrostatics.

Implements the adversarially cohered Stage 0A protocol documented in
``.praxia/docs/specs/261210_mtt-effective-resistance-sparse-electrostatics-spike.md``
(backlog ``#7219``). Runs pure-NumPy/SciPy exact linear algebra and variance
analysis (plus Prolix's EFA-Lebedev kernel on non-periodic droplets) under
``bathos`` tracking.

Usage:
  bth run --tags mtt,stage0a,sparse-electrostatics --campaign-id <id> \
      --output-paths outputs/experiments/mtt_stage0a/mtt_stage0a_results.json \
      -- uv run python scripts/experiments/mtt_sparse_electrostatics_stage0a.py \
      --out outputs/experiments/mtt_stage0a/mtt_stage0a_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Pinned Prolix AKMA constants (AGENTS.md + efa_coulomb.py)
# ---------------------------------------------------------------------------
COULOMB_CONSTANT = 332.06371329919216  # kcal * A / (mol * e^2)
AKMA_FS = 48.88821291839  # fs per AKMA time unit
KB = 0.00198720425864083  # kcal / (mol * K)

ALPHA = 0.34  # A^-1
RC = 9.0  # A
DT_FS = 2.0
DT_AKMA = DT_FS / AKMA_FS
GAMMA_PS = 1.0
GAMMA_AKMA = GAMMA_PS * (AKMA_FS / 1000.0)
TEMP_K = 300.0

# TIP3P geometry & parameters
TIP3P_ROH = 0.9572
TIP3P_THETA = math.radians(104.52)
TIP3P_QO = -0.834
TIP3P_QH = 0.417
TIP3P_MO = 15.9994
TIP3P_MH = 1.008

K_GRID = (8, 16, 32, 64)
K_MAX_RECIP = 7  # converged to <1e-10 for alpha=0.34, L~12-13 A


def laplacian_pseudoinverse(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Moore-Penrose pseudoinverse of graph Laplacian L = D - W."""
    deg = np.sum(W, axis=1)
    L = np.diag(deg) - W
    evals, evecs = np.linalg.eigh(L)
    cutoff = max(1e-12, 1e-10 * float(np.max(evals)))
    inv_evals = np.where(evals > cutoff, 1.0 / np.maximum(evals, cutoff), 0.0)
    L_pinv = (evecs * inv_evals[None, :]) @ evecs.T
    diag = np.diag(L_pinv)
    R_eff = diag[:, None] + diag[None, :] - 2.0 * L_pinv
    np.fill_diagonal(R_eff, 0.0)
    R_eff = np.maximum(R_eff, 0.0)
    return L_pinv, R_eff


def normalize_probs_budget(raw: np.ndarray, expected_edges: float) -> np.ndarray:
    """Water-filling normalization: sum_{i<j} min(1, c * raw_ij) == expected_edges."""
    n = raw.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    w = np.maximum(raw[iu, ju], 0.0)
    nonzero = w > 0.0
    m_pos = int(np.sum(nonzero))
    target = min(float(expected_edges), float(m_pos))
    if target <= 0.0 or m_pos == 0:
        return np.zeros((n, n), dtype=np.float64)
    w_pos = w[nonzero]
    if target >= m_pos:
        p_vec = np.where(nonzero, 1.0, 0.0)
    else:
        lo, hi = 0.0, float(target / max(float(np.min(w_pos)), 1e-30)) * 2.0
        while float(np.sum(np.minimum(1.0, hi * w_pos))) < target:
            hi *= 2.0
            if hi > 1e60:
                break
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if float(np.sum(np.minimum(1.0, mid * w_pos))) < target:
                lo = mid
            else:
                hi = mid
        p_vec = np.where(nonzero, np.clip(0.5 * (lo + hi) * w, 1e-12, 1.0), 0.0)
    P = np.zeros((n, n), dtype=np.float64)
    P[iu, ju] = p_vec
    P[ju, iu] = p_vec
    return P


def normalize_group_probs_budget(
    raw_g: np.ndarray,
    group_atoms: list[np.ndarray],
    expected_atom_edges: float,
) -> np.ndarray:
    """Water-filling group probs where group pair (A,B) carries |A|*|B| atom pairs."""
    g_cnt = raw_g.shape[0]
    iu, ju = np.triu_indices(g_cnt, k=1)
    pair_cost = np.array(
        [len(group_atoms[a]) * len(group_atoms[b]) for a, b in zip(iu, ju, strict=True)],
        dtype=np.float64,
    )
    w = np.maximum(raw_g[iu, ju], 0.0)
    nonzero = (w > 0.0) & (pair_cost > 0.0)
    max_cost = float(np.sum(pair_cost[nonzero]))
    target = min(float(expected_atom_edges), max_cost)
    if target <= 0.0 or not np.any(nonzero):
        return np.zeros((g_cnt, g_cnt), dtype=np.float64)
    w_pos = w[nonzero]
    c_pos = pair_cost[nonzero]
    if target >= max_cost:
        p_vec = np.where(nonzero, 1.0, 0.0)
    else:
        ratio_min = float(np.min(w_pos))
        hi = max(target / max(ratio_min * float(np.min(c_pos)), 1e-30), 1.0) * 2.0
        while float(np.sum(c_pos * np.minimum(1.0, hi * w_pos))) < target:
            hi *= 2.0
            if hi > 1e60:
                break
        lo = 0.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if float(np.sum(c_pos * np.minimum(1.0, mid * w_pos))) < target:
                lo = mid
            else:
                hi = mid
        p_vec = np.where(nonzero, np.clip(0.5 * (lo + hi) * w, 1e-12, 1.0), 0.0)
    Pg = np.zeros((g_cnt, g_cnt), dtype=np.float64)
    Pg[iu, ju] = p_vec
    Pg[ju, iu] = p_vec
    return Pg


def heating_metrics_from_cov(Sigma: np.ndarray, masses: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-atom dT via lambda_max(Sigma_ii) and Tr(Sigma_ii)/3."""
    evals = np.linalg.eigvalsh(Sigma)
    lmax = np.maximum(evals[:, -1], 0.0)
    trace = np.maximum(np.trace(Sigma, axis1=1, axis2=2), 0.0)
    dT_lmax = (DT_AKMA * lmax) / (2.0 * GAMMA_AKMA * masses * KB)
    dT_trace = (DT_AKMA * trace) / (6.0 * GAMMA_AKMA * masses * KB)
    return {"lmax": lmax, "trace": trace, "dT_lmax": dT_lmax, "dT_trace": dT_trace}


def exact_atom_sampling_cov(F_pair: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Exact analytical per-atom 3x3 force-noise covariance for independent pair sampling."""
    n = F_pair.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(P > 0.0, (1.0 - P) / P, 0.0)
    # Zero out self
    np.fill_diagonal(factor, 0.0)
    # Also where F_pair is identically zero
    zero_mask = np.all(F_pair == 0.0, axis=2)
    factor = np.where(zero_mask, 0.0, factor)
    # Sigma[i, a, b] = sum_j factor[i, j] * F_pair[i, j, a] * F_pair[i, j, b]
    Sigma = np.einsum("ij,ija,ijb->iab", factor, F_pair, F_pair, optimize=True)
    if Sigma.shape != (n, 3, 3):
        raise ValueError(f"Expected Sigma shape {(n, 3, 3)}, got {Sigma.shape}")
    return Sigma


def exact_group_sampling_cov(
    F_pair: np.ndarray,
    group_atoms: list[np.ndarray],
    Pg: np.ndarray,
    n_atoms: int,
) -> np.ndarray:
    """Exact per-atom 3x3 covariance when sampling whole neutral-group pairs (A,B)."""
    g_cnt = len(group_atoms)
    Sigma = np.zeros((n_atoms, 3, 3), dtype=np.float64)
    for A in range(g_cnt):
        idx_a = group_atoms[A]
        for B in range(g_cnt):
            if A == B:
                continue
            p = Pg[A, B]
            if p <= 0.0 or p >= 1.0:
                continue
            fac = (1.0 - p) / p
            idx_b = group_atoms[B]
            # Net force from group B onto each atom a in A
            F_aB = np.sum(F_pair[np.ix_(idx_a, idx_b)], axis=1)  # (|A|, 3)
            Sigma[idx_a] += fac * (F_aB[:, :, None] * F_aB[:, None, :])
    return Sigma


def summarize_sampler(
    name: str,
    F_exact: np.ndarray,
    Sigma: np.ndarray,
    masses: np.ndarray,
    slices: dict[str, np.ndarray],
    n_mc: int = 0,
    mc_rms_rel: float | None = None,
    mc_solute_rms_rel: float | None = None,
    mc_solute_max: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize exact covariance, expected RMS error, and per-slice heating."""
    hm = heating_metrics_from_cov(Sigma, masses)
    total_f_rms = float(np.sqrt(np.mean(np.sum(F_exact**2, axis=1))))
    # Expected relative RMS force error directly from exact variance:
    # E[sum_i ||dF_i||^2] = sum_i Tr(Sigma_ii)
    exp_rms_err = float(np.sqrt(np.mean(hm["trace"]) / max(total_f_rms**2, 1e-30)))
    row: dict[str, Any] = {
        "method": name,
        "max_dT_lmax_K": float(np.max(hm["dT_lmax"])),
        "p95_dT_lmax_K": float(np.percentile(hm["dT_lmax"], 95)),
        "median_dT_lmax_K": float(np.median(hm["dT_lmax"])),
        "max_dT_trace_K": float(np.max(hm["dT_trace"])),
        "expected_rel_rms_force_err": exp_rms_err,
        "slice_metrics": {},
    }
    for sname, sidx in slices.items():
        if len(sidx) == 0:
            continue
        f_sub = F_exact[sidx]
        sub_rms_sq = float(np.mean(np.sum(f_sub**2, axis=1)))
        sub_tr = float(np.mean(hm["trace"][sidx]))
        row["slice_metrics"][sname] = {
            "count": len(sidx),
            "max_dT_lmax_K": float(np.max(hm["dT_lmax"][sidx])),
            "mean_dT_lmax_K": float(np.mean(hm["dT_lmax"][sidx])),
            "expected_rel_rms_err": float(np.sqrt(sub_tr / max(sub_rms_sq, 1e-30))),
        }
    if mc_rms_rel is not None:
        row["mc_rel_rms_force_err"] = float(mc_rms_rel)
    if mc_solute_rms_rel is not None:
        row["mc_solute_rel_rms_err"] = float(mc_solute_rms_rel)
    if mc_solute_max is not None:
        row["mc_solute_max_force_err"] = float(mc_solute_max)
    if extra:
        row.update(extra)
    return row


def monte_carlo_atom_errors(
    rng: np.random.Generator,
    F_pair: np.ndarray,
    P: np.ndarray,
    F_exact: np.ndarray,
    solute_idx: np.ndarray,
    n_draws: int = 80,
) -> tuple[float, float, float]:
    """Run unbiased sparse Monte Carlo draws to verify RMS/max solute force error."""
    n = F_pair.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    p_ij = P[iu, ju]
    f_ij = F_pair[iu, ju]  # force ON i FROM j
    active = p_ij > 0.0
    iu_a, ju_a, p_a, f_a = iu[active], ju[active], p_ij[active], f_ij[active]
    det_mask = p_a >= 1.0 - 1e-12
    stoch_mask = ~det_mask

    f_det = np.zeros((n, 3), dtype=np.float64)
    if np.any(det_mask):
        np.add.at(f_det, iu_a[det_mask], f_a[det_mask])
        np.add.at(f_det, ju_a[det_mask], -f_a[det_mask])

    sq_all = []
    sq_sol = []
    max_sol = []
    denom_all = max(float(np.mean(np.sum(F_exact**2, axis=1))), 1e-30)
    denom_sol = max(float(np.mean(np.sum(F_exact[solute_idx] ** 2, axis=1))), 1e-30) if len(solute_idx) else 1.0
    for _ in range(n_draws):
        f_est = f_det.copy()
        if np.any(stoch_mask):
            keep = rng.random(int(np.sum(stoch_mask))) < p_a[stoch_mask]
            if np.any(keep):
                w = (1.0 / p_a[stoch_mask][keep])[:, None] * f_a[stoch_mask][keep]
                np.add.at(f_est, iu_a[stoch_mask][keep], w)
                np.add.at(f_est, ju_a[stoch_mask][keep], -w)
        diff = f_est - F_exact
        sq_all.append(float(np.mean(np.sum(diff**2, axis=1))))
        if len(solute_idx):
            dsol = diff[solute_idx]
            norms_sol = np.sqrt(np.sum(dsol**2, axis=1))
            sq_sol.append(float(np.mean(norms_sol**2)))
            max_sol.append(float(np.max(norms_sol)))
    rel_all = math.sqrt(float(np.mean(sq_all)) / denom_all)
    rel_sol = math.sqrt(float(np.mean(sq_sol)) / denom_sol) if sq_sol else rel_all
    sol_max = float(np.mean(max_sol)) if max_sol else 0.0
    return rel_all, rel_sol, sol_max


# ---------------------------------------------------------------------------
# System Builders
# ---------------------------------------------------------------------------
def _place_tip3p(o_pos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Place O, H1, H2 for one rigid TIP3P water with random orientation."""
    z = rng.normal(size=3)
    z /= np.linalg.norm(z)
    u_vec = rng.normal(size=3)
    u_vec -= np.dot(u_vec, z) * z
    u_vec /= np.linalg.norm(u_vec)
    v_vec = np.cross(z, u_vec)
    half_th = 0.5 * TIP3P_THETA
    h1 = o_pos + TIP3P_ROH * (math.cos(half_th) * z + math.sin(half_th) * u_vec)
    h2 = o_pos + TIP3P_ROH * (math.cos(half_th) * z - math.sin(half_th) * u_vec)
    # Unused v_vec only for orthonormal orientation; mix small random azimuthal twist
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    ax = math.cos(phi) * u_vec + math.sin(phi) * v_vec
    h1 = o_pos + TIP3P_ROH * (math.cos(half_th) * z + math.sin(half_th) * ax)
    h2 = o_pos + TIP3P_ROH * (math.cos(half_th) * z - math.sin(half_th) * ax)
    return np.stack([o_pos, h1, h2], axis=0)


def build_periodic_tip3p(
    n_waters: int,
    with_nacl: bool,
    seed: int,
) -> dict[str, Any]:
    """Build deterministic periodic TIP3P water box (with optional Na+/Cl-)."""
    rng = np.random.default_rng(seed)
    n_slots = n_waters + (2 if with_nacl else 0)
    grid_n = math.ceil(n_slots ** (1.0 / 3.0))
    # Water number density 0.0334 molecules / A^3 -> L = (n_waters / 0.0334)^(1/3)
    n_mol_vol = n_waters + (1.0 if with_nacl else 0.0)
    L = (n_mol_vol / 0.0334) ** (1.0 / 3.0)
    spacing = L / grid_n
    pts = []
    for ix in range(grid_n):
        for iy in range(grid_n):
            for iz in range(grid_n):
                jitter = rng.uniform(-0.18 * spacing, 0.18 * spacing, size=3)
                pts.append((np.array([ix + 0.5, iy + 0.5, iz + 0.5]) * spacing + jitter) % L)
    pts = np.array(pts)
    rng.shuffle(pts)

    pos_list: list[np.ndarray] = []
    q_list: list[float] = []
    m_list: list[float] = []
    groups: list[np.ndarray] = []
    water_o: list[int] = []
    water_h: list[int] = []
    ions: list[int] = []

    idx = 0
    if with_nacl:
        na_pos = np.array([L * 0.5 - 2.25, L * 0.5, L * 0.5]) % L
        cl_pos = np.array([L * 0.5 + 2.25, L * 0.5, L * 0.5]) % L
        # Exclude lattice points too close to Na+ or Cl-
        keep = []
        for p in pts:
            d1 = (p - na_pos) - L * np.round((p - na_pos) / L)
            d2 = (p - cl_pos) - L * np.round((p - cl_pos) / L)
            if np.linalg.norm(d1) > 2.6 and np.linalg.norm(d2) > 2.6:
                keep.append(p)
        water_centers = np.array(keep[:n_waters])
        pos_list.extend([na_pos, cl_pos])
        q_list.extend([1.0, -1.0])
        m_list.extend([22.98977, 35.453])
        groups.append(np.array([0, 1], dtype=np.int64))
        ions.extend([0, 1])
        idx = 2
    else:
        water_centers = pts[:n_waters]

    for c in water_centers:
        mol = _place_tip3p(c, rng)
        for k in range(3):
            pos_list.append(mol[k])
        q_list.extend([TIP3P_QO, TIP3P_QH, TIP3P_QH])
        m_list.extend([TIP3P_MO, TIP3P_MH, TIP3P_MH])
        groups.append(np.array([idx, idx + 1, idx + 2], dtype=np.int64))
        water_o.append(idx)
        water_h.extend([idx + 1, idx + 2])
        idx += 3

    return {
        "positions": np.array(pos_list, dtype=np.float64),
        "charges": np.array(q_list, dtype=np.float64),
        "masses": np.array(m_list, dtype=np.float64),
        "box": L,
        "periodic": True,
        "groups": groups,
        "slices": {
            "ion": np.array(ions, dtype=np.int64),
            "solute": np.array(ions, dtype=np.int64),
            "water_O": np.array(water_o, dtype=np.int64),
            "water_H": np.array(water_h, dtype=np.int64),
        },
    }


def build_droplet_helix(n_waters: int = 112, seed: int = 2026) -> dict[str, Any]:
    """Build non-periodic confined solvated charged helix + weak-q aliphatic solute droplet."""
    rng = np.random.default_rng(seed)
    pos_list: list[np.ndarray] = []
    q_list: list[float] = []
    m_list: list[float] = []
    charged_sol: list[int] = []
    neutral_sol: list[int] = []

    # 24-atom alpha-helix-like backbone + neutral/aliphatic sidechain points
    n_sol = 24
    for i in range(n_sol):
        ang = i * 1.745329
        r_hel = 2.3 if i % 3 != 2 else 3.8
        z_hel = (i - 0.5 * (n_sol - 1)) * 0.55
        pos_list.append(np.array([r_hel * math.cos(ang), r_hel * math.sin(ang), z_hel]))
        if i == 0:
            q_list.append(1.0)  # N-terminus +1
            m_list.append(14.007)
            charged_sol.append(i)
        elif i == n_sol - 1:
            q_list.append(-1.0)  # C-terminus -1
            m_list.append(15.999)
            charged_sol.append(i)
        elif i % 3 == 2:
            # Near-neutral aliphatic CH3/CH2 atom (F1 budget-theft test target!)
            q_i = 0.02 * (1.0 if (i % 2 == 0) else -1.0)
            q_list.append(q_i)
            m_list.append(12.011 if i % 6 == 2 else 1.008)
            neutral_sol.append(i)
        else:
            # Zero net backbone dipole pairs (+0.45 / -0.45)
            q_list.append(0.45 if (i % 2 == 1) else -0.45)
            m_list.append(12.011 if (i % 2 == 1) else 15.999)
            charged_sol.append(i)

    # Balance any residual tiny charge from aliphatic rounding onto interior atom 1
    residual = float(np.sum(q_list))
    q_list[1] -= residual
    sol_pos = np.array(pos_list, dtype=np.float64)

    # Sample well-separated water centers inside spherical shell around solute
    r_drop = 11.4
    centers: list[np.ndarray] = []
    while len(centers) < n_waters:
        cand = rng.uniform(-r_drop, r_drop, size=3)
        r_c = float(np.linalg.norm(cand))
        if r_c > r_drop - 0.8:
            continue
        if np.min(np.linalg.norm(sol_pos - cand[None, :], axis=1)) < 2.6:
            continue
        if centers and np.min(np.linalg.norm(np.array(centers) - cand[None, :], axis=1)) < 2.65:
            continue
        centers.append(cand)

    groups: list[np.ndarray] = [np.arange(n_sol, dtype=np.int64)]
    water_o: list[int] = []
    water_h: list[int] = []
    interior_idx: list[int] = list(range(n_sol))
    surface_idx: list[int] = []
    idx = n_sol
    for c in centers:
        mol = _place_tip3p(c, rng)
        r_c = float(np.linalg.norm(c))
        for k in range(3):
            pos_list.append(mol[k])
        q_list.extend([TIP3P_QO, TIP3P_QH, TIP3P_QH])
        m_list.extend([TIP3P_MO, TIP3P_MH, TIP3P_MH])
        groups.append(np.array([idx, idx + 1, idx + 2], dtype=np.int64))
        water_o.append(idx)
        water_h.extend([idx + 1, idx + 2])
        if r_c > 8.5:
            surface_idx.extend([idx, idx + 1, idx + 2])
        else:
            interior_idx.extend([idx, idx + 1, idx + 2])
        idx += 3

    return {
        "positions": np.array(pos_list, dtype=np.float64),
        "charges": np.array(q_list, dtype=np.float64),
        "masses": np.array(m_list, dtype=np.float64),
        "box": None,
        "periodic": False,
        "groups": groups,
        "slices": {
            "charged_solute": np.array(charged_sol, dtype=np.int64),
            "near_neutral_solute": np.array(neutral_sol, dtype=np.int64),
            "solute": np.arange(n_sol, dtype=np.int64),
            "water_O": np.array(water_o, dtype=np.int64),
            "water_H": np.array(water_h, dtype=np.int64),
            "interior": np.array(interior_idx, dtype=np.int64),
            "surface": np.array(surface_idx, dtype=np.int64),
        },
    }


def build_nacl_water_droplet(n_atoms_target: int, seed: int) -> dict[str, Any]:
    """Build non-periodic TIP3P water + Na+/Cl- droplet for N-scaling ladder."""
    rng = np.random.default_rng(seed)
    n_waters = max(4, (n_atoms_target - 2) // 3)
    # Radius matches liquid density 0.0334 waters / A^3
    vol = (n_waters + 1) / 0.0334
    r_drop = (3.0 * vol / (4.0 * math.pi)) ** (1.0 / 3.0)
    na_pos = np.array([-2.25, 0.0, 0.0])
    cl_pos = np.array([2.25, 0.0, 0.0])
    # Deterministic Poisson-disk-like lattice inside sphere to keep scaling fast up to N=1024
    spacing = (vol / n_waters) ** (1.0 / 3.0)
    grid_lim = math.ceil(r_drop / spacing) + 2
    pts = []
    for ix in range(-grid_lim, grid_lim + 1):
        for iy in range(-grid_lim, grid_lim + 1):
            for iz in range(-grid_lim, grid_lim + 1):
                p = np.array([ix, iy, iz], dtype=np.float64) * spacing + rng.uniform(-0.12 * spacing, 0.12 * spacing, 3)
                if np.linalg.norm(p - na_pos) > 2.4 and np.linalg.norm(p - cl_pos) > 2.4:
                    pts.append((float(np.linalg.norm(p)), p))
    pts.sort(key=lambda t: t[0])
    centers = [p for _, p in pts[:n_waters]]

    pos_list: list[np.ndarray] = [na_pos, cl_pos]
    q_list = [1.0, -1.0]
    m_list = [22.98977, 35.453]
    groups: list[np.ndarray] = [np.array([0, 1], dtype=np.int64)]
    ions = [0, 1]
    water_o: list[int] = []
    water_h: list[int] = []
    idx = 2
    for c in centers:
        mol = _place_tip3p(c, rng)
        for k in range(3):
            pos_list.append(mol[k])
        q_list.extend([TIP3P_QO, TIP3P_QH, TIP3P_QH])
        m_list.extend([TIP3P_MO, TIP3P_MH, TIP3P_MH])
        groups.append(np.array([idx, idx + 1, idx + 2], dtype=np.int64))
        water_o.append(idx)
        water_h.extend([idx + 1, idx + 2])
        idx += 3

    return {
        "positions": np.array(pos_list, dtype=np.float64),
        "charges": np.array(q_list, dtype=np.float64),
        "masses": np.array(m_list, dtype=np.float64),
        "box": None,
        "periodic": False,
        "groups": groups,
        "slices": {
            "ion": np.array(ions, dtype=np.int64),
            "solute": np.array(ions, dtype=np.int64),
            "water_O": np.array(water_o, dtype=np.int64),
            "water_H": np.array(water_h, dtype=np.int64),
        },
    }


# ---------------------------------------------------------------------------
# Exact Far-Field Operators (Free-Space & Periodic Reciprocal)
# ---------------------------------------------------------------------------
def compute_freespace_far_field(
    pos: np.ndarray,
    charges: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return exact K_far (N,N), |f_far| scalar (N,N), F_pair (N,N,3) on i from j, and F_exact (N,3)."""
    from scipy.special import erf

    dr = pos[:, None, :] - pos[None, :, :]  # r_i - r_j
    r2 = np.sum(dr**2, axis=2)
    np.fill_diagonal(r2, 1.0)
    r = np.sqrt(r2)
    erf_ar = erf(alpha * r)
    K = erf_ar / r
    f_scalar = (erf_ar / r2 - (2.0 * alpha / math.sqrt(math.pi)) * np.exp(-alpha * alpha * r2) / r) / r
    # Notice -grad_i (1/r erf(a r)) = f_scalar * dr_vec (vector pointing from j to i, magnitude |f_far(r)|)
    f_mag = f_scalar * r  # = d/dr (-erf(ar)/r) > 0
    np.fill_diagonal(K, 2.0 * alpha / math.sqrt(math.pi))
    np.fill_diagonal(f_scalar, 0.0)
    np.fill_diagonal(f_mag, 0.0)
    qi_qj = charges[:, None] * charges[None, :]
    F_pair = COULOMB_CONSTANT * qi_qj[:, :, None] * f_scalar[:, :, None] * dr
    for d in range(3):
        np.fill_diagonal(F_pair[:, :, d], 0.0)
    F_exact = np.sum(F_pair, axis=1)
    return K, f_mag, F_pair, F_exact


def _recip_wavevectors(box_l: float, alpha: float, k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Return all nonzero wavevectors k (M, 3) and scalar weights 4*pi/V * exp(-k^2/4a^2) / k^2."""
    ns = np.arange(-k_max, k_max + 1, dtype=np.int64)
    gx, gy, gz = np.meshgrid(ns, ns, ns, indexing="ij")
    n_grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    nz = np.any(n_grid != 0, axis=1)
    n_grid = n_grid[nz]
    k_vecs = (2.0 * math.pi / box_l) * n_grid
    k2 = np.sum(k_vecs**2, axis=1)
    vol = box_l**3
    w_k = (4.0 * math.pi / vol) * np.exp(-k2 / (4.0 * alpha * alpha)) / k2
    return k_vecs, w_k


def compute_periodic_recip_far_field(
    pos: np.ndarray,
    charges: np.ndarray,
    box_l: float,
    alpha: float,
    k_max: int = K_MAX_RECIP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact periodic G_recip(r_i - r_j), |F_pair|, F_pair (N,N,3), and F_exact (N,3)."""
    k_vecs, w_k = _recip_wavevectors(box_l, alpha, k_max)
    # Use half-space symmetry (k, -k) or vectorized trig via structure factors for forces and pairs
    # First get exact F_exact in O(N*M) via S(k) = sum_j q_j e^{-i k.r_j}
    kr_pos = pos @ k_vecs.T  # (N, M)
    cos_kr = np.cos(kr_pos)
    sin_kr = np.sin(kr_pos)
    sum_cos = charges @ cos_kr  # (M,)
    sum_sin = charges @ sin_kr  # (M,)
    # Exact force from E_recip = 0.5 * C * sum_k w_k (|S(k)|^2):
    # F_i = C * q_i * sum_k w_k * k * (sin(k.r_i)*sum_cos - cos(k.r_i)*sum_sin)
    phase_force = sin_kr * sum_cos[None, :] - cos_kr * sum_sin[None, :]  # (N, M)
    F_exact = COULOMB_CONSTANT * charges[:, None] * ((phase_force * w_k[None, :]) @ k_vecs)

    # Pairwise G_recip(r_ij) and F_pair(r_ij) for N <= 256 (fast chunked trig)
    n = pos.shape[0]
    G = np.zeros((n, n), dtype=np.float64)
    F_unit = np.zeros((n, n, 3), dtype=np.float64)
    kw_k = k_vecs * w_k[:, None]  # (M, 3)
    # Exploit Hermitian k/-k pairs: restrict to k[:,0]>0 or (k[:,0]==0 & k[:,1]>0) or (k0==0 & k1==0 & k2>0)
    pos_half = (
        (k_vecs[:, 0] > 1e-12)
        | ((np.abs(k_vecs[:, 0]) < 1e-12) & (k_vecs[:, 1] > 1e-12))
        | ((np.abs(k_vecs[:, 0]) < 1e-12) & (np.abs(k_vecs[:, 1]) < 1e-12) & (k_vecs[:, 2] > 1e-12))
    )
    k_h = k_vecs[pos_half]
    w_h = 2.0 * w_k[pos_half]
    kw_h = 2.0 * kw_k[pos_half]
    chunk = 64
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        dr = pos[i0:i1, None, :] - pos[None, :, :]  # (c, N, 3)
        theta = np.einsum("cna,ma->cnm", dr, k_h)  # (c, N, M/2)
        G[i0:i1] = np.cos(theta) @ w_h
        F_unit[i0:i1] = np.sin(theta) @ kw_h
    for d in range(3):
        np.fill_diagonal(F_unit[:, :, d], 0.0)
    np.fill_diagonal(G, float(np.sum(w_k)))
    qi_qj = charges[:, None] * charges[None, :]
    F_pair = COULOMB_CONSTANT * qi_qj[:, :, None] * F_unit
    f_mag = np.linalg.norm(F_unit, axis=2)  # unit-charge force magnitude
    # Finite-difference & sum verification inside 1e-10
    F_sum = np.sum(F_pair, axis=1)
    if not np.allclose(F_exact, F_sum, atol=1e-7):
        raise ValueError(f"Recip sum mismatch: {np.max(np.abs(F_exact - F_sum))}")
    return G, f_mag, F_pair, F_exact, k_vecs, w_k


def rbe_exact_cov(
    pos: np.ndarray,
    charges: np.ndarray,
    k_vecs: np.ndarray,
    w_k: np.ndarray,
    p_modes: int,
) -> np.ndarray:
    """Exact analytical 3x3 force-noise covariance for RBE with P i.i.d. modes."""
    S = float(np.sum(w_k))
    qk = w_k / S  # (M,)
    kr = pos @ k_vecs.T  # (N, M)
    sin_kr = np.sin(kr)
    cos_kr = np.cos(kr)
    sum_cos = charges @ cos_kr
    sum_sin = charges @ sin_kr
    # Force estimator for single mode k: F_i^{(k)} = C * q_i * S * (sin(k.r_i) sum_cos - cos(k.r_i) sum_sin) * k
    scalar_k = COULOMB_CONSTANT * S * charges[:, None] * (sin_kr * sum_cos[None, :] - cos_kr * sum_sin[None, :])
    # Mean E[F_i^{(k)}] = F_exact
    mean_f = np.einsum("m,nm,ma->na", qk, scalar_k, k_vecs, optimize=True)
    # Second moment E[F_i^{(k)} (F_i^{(k)})^T] = sum_m q_m * scalar_{nm}^2 * (k_m k_m^T)
    second = np.einsum("m,nm,ma,mb->nab", qk, scalar_k**2, k_vecs, k_vecs, optimize=True)
    cov_1 = second - mean_f[:, :, None] * mean_f[:, None, :]
    return cov_1 / float(p_modes)


# ---------------------------------------------------------------------------
# Deterministic O(Nk) Baselines (DSF for S1/S2; Prolix EFA for S3)
# ---------------------------------------------------------------------------
def dsf_periodic_cutoff(
    pos: np.ndarray,
    charges: np.ndarray,
    box_l: float,
    alpha: float,
    r_cut: float,
    F_exact_recip: np.ndarray,
) -> dict[str, Any]:
    """Compare Fennell-Gezelter Damped Shifted-Force total electrostatics against exact Ewald."""
    from scipy.special import erfc

    n = pos.shape[0]
    dr = pos[:, None, :] - pos[None, :, :]
    dr -= box_l * np.round(dr / box_l)
    r2 = np.sum(dr**2, axis=2)
    np.fill_diagonal(r2, 1.0)
    r = np.sqrt(r2)
    within = (r < r_cut) & (np.arange(n)[:, None] != np.arange(n)[None, :])

    def _f_erfc(rv: np.ndarray, rv2: np.ndarray) -> np.ndarray:
        return erfc(alpha * rv) / rv2 + (2.0 * alpha / math.sqrt(math.pi)) * np.exp(-alpha * alpha * rv2) / rv

    # Exact total = exact direct (alpha=0.34, rc=9.0) + exact recip
    dir_mask = (r < RC) & (np.arange(n)[:, None] != np.arange(n)[None, :])
    qi_qj = charges[:, None] * charges[None, :]
    f_dir_s = np.where(dir_mask, _f_erfc(r, r2) / r, 0.0)
    F_exact_dir = np.sum(COULOMB_CONSTANT * qi_qj[:, :, None] * f_dir_s[:, :, None] * dr, axis=1)
    F_exact_tot = F_exact_dir + F_exact_recip

    f_dsf_rc = float(_f_erfc(np.array(r_cut), np.array(r_cut**2)))
    f_dsf_s = np.where(within, (_f_erfc(r, r2) - f_dsf_rc) / r, 0.0)
    F_dsf = np.sum(COULOMB_CONSTANT * qi_qj[:, :, None] * f_dsf_s[:, :, None] * dr, axis=1)
    diff = F_dsf - F_exact_tot
    rel_rms = float(
        np.sqrt(np.mean(np.sum(diff**2, axis=1)) / max(float(np.mean(np.sum(F_exact_tot**2, axis=1))), 1e-30))
    )
    avg_nbrs = float(np.mean(np.sum(within, axis=1)))
    return {"rel_rms_total_force_err": rel_rms, "avg_neighbors": avg_nbrs, "r_cut_A": r_cut}


def evaluate_det_efa_s3(pos: np.ndarray, charges: np.ndarray, F_exact: np.ndarray) -> dict[str, Any]:
    """Evaluate Prolix's deterministic EFA-Lebedev kernel on non-periodic S3 droplet."""
    import jax.numpy as jnp

    from prolix.physics.efa_coulomb import efa_erf_features, efa_lebedev_params

    params = efa_lebedev_params(ALPHA)
    phi = np.asarray(efa_erf_features(jnp.asarray(pos, dtype=jnp.float64), params), dtype=np.float64)
    # Exact kernel matrix from EFA features K_efa = phi @ phi.T and exact analytic gradient wrt r_i:
    # Actually get exact K_efa matrix & gradient via finite difference or exact derivative of cos/sin features
    K_efa = phi @ phi.T
    min_k = float(np.min(K_efa))
    neg_frac = float(np.mean(K_efa < 0.0))

    # Exact EFA force: -d/dr_i (0.5 * C * sum_{j!=i} q_i q_j phi_i . phi_j)
    omegas = np.asarray(params.omegas, dtype=np.float64)
    weights = np.asarray(params.weights, dtype=np.float64)
    nodes = np.asarray(params.nodes, dtype=np.float64)  # (G, 3)
    lam = np.asarray(params.quad_weights, dtype=np.float64)
    amp = np.sqrt(weights[None, :] * lam[:, None])  # (G, K)
    proj = (pos @ nodes.T)[:, :, None] * omegas[None, None, :]  # (N, G, K)
    cos_p = np.cos(proj) * amp[None, :, :]
    sin_p = np.sin(proj) * amp[None, :, :]
    sum_qc = np.einsum("n,ngk->gk", charges, cos_p)
    sum_qs = np.einsum("n,ngk->gk", charges, sin_p)
    # E = C/2 * sum_{g,k} ( (sum_i q_i cos_i)^2 + (sum_i q_i sin_i)^2 - sum_i q_i^2 (cos_i^2 + sin_i^2) )
    # Note cos_i^2 + sin_i^2 = amp^2 is constant w.r.t. r_i!
    # dE/d(proj_ngk) = C * q_n * (-sin_p * sum_qc + cos_p * sum_qs)
    dE_dproj = COULOMB_CONSTANT * charges[:, None, None] * (-sin_p * sum_qc[None, :, :] + cos_p * sum_qs[None, :, :])
    # d(proj_ngk)/dr_na = nodes[g, a] * omegas[k]
    dE_dr = np.einsum("ngk,k,ga->na", dE_dproj, omegas, nodes, optimize=True)
    F_efa = -dE_dr
    diff = F_efa - F_exact
    rel_rms = float(
        np.sqrt(np.mean(np.sum(diff**2, axis=1)) / max(float(np.mean(np.sum(F_exact**2, axis=1))), 1e-30))
    )
    return {
        "rel_rms_far_force_err": rel_rms,
        "min_K_efa": min_k,
        "negative_K_fraction": neg_frac,
        "D_features": int(phi.shape[1]),
    }


# ---------------------------------------------------------------------------
# Spanning Tree Anti-Cancellation Test (F2d via Wilson's algorithm)
# ---------------------------------------------------------------------------
def evaluate_spanning_tree_vs_indep(
    pos: np.ndarray,
    charges: np.ndarray,
    alpha: float,
    n_trees: int = 100,
    seed: int = 777,
) -> dict[str, Any]:
    """Compare Wilson random spanning tree vs independent sampling at matched marginal p_e."""
    rng = np.random.default_rng(seed)
    n = pos.shape[0]
    K, _, F_pair, F_exact = compute_freespace_far_field(pos, charges, alpha)
    W = np.abs(charges[:, None] * charges[None, :]) * K
    np.fill_diagonal(W, 0.0)
    _, R_eff = laplacian_pseudoinverse(W)
    P_marg = W * R_eff
    np.fill_diagonal(P_marg, 0.0)
    # Normalize each row transition probabilities for Wilson's random walk
    deg = np.sum(W, axis=1)
    T_cdf = np.cumsum(W / deg[:, None], axis=1)

    iu, ju = np.triu_indices(n, k=1)
    p_vec = np.maximum(P_marg[iu, ju], 1e-12)
    f_vec = F_pair[iu, ju]

    def _estimate_from_mask(keep_mat: np.ndarray) -> np.ndarray:
        k_vec = keep_mat[iu, ju]
        f_est = np.zeros((n, 3), dtype=np.float64)
        w = (1.0 / p_vec[k_vec])[:, None] * f_vec[k_vec]
        np.add.at(f_est, iu[k_vec], w)
        np.add.at(f_est, ju[k_vec], -w)
        return f_est

    err_tree_sq = []
    err_indep_sq = []
    for _ in range(n_trees):
        # Wilson's algorithm for uniform weighted spanning tree (Pr(e in T) = W_e * R_eff(e))
        in_tree = np.zeros(n, dtype=bool)
        parent = np.full(n, -1, dtype=np.int64)
        root = int(rng.integers(0, n))
        in_tree[root] = True
        for start in range(n):
            if in_tree[start]:
                continue
            u = start
            path_next = {}
            while not in_tree[u]:
                nxt = int(np.searchsorted(T_cdf[u], rng.random()))
                nxt = min(nxt, n - 1)
                path_next[u] = nxt
                u = nxt
            u = start
            while not in_tree[u]:
                in_tree[u] = True
                parent[u] = path_next[u]
                u = parent[u]
        tree_mat = np.zeros((n, n), dtype=bool)
        for u in range(n):
            if parent[u] >= 0:
                tree_mat[u, parent[u]] = True
                tree_mat[parent[u], u] = True
        f_tree = _estimate_from_mask(tree_mat)
        err_tree_sq.append(float(np.mean(np.sum((f_tree - F_exact) ** 2, axis=1))))

        # Matched independent draw
        keep_ind = rng.random(len(iu)) < p_vec
        ind_mat = np.zeros((n, n), dtype=bool)
        ind_mat[iu, ju] = keep_ind
        ind_mat[ju, iu] = keep_ind
        f_ind = _estimate_from_mask(ind_mat)
        err_indep_sq.append(float(np.mean(np.sum((f_ind - F_exact) ** 2, axis=1))))

    v_tree = float(np.mean(err_tree_sq))
    v_indep = float(np.mean(err_indep_sq))
    return {
        "n_atoms": n,
        "n_trees": n_trees,
        "tree_mse": v_tree,
        "indep_matched_mse": v_indep,
        "tree_vs_indep_var_ratio": v_tree / max(v_indep, 1e-30),
    }


# ---------------------------------------------------------------------------
# Controls P1 & N3
# ---------------------------------------------------------------------------
def check_control_p1_dumbbell() -> dict[str, Any]:
    """Synthetic Positive Control P1: 64-node dumbbell graph with bridge weight 0.01."""
    n = 64
    half = 32
    W = np.zeros((n, n), dtype=np.float64)
    W[:half, :half] = 1.0
    W[half:, half:] = 1.0
    np.fill_diagonal(W, 0.0)
    W[half - 1, half] = 0.01
    W[half, half - 1] = 0.01
    _, R_eff = laplacian_pseudoinverse(W)
    deg = np.sum(W, axis=1)
    approx = 1.0 / deg[:, None] + 1.0 / deg[None, :]
    bridge_reff = float(R_eff[half - 1, half])
    bridge_approx = float(approx[half - 1, half])
    bridge_ratio = bridge_reff / bridge_approx
    iu, ju = np.triu_indices(n, k=1)
    foster_sum = float(np.sum(W[iu, ju] * R_eff[iu, ju]))
    foster_err = abs(foster_sum - (n - 1))
    passed = bridge_ratio > 5.0 and foster_err < 1e-8
    return {
        "passed": bool(passed),
        "bridge_R_eff": bridge_reff,
        "bridge_deg_approx": bridge_approx,
        "bridge_ratio": float(bridge_ratio),
        "foster_sum": foster_sum,
        "foster_abs_err": float(foster_err),
    }


def check_control_n3_halfbatch(seed: int = 1234) -> dict[str, Any]:
    """Synthetic Control N3: verify 1/12 ||F^(1) - F^(2)||^2 recovers isotropic per-axis var."""
    rng = np.random.default_rng(seed)
    sigma0 = 2.5
    sigma0_sq = sigma0**2
    sigma_half = math.sqrt(2.0) * sigma0
    n_atoms = 64
    n_draws = 4000
    f1 = rng.normal(0.0, sigma_half, size=(n_draws, n_atoms, 3))
    f2 = rng.normal(0.0, sigma_half, size=(n_draws, n_atoms, 3))
    diff_sq = np.sum((f1 - f2) ** 2, axis=2)  # sum over 3 axes
    est_1_12 = float(np.mean(diff_sq / 12.0))
    est_naive_1_2 = float(np.mean(diff_sq / 2.0))
    rel_err = abs(est_1_12 - sigma0_sq) / sigma0_sq
    return {
        "passed": bool(rel_err < 0.02),
        "true_per_axis_var": sigma0_sq,
        "est_corrected_1_12": est_1_12,
        "est_naive_v0_1_2": est_naive_1_2,
        "naive_bias_factor": est_naive_1_2 / sigma0_sq,
        "rel_err": float(rel_err),
    }


# ---------------------------------------------------------------------------
# Per-System Stage 0A Evaluation
# ---------------------------------------------------------------------------
def evaluate_system(
    sys_name: str,
    sys_data: dict[str, Any],
    k_list: tuple[int, ...] = K_GRID,
    run_mc: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate all Stage 0A sparsifiers & baselines on one system."""
    rng = np.random.default_rng(seed)
    pos = sys_data["positions"]
    charges = sys_data["charges"]
    masses = sys_data["masses"]
    groups = sys_data["groups"]
    slices = sys_data["slices"]
    periodic = bool(sys_data["periodic"])
    n = pos.shape[0]
    abs_q = np.abs(charges)
    solute_idx = slices.get("solute", np.array([], dtype=np.int64))

    if periodic:
        box_l = float(sys_data["box"])
        G_raw, f_mag_unit, F_pair, F_exact, k_vecs, w_k = compute_periodic_recip_far_field(
            pos, charges, box_l, ALPHA, K_MAX_RECIP
        )
        neg_g_frac = float(np.mean(G_raw[np.triu_indices(n, 1)] < 0.0))
        # Shift G_recip positive for MTT graph testing (measuring whether shift collapses R_eff!)
        K_pos = G_raw - float(np.min(G_raw)) + 1e-4
    else:
        K_pos, f_mag_unit, F_pair, F_exact = compute_freespace_far_field(pos, charges, ALPHA)
        neg_g_frac = float(np.mean(K_pos[np.triu_indices(n, 1)] < 0.0))
        k_vecs = w_k = None

    iu, ju = np.triu_indices(n, k=1)

    # ---- Compute MTT weights and R_eff collapse metrics (G0.1) ----
    W_5a = np.maximum(K_pos, 0.0).copy()
    np.fill_diagonal(W_5a, 0.0)
    _, R_5a = laplacian_pseudoinverse(W_5a)
    deg_5a = np.sum(W_5a, axis=1)
    approx_5a = 1.0 / np.maximum(deg_5a[:, None], 1e-30) + 1.0 / np.maximum(deg_5a[None, :], 1e-30)
    collapse_5a = np.abs(R_5a[iu, ju] / approx_5a[iu, ju] - 1.0)
    raw_5a = W_5a * R_5a

    W_5b = (abs_q[:, None] * abs_q[None, :]) * W_5a
    np.fill_diagonal(W_5b, 0.0)
    _, R_5b = laplacian_pseudoinverse(W_5b)
    deg_5b = np.sum(W_5b, axis=1)
    approx_5b = 1.0 / np.maximum(deg_5b[:, None], 1e-30) + 1.0 / np.maximum(deg_5b[None, :], 1e-30)
    collapse_5b = np.abs(R_5b[iu, ju] / approx_5b[iu, ju] - 1.0)
    raw_5b = W_5b * R_5b

    # Measure F1 budget-theft ratio on near-neutral solute vs charged atoms if both exist
    budget_theft_ratio = 1.0
    if "near_neutral_solute" in slices and len(slices["near_neutral_solute"]) > 0 and "charged_solute" in slices:
        ns_idx = slices["near_neutral_solute"]
        cs_idx = slices["charged_solute"]
        # Expected degree in normalized k=32 sampling vs expected force-optimal sampling
        P5b_32 = normalize_probs_budget(raw_5b, 0.5 * n * 32)
        f_pair_norm = np.linalg.norm(F_pair, axis=2)
        raw_ney_f = f_pair_norm.copy()
        np.fill_diagonal(raw_ney_f, 0.0)
        Pney_32 = normalize_probs_budget(raw_ney_f, 0.5 * n * 32)
        deg_5b_neutral = float(np.mean(np.sum(P5b_32[ns_idx], axis=1)))
        deg_ney_neutral = float(np.mean(np.sum(Pney_32[ns_idx], axis=1)))
        deg_5b_charged = float(np.mean(np.sum(P5b_32[cs_idx], axis=1)))
        deg_ney_charged = float(np.mean(np.sum(Pney_32[cs_idx], axis=1)))
        budget_theft_ratio = (deg_5b_neutral / max(deg_ney_neutral, 1e-12)) / max(
            deg_5b_charged / max(deg_ney_charged, 1e-12), 1e-12
        )

    # ---- F2: Naive force-magnitude & heating-optimal Neyman raw weights ----
    f_pair_norm = np.linalg.norm(F_pair, axis=2)
    raw_ney_f = f_pair_norm.copy()
    np.fill_diagonal(raw_ney_f, 0.0)
    inv_m = 1.0 / masses
    raw_ney_h = np.sqrt(inv_m[:, None] + inv_m[None, :]) * f_pair_norm
    np.fill_diagonal(raw_ney_h, 0.0)
    raw_unif = np.ones((n, n), dtype=np.float64)
    np.fill_diagonal(raw_unif, 0.0)

    # ---- Group-level matrices (5c neutral-group MTT, group Neyman, Control-Variate) ----
    g_cnt = len(groups)
    Wg_5c = np.zeros((g_cnt, g_cnt), dtype=np.float64)
    raw_g_ney_h = np.zeros((g_cnt, g_cnt), dtype=np.float64)
    dist_g = np.zeros((g_cnt, g_cnt), dtype=np.float64)
    g_centers = np.array([np.mean(pos[g], axis=0) for g in groups], dtype=np.float64)
    for A in range(g_cnt):
        ia = groups[A]
        for B in range(A + 1, g_cnt):
            ib = groups[B]
            # Coupling Frobenius / scalar energy scale
            d_vec = g_centers[A] - g_centers[B]
            if periodic:
                d_vec = d_vec - box_l * np.round(d_vec / box_l)
            dist_g[A, B] = dist_g[B, A] = float(np.linalg.norm(d_vec))
            # Force vector on atoms in A from B and B from A
            F_aB = np.sum(F_pair[np.ix_(ia, ib)], axis=1)
            F_bA = np.sum(F_pair[np.ix_(ib, ia)], axis=1)
            heat_term = float(np.sum(inv_m[ia] * np.sum(F_aB**2, axis=1)) + np.sum(inv_m[ib] * np.sum(F_bA**2, axis=1)))
            raw_g_ney_h[A, B] = raw_g_ney_h[B, A] = math.sqrt(max(heat_term, 0.0))
            Wg_5c[A, B] = Wg_5c[B, A] = float(np.sqrt(np.mean(K_pos[np.ix_(ia, ib)] ** 2))) * math.sqrt(
                float(np.sum(abs_q[ia] ** 2) * np.sum(abs_q[ib] ** 2))
            )

    _, Rg_5c = laplacian_pseudoinverse(Wg_5c)
    raw_g_5c = Wg_5c * Rg_5c
    np.fill_diagonal(raw_g_5c, 0.0)
    iu_g, ju_g = np.triu_indices(g_cnt, k=1)
    deg_g5c = np.sum(Wg_5c, axis=1)
    approx_g5c = 1.0 / np.maximum(deg_g5c[:, None], 1e-30) + 1.0 / np.maximum(deg_g5c[None, :], 1e-30)
    collapse_5c = np.abs(Rg_5c[iu_g, ju_g] / approx_g5c[iu_g, ju_g] - 1.0)

    # Diagonal cancellation amplification metric |U_diag| / |U_far|
    abs_q_sq = charges**2
    if not periodic:
        # Energy scale U_far = 0.5 * C * q^T K q, D_diag_energy = 0.5 * C * sum_i d_i q_i^2
        u_far = 0.5 * COULOMB_CONSTANT * float(charges @ K_pos @ charges)
        u_diag = 0.5 * COULOMB_CONSTANT * float(np.sum(np.sum(K_pos, axis=1) * abs_q_sq))
        diag_amp = abs(u_diag) / max(abs(u_far), 1e-30)
    else:
        u_far = 0.5 * COULOMB_CONSTANT * float(charges @ G_raw @ charges)
        u_diag = 0.5 * COULOMB_CONSTANT * float(np.sum(np.sum(K_pos, axis=1) * abs_q_sq))
        diag_amp = abs(u_diag) / max(abs(u_far), 1e-30)

    results_by_k: dict[str, list[dict[str, Any]]] = {}
    for k in k_list:
        expected_edges = 0.5 * n * float(k)
        rows: list[dict[str, Any]] = []
        atom_samplers = [
            ("uniform_atom", raw_unif),
            ("mtt_5a_unweighted", raw_5a),
            ("mtt_5b_charge_weighted", raw_5b),
            ("neyman_atom_force", raw_ney_f),
            ("neyman_atom_heat", raw_ney_h),
        ]
        for mname, raw_w in atom_samplers:
            P = normalize_probs_budget(raw_w, expected_edges)
            Sig = exact_atom_sampling_cov(F_pair, P)
            mc_a = mc_s = mc_m = None
            if run_mc and k in (16, 64):
                mc_a, mc_s, mc_m = monte_carlo_atom_errors(rng, F_pair, P, F_exact, solute_idx, n_draws=40)
            rows.append(summarize_sampler(mname, F_exact, Sig, masses, slices, mc_rms_rel=mc_a, mc_solute_rms_rel=mc_s, mc_solute_max=mc_m))

        # Neutral-group MTT (5c) and Neutral-group Neyman heating-optimal
        for gname, raw_gw in [("mtt_5c_neutral_group", raw_g_5c), ("neyman_neutral_group_heat", raw_g_ney_h)]:
            Pg = normalize_group_probs_budget(raw_gw, groups, expected_edges)
            Sig_g = exact_group_sampling_cov(F_pair, groups, Pg, n)
            rows.append(summarize_sampler(gname, F_exact, Sig_g, masses, slices))

        # Control-variate Group Neyman: exact deterministic for nearest half-budget, Neyman for remaining half
        pair_costs = np.array([[len(groups[a]) * len(groups[b]) for b in range(g_cnt)] for a in range(g_cnt)], dtype=np.float64)
        all_gpairs = sorted(
            [(float(dist_g[a, b]), int(a), int(b)) for a in range(g_cnt) for b in range(a + 1, g_cnt)],
            key=lambda x: x[0],
        )
        det_pairs: list[tuple[int, int]] = []
        det_budget = 0.5 * expected_edges
        used_cost = 0.0
        for _, a, b in all_gpairs:
            c_ab = pair_costs[a, b]
            if used_cost + c_ab <= det_budget:
                det_pairs.append((a, b))
                used_cost += c_ab
            else:
                break
        rem_raw_g = raw_g_ney_h.copy()
        for a, b in det_pairs:
            rem_raw_g[a, b] = rem_raw_g[b, a] = 0.0
        rem_groups_budget = max(expected_edges - used_cost, 0.0)
        rem_cost_sum = float(np.sum(pair_costs[iu_g, ju_g][rem_raw_g[iu_g, ju_g] > 0.0]))
        if rem_cost_sum > 0.0:
            Pg_rem = normalize_group_probs_budget(rem_raw_g, groups, rem_groups_budget)
        else:
            Pg_rem = np.zeros_like(rem_raw_g)
        for a, b in det_pairs:
            Pg_rem[a, b] = Pg_rem[b, a] = 1.0
        Sig_cv = exact_group_sampling_cov(F_pair, groups, Pg_rem, n)
        rows.append(summarize_sampler("control_variate_group_neyman", F_exact, Sig_cv, masses, slices))

        # RBE periodic baseline on S1/S2
        if periodic and k_vecs is not None and w_k is not None:
            Sig_rbe = rbe_exact_cov(pos, charges, k_vecs, w_k, p_modes=k)
            rows.append(summarize_sampler("rbe_periodic", F_exact, Sig_rbe, masses, slices))

        results_by_k[str(k)] = rows

    out: dict[str, Any] = {
        "n_atoms": n,
        "n_groups": g_cnt,
        "periodic": periodic,
        "negative_G_recip_fraction": neg_g_frac,
        "diag_cancellation_amp": float(diag_amp),
        "collapse": {
            "mtt_5a_p50": float(np.median(collapse_5a)),
            "mtt_5a_p90": float(np.percentile(collapse_5a, 90)),
            "mtt_5b_p50": float(np.median(collapse_5b)),
            "mtt_5b_p90": float(np.percentile(collapse_5b, 90)),
            "mtt_5c_group_p50": float(np.median(collapse_5c)),
            "mtt_5c_group_p90": float(np.percentile(collapse_5c, 90)),
            "mtt_5b_budget_theft_ratio": float(budget_theft_ratio),
        },
        "by_k": results_by_k,
    }
    if periodic:
        out["det_dsf"] = [
            dsf_periodic_cutoff(pos, charges, float(sys_data["box"]), ALPHA, r_c, F_exact)
            for r_c in (4.5, 6.0, 7.5, 9.0)
        ]
    elif sys_name == "S3_droplet_helix":
        out["det_efa"] = evaluate_det_efa_s3(pos, charges, F_exact)
    return out


# ---------------------------------------------------------------------------
# N-Scaling Regression (G0.4)
# ---------------------------------------------------------------------------
def run_scaling_ladder(n_list: tuple[int, ...] = (128, 256, 512, 1024), k: int = 64) -> dict[str, Any]:
    """Measure max_i dT_i ~ N^beta at fixed k=64 across non-periodic TIP3P+NaCl droplets."""
    records = []
    for n_target in n_list:
        sdata = build_nacl_water_droplet(n_target, seed=500 + n_target)
        res = evaluate_system(f"scale_{n_target}", sdata, k_list=(k,), run_mc=False, seed=600 + n_target)
        rows = {r["method"]: r["max_dT_lmax_K"] for r in res["by_k"][str(k)]}
        records.append({"n_atoms": int(sdata["positions"].shape[0]), "methods": rows})
    ns = np.array([r["n_atoms"] for r in records], dtype=np.float64)
    log_n = np.log(ns)
    slopes: dict[str, float] = {}
    for mname in records[0]["methods"]:
        vals = np.array([max(r["methods"][mname], 1e-12) for r in records], dtype=np.float64)
        slope = float(np.polyfit(log_n, np.log(vals), 1)[0])
        slopes[mname] = slope
    return {"k": k, "records": records, "beta_slopes": slopes}


# ---------------------------------------------------------------------------
# Main Driver & Gate Evaluation
# ---------------------------------------------------------------------------
def _find_method(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    for r in rows:
        if r["method"] == name:
            return r
    raise KeyError(name)


def run_stage0a() -> dict[str, Any]:
    """Run all Stage 0A controls, systems, baselines, and evaluate G0.1-G0.5 gates."""
    p1 = check_control_p1_dumbbell()
    n3 = check_control_n3_halfbatch()

    s1 = evaluate_system("S1_periodic_tip3p", build_periodic_tip3p(64, with_nacl=False, seed=101))
    s2 = evaluate_system("S2_periodic_tip3p_nacl", build_periodic_tip3p(72, with_nacl=True, seed=202))
    s3 = evaluate_system("S3_droplet_helix", build_droplet_helix(112, seed=303))

    mini_drop = build_nacl_water_droplet(96, seed=707)
    f2d = evaluate_spanning_tree_vs_indep(mini_drop["positions"], mini_drop["charges"], ALPHA, n_trees=100, seed=777)

    scaling = run_scaling_ladder((128, 256, 512, 1024), k=64)

    # Extract gate summary metrics
    s3_k64 = s3["by_k"]["64"]
    s2_k64 = s2["by_k"]["64"]
    r_mtt5b_s3 = _find_method(s3_k64, "mtt_5b_charge_weighted")
    r_neyh_s3 = _find_method(s3_k64, "neyman_atom_heat")
    r_mtt5c_s3 = _find_method(s3_k64, "mtt_5c_neutral_group")
    r_gney_s3 = _find_method(s3_k64, "neyman_neutral_group_heat")
    r_cv_s3 = _find_method(s3_k64, "control_variate_group_neyman")
    r_rbe_s2 = _find_method(s2_k64, "rbe_periodic")

    g01_mtt5a_col = float(s3["collapse"]["mtt_5a_p90"])
    g01_mtt5b_col = float(s3["collapse"]["mtt_5b_p90"])
    g01_theft = float(s3["collapse"]["mtt_5b_budget_theft_ratio"])

    g02_mtt5b_ratio = r_mtt5b_s3["max_dT_lmax_K"] / max(r_neyh_s3["max_dT_lmax_K"], 1e-12)
    g02_mtt5c_ratio = r_mtt5c_s3["max_dT_lmax_K"] / max(r_gney_s3["max_dT_lmax_K"], 1e-12)

    g03_atom_dt = float(max(r_neyh_s3["max_dT_lmax_K"], _find_method(s2_k64, "neyman_atom_heat")["max_dT_lmax_K"]))
    g03_group_dt = float(
        max(r_gney_s3["max_dT_lmax_K"], _find_method(s2_k64, "neyman_neutral_group_heat")["max_dT_lmax_K"])
    )
    g03_cv_dt = float(
        max(r_cv_s3["max_dT_lmax_K"], _find_method(s2_k64, "control_variate_group_neyman")["max_dT_lmax_K"])
    )
    g03_rbe_dt = float(r_rbe_s2["max_dT_lmax_K"])

    slopes = scaling["beta_slopes"]
    g04_atom_beta = float(slopes["neyman_atom_heat"])
    g04_group_beta = float(slopes["neyman_neutral_group_heat"])
    g04_cv_beta = float(slopes["control_variate_group_neyman"])

    # Determine whether any MTT variant clears G0.1 (p90 >= 0.15), G0.2 (<= 0.80), G0.3 (<= 150 K), G0.4 (<= 0.25)
    def _mtt_passes(col_p90: float, beat_ratio: float, max_dt: float, beta: float) -> bool:
        return (col_p90 >= 0.15) and (beat_ratio <= 0.80) and (max_dt <= 150.0) and (beta <= 0.25)

    mtt5b_pass = _mtt_passes(g01_mtt5b_col, g02_mtt5b_ratio, float(r_mtt5b_s3["max_dT_lmax_K"]), float(slopes["mtt_5b_charge_weighted"]))
    mtt5c_pass = _mtt_passes(
        float(s3["collapse"]["mtt_5c_group_p90"]),
        g02_mtt5c_ratio,
        float(r_mtt5c_s3["max_dT_lmax_K"]),
        float(slopes["mtt_5c_neutral_group"]),
    )
    any_mtt_passed = bool(mtt5b_pass or mtt5c_pass)

    # Determine which non-MTT sparse methods clear G0.3 (<= 150 K) and G0.4 (beta <= 0.25 on S3)
    survivors = []
    if g03_group_dt <= 150.0 and g04_group_beta <= 0.25:
        survivors.append(("neyman_neutral_group_heat", g03_group_dt))
    if g03_cv_dt <= 150.0 and g04_cv_beta <= 0.25:
        survivors.append(("control_variate_group_neyman", g03_cv_dt))
    if g03_rbe_dt <= 150.0:
        survivors.append(("rbe_periodic", g03_rbe_dt))
    survivors.sort(key=lambda x: x[1])
    best_survivor = survivors[0][0] if survivors else "none"
    any_sparse_survivor = len(survivors) > 0

    return {
        # Flat schema keys required by scripts/experiments/mtt_sparse_electrostatics_stage0a.bth.toml
        "p1_control_passed": bool(p1["passed"]),
        "p1_bridge_ratio": float(p1["bridge_ratio"]),
        "n3_control_passed": bool(n3["passed"]),
        "n3_rel_err": float(n3["rel_err"]),
        "g01_mtt5a_s3_collapse_p90": g01_mtt5a_col,
        "g01_mtt5b_s3_collapse_p90": g01_mtt5b_col,
        "g01_mtt5b_budget_theft_ratio": g01_theft,
        "g02_mtt5b_vs_neyman_heat_ratio": float(g02_mtt5b_ratio),
        "g02_mtt5c_vs_group_neyman_heat_ratio": float(g02_mtt5c_ratio),
        "g03_atom_neyman_max_dT_K": g03_atom_dt,
        "g03_group_neyman_max_dT_K": g03_group_dt,
        "g03_cv_group_neyman_max_dT_K": g03_cv_dt,
        "g03_rbe_s2_max_dT_K": g03_rbe_dt,
        "g04_atom_neyman_beta": g04_atom_beta,
        "g04_group_neyman_beta": g04_group_beta,
        "g04_cv_group_neyman_beta": g04_cv_beta,
        "f2d_tree_vs_indep_var_ratio": float(f2d["tree_vs_indep_var_ratio"]),
        "f6_efa_s3_min_kernel": float(s3["det_efa"]["min_K_efa"]),
        "any_mtt_passed_stage0a": any_mtt_passed,
        "any_sparse_survivor_for_stage1": bool(any_sparse_survivor),
        "best_survivor_name": best_survivor,
        # Full nested report
        "controls": {"P1_dumbbell": p1, "N3_halfbatch": n3, "F2d_spanning_tree": f2d},
        "systems": {"S1": s1, "S2": s2, "S3": s3},
        "scaling": scaling,
    }


def _print_summary(res: dict[str, Any]) -> None:
    print("=== Stage 0A MTT / Sparse Electrostatics Falsification Summary ===", flush=True)
    print(f"  Control P1 dumbbell: passed={res['p1_control_passed']} bridge_ratio={res['p1_bridge_ratio']:.2f}x", flush=True)
    print(f"  Control N3 halfbatch: passed={res['n3_control_passed']} rel_err={res['n3_rel_err']:.4f}", flush=True)
    print(f"  F2d spanning tree vs indep MSE ratio: {res['f2d_tree_vs_indep_var_ratio']:.3f}x", flush=True)
    print(f"  F6 EFA-Lebedev S3 min(K_efa): {res['f6_efa_s3_min_kernel']:.5f}", flush=True)
    print(f"  G0.1 S3 p90 collapse: MTT-5a={res['g01_mtt5a_s3_collapse_p90']:.4f}, MTT-5b={res['g01_mtt5b_s3_collapse_p90']:.4f}", flush=True)
    print(f"  F1 MTT-5b neutral/charged theft ratio: {res['g01_mtt5b_budget_theft_ratio']:.2f}x", flush=True)
    print(f"  G0.2 MTT-5b / Atom Neyman dT ratio: {res['g02_mtt5b_vs_neyman_heat_ratio']:.3f}x", flush=True)
    print(f"  G0.2 MTT-5c / Group Neyman dT ratio: {res['g02_mtt5c_vs_group_neyman_heat_ratio']:.3f}x", flush=True)
    print(
        f"  G0.3 max dT (k=64, dt=2fs, gamma=1/ps): atom_neyman={res['g03_atom_neyman_max_dT_K']:.1f} K, "
        f"group_neyman={res['g03_group_neyman_max_dT_K']:.1f} K, "
        f"cv_group={res['g03_cv_group_neyman_max_dT_K']:.1f} K, rbe_s2={res['g03_rbe_s2_max_dT_K']:.1f} K",
        flush=True,
    )
    print(
        f"  G0.4 scaling slope beta: atom={res['g04_atom_neyman_beta']:.3f}, "
        f"group={res['g04_group_neyman_beta']:.3f}, cv_group={res['g04_cv_group_neyman_beta']:.3f}",
        flush=True,
    )
    print(
        f"  Verdict: any_mtt_passed={res['any_mtt_passed_stage0a']}, "
        f"any_sparse_survivor={res['any_sparse_survivor_for_stage1']}, best_survivor={res['best_survivor_name']}",
        flush=True,
    )


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = run_stage0a()
    _print_summary(res)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
