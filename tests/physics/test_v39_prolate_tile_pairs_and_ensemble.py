"""Tests for Prolate P=1 direct-space tile-pairs, EnsemblePlan wiring, and StableHLO export."""

from __future__ import annotations

import math
import re
from typing import Any, cast

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import openmm
import pytest
from openmm import unit as _omm_unit

from prolix.api.ensemble_plan import (
    EnsemblePlan,
    _compute_morton_npt_vol_constants,
)
from prolix.constants import COULOMB_CONSTANT
from prolix.export import export_context
from prolix.knob_surface import ConstraintControls, KnobSurface, NonbondedControls, PallasControls
from prolix.physics.pallas_tile_pairs import (
    MortonTilePairState,
    build_tile_pair_neighbor_list,
    pallas_morton_tile_pairs_energy,
    pallas_morton_tile_pairs_forces,
    precompute_dedup_excl_edges,
    prepare_fused_bonded_buffers,
)
from prolix.physics.pbc import minimum_image_distance, triclinic_box_from_lengths_angles
from prolix.physics.prolate_splitting import (
    prolate_p1_dc_coeff,
    prolate_p1_influence_function,
    prolate_p1_long_range_value_and_d_dr2,
    prolate_p1_self_energy_coeff,
    prolate_p1_short_range_value_and_d_dr2,
)

unit = cast("Any", _omm_unit)
pytestmark = pytest.mark.fast

FORBIDDEN_STABLEHLO_SUBSTRINGS = (
    "triton",
    "mosaic",
    "pallas",
    "tpu_custom_call",
    "xla.gpu",
    "lapack",
    "cusolver",
    "cublas",
    "cudnn",
)
_CUSTOM_CALL_RE = re.compile(r"stablehlo\.custom_call\s+@([\w.$\-]+)")
_TARGET_NAME_RE = re.compile(r'call_target_name\s*=\s*"([^"]+)"')


def _mic_dr(dr: jnp.ndarray, box: jnp.ndarray, is_triclinic: bool) -> jnp.ndarray:
    if not is_triclinic and box.ndim == 1:
        return dr - box * jnp.floor(dr / box + 0.5)
    c_vec, b_vec, a_vec = box[2], box[1], box[0]
    out = dr - jnp.floor(dr[..., 2:3] / c_vec[2] + 0.5) * c_vec
    out = out - jnp.floor(out[..., 1:2] / b_vec[1] + 0.5) * b_vec
    return out - jnp.floor(out[..., 0:1] / a_vec[0] + 0.5) * a_vec


def _dense_prolate_nonbonded_ref(
    pos: jnp.ndarray,
    charges: jnp.ndarray,
    sigmas: jnp.ndarray,
    epsilons: jnp.ndarray,
    box: jnp.ndarray,
    *,
    cutoff: float,
    excl_full_pairs: set[tuple[int, int]],
    excl_14_pairs: set[tuple[int, int]],
    scale_14_vdw: float,
    scale_14_elec: float,
    include_pme_excl_erf: bool,
    is_triclinic: bool,
) -> jnp.ndarray:
    n = int(pos.shape[0])
    dtype = pos.dtype
    dr = _mic_dr(pos[:, None, :] - pos[None, :, :], box, is_triclinic)
    r2_raw = jnp.sum(dr * dr, axis=-1)
    idx = jnp.arange(n)
    upper = idx[:, None] < idx[None, :]

    full_mat = np.zeros((n, n), dtype=bool)
    for i, j in excl_full_pairs:
        full_mat[i, j] = full_mat[j, i] = True
    p14_mat = np.zeros((n, n), dtype=bool)
    for i, j in excl_14_pairs:
        p14_mat[i, j] = p14_mat[j, i] = True
    full_j = jnp.asarray(full_mat)
    p14_j = jnp.asarray(p14_mat)

    act = upper & (r2_raw < cutoff * cutoff) & (True if include_pme_excl_erf else (~full_j))
    r2 = r2_raw + jnp.asarray(1e-12, dtype=dtype)
    dist = jnp.sqrt(r2)
    inv_r = jnp.asarray(1.0, dtype=dtype) / dist

    w_v = jnp.where(full_j, 0.0, jnp.where(p14_j, scale_14_vdw, 1.0))
    w_e = jnp.where(full_j, 0.0, jnp.where(p14_j, scale_14_elec, 1.0))

    sig_ij = 0.5 * (sigmas[:, None] + sigmas[None, :])
    eps_ij = jnp.sqrt(jnp.maximum(epsilons[:, None] * epsilons[None, :], 0.0))
    has_lj = act & (sig_ij > 0.0) & (eps_ij > 0.0)
    sr = jnp.where(has_lj, sig_ij * inv_r, 0.0)
    sr6 = sr**6
    e_lj = jnp.where(has_lj, w_v * 4.0 * eps_ij * (sr6 * sr6 - sr6), 0.0)

    r2_safe = jnp.where(act, r2_raw, jnp.asarray(cutoff * cutoff, dtype=dtype))
    s1, _ = prolate_p1_short_range_value_and_d_dr2(r2_safe, cutoff)
    l1, _ = prolate_p1_long_range_value_and_d_dr2(r2_safe, cutoff)
    qq = jnp.asarray(COULOMB_CONSTANT, dtype=dtype) * (charges[:, None] * charges[None, :])
    if include_pme_excl_erf:
        e_c = qq * (w_e * inv_r - l1)
    else:
        e_c = qq * w_e * s1

    return jnp.sum(jnp.where(act, e_lj + e_c, 0.0))


def _make_prolate_cluster(
    is_triclinic: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    if is_triclinic:
        box = triclinic_box_from_lengths_angles(
            26.0, 26.0, 26.0, 60.0, 60.0, 60.0, reduce=True, dtype=jnp.float64
        )
        box_mat = np.asarray(box, dtype=np.float64)
    else:
        box = jnp.array([24.0, 24.0, 24.0], dtype=jnp.float64)
        box_mat = np.diag(np.asarray(box, dtype=np.float64))

    center = 0.5 * np.sum(box_mat, axis=0)
    rng = np.random.default_rng(42)
    n = 12
    offsets = rng.uniform(-3.8, 3.8, size=(n, 3))
    # Ensure well-separated pairwise distances (> 1.4 A)
    pts: list[np.ndarray] = []
    for k in range(n):
        cand = center + offsets[k]
        if k == 1 and pts:
            cand = pts[0] + np.array([1.45, 0.15, 0.0])
        elif k == 3 and len(pts) >= 3:
            cand = pts[0] + np.array([3.3, 1.4, 0.9])
        else:
            while any(np.linalg.norm(cand - p) < 2.2 for p in pts):
                cand = center + rng.uniform(-4.5, 4.5, size=(3,))
        pts.append(cand)
    pos = jnp.asarray(np.stack(pts, axis=0), dtype=jnp.float64)
    q = jnp.asarray(np.array([0.7, -0.45, 0.35, -0.55, 0.5, -0.4, 0.25, -0.35, 0.6, -0.5, 0.3, -0.45]), dtype=jnp.float64)
    sig = jnp.asarray(rng.uniform(2.8, 3.4, size=(n,)), dtype=jnp.float64)
    eps = jnp.asarray(rng.uniform(0.08, 0.22, size=(n,)), dtype=jnp.float64)
    excl_idx_np = np.full((n, 2), -1, dtype=np.int32)
    excl_sv_np = np.zeros((n, 2), dtype=np.float64)
    excl_se_np = np.zeros((n, 2), dtype=np.float64)
    excl_idx_np[0, :] = [1, 3]
    excl_sv_np[0, :] = [0.0, 0.5]
    excl_se_np[0, :] = [0.0, 1.0 / 1.2]
    excl_idx_np[1, :] = [0, 2]
    excl_idx_np[2, 0] = 1
    excl_idx_np[3, 0] = 0
    excl_sv_np[3, 0] = 0.5
    excl_se_np[3, 0] = 1.0 / 1.2
    excl_idx = jnp.asarray(excl_idx_np, dtype=jnp.int32)
    excl_sv = jnp.asarray(excl_sv_np, dtype=jnp.float64)
    excl_se = jnp.asarray(excl_se_np, dtype=jnp.float64)
    return pos, q, sig, eps, box, excl_idx, excl_sv, excl_se


@pytest.mark.slow
@pytest.mark.parametrize("shape_kind", ["orthorhombic", "rhombic_dodecahedron"])
@pytest.mark.parametrize("include_pme_excl_erf", [True, False])
def test_prolate_p1_tile_pairs_energy_forces_and_vjp_vs_fd(
    shape_kind: str,
    include_pme_excl_erf: bool,
) -> None:
    """Verify Prolate P=1 tile-pairs energy, forces, and gradients wrt (pos, q, sig, eps, box) vs FD."""
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        is_tri = shape_kind == "rhombic_dodecahedron"
        cutoff = 8.5
        pos, q, sig, eps, box, excl_idx, excl_sv, excl_se = _make_prolate_cluster(is_tri)
        n = int(pos.shape[0])
        msk = jnp.ones((n,), dtype=jnp.bool_)
        dedup_excl = precompute_dedup_excl_edges(excl_idx, excl_sv, excl_se, n)
        bonded = prepare_fused_bonded_buffers(1)
        tp = build_tile_pair_neighbor_list(
            pos,
            box,
            charges=q,
            sigmas=sig,
            epsilons=eps,
            atom_mask=msk,
            dedup_excl=dedup_excl,
            n_act=n,
            cutoff=cutoff,
            skin=1.5,
            is_triclinic=is_tri,
            interpret=True,
        )

        # 1. Energy & forces match analytical Prolate P=1 dense reference
        e_got, f_got = cast(
            "tuple[jax.Array, jax.Array]",
            pallas_morton_tile_pairs_forces(
                pos,
                q,
                sig,
                eps,
                box,
                atom_mask=msk,
                tile_state=tp,
                dedup_excl=dedup_excl,
                bonded=bonded,
                n_act=n,
                pme_alpha=0.0,
                cutoff=cutoff,
                include_pme_excl_erf=include_pme_excl_erf,
                scale_14_vdw=0.5,
                scale_14_elec=1.0 / 1.2,
                is_triclinic=is_tri,
                return_energy=True,
                interpret=True,
                electrostatic_splitting="prolate_p1",
            ),
        )
        e_ref, g_pos_ref = jax.value_and_grad(
            lambda p_: _dense_prolate_nonbonded_ref(
                p_,
                q,
                sig,
                eps,
                box,
                cutoff=cutoff,
                excl_full_pairs={(0, 1), (1, 2)},
                excl_14_pairs={(0, 3)},
                scale_14_vdw=0.5,
                scale_14_elec=1.0 / 1.2,
                include_pme_excl_erf=include_pme_excl_erf,
                is_triclinic=is_tri,
            )
        )(pos)
        np.testing.assert_allclose(float(e_got), float(e_ref), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(f_got), np.asarray(-g_pos_ref), rtol=1e-10, atol=1e-10)

        # 2. Gradients wrt (pos, q, sig, eps, box) via pallas_morton_tile_pairs_energy vs central FD
        def _e_fn(p_, q_, s_, ep_, bx_):
            return pallas_morton_tile_pairs_energy(
                p_,
                q_,
                s_,
                ep_,
                bx_,
                atom_mask=msk,
                tile_state=tp,
                dedup_excl=dedup_excl,
                bonded=bonded,
                n_act=n,
                pme_alpha=0.0,
                cutoff=cutoff,
                include_pme_excl_erf=include_pme_excl_erf,
                scale_14_vdw=0.5,
                scale_14_elec=1.0 / 1.2,
                is_triclinic=is_tri,
                interpret=True,
                electrostatic_splitting="prolate_p1",
            )

        e_val, (gp, gq, gsig, geps, gbox) = jax.value_and_grad(_e_fn, argnums=(0, 1, 2, 3, 4))(
            pos, q, sig, eps, box
        )
        np.testing.assert_allclose(float(e_val), float(e_ref), rtol=1e-10, atol=1e-10)

        # Also check jax.grad through pallas_morton_tile_pairs_forces(..., return_energy=True)[0]
        gp_f, gq_f, gs_f, ge_f = jax.grad(
            lambda p_, q_, s_, ep_: pallas_morton_tile_pairs_forces(
                p_,
                q_,
                s_,
                ep_,
                box,
                atom_mask=msk,
                tile_state=tp,
                dedup_excl=dedup_excl,
                bonded=bonded,
                n_act=n,
                pme_alpha=0.0,
                cutoff=cutoff,
                include_pme_excl_erf=include_pme_excl_erf,
                scale_14_vdw=0.5,
                scale_14_elec=1.0 / 1.2,
                is_triclinic=is_tri,
                return_energy=True,
                interpret=True,
                electrostatic_splitting="prolate_p1",
            )[0],
            argnums=(0, 1, 2, 3),
        )(pos, q, sig, eps)
        np.testing.assert_allclose(np.asarray(gp_f), np.asarray(gp), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(gq_f), np.asarray(gq), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(gs_f), np.asarray(gsig), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(ge_f), np.asarray(geps), rtol=1e-10, atol=1e-10)

        h = 1e-6
        for atom_i in (0, 3):
            for coord_k in range(3):
                dp = jnp.zeros_like(pos).at[atom_i, coord_k].set(h)
                fd_p = float(_e_fn(pos + dp, q, sig, eps, box) - _e_fn(pos - dp, q, sig, eps, box)) / (2.0 * h)
                np.testing.assert_allclose(float(gp[atom_i, coord_k]), fd_p, rtol=1e-6, atol=1e-6)
            dq_v = jnp.zeros_like(q).at[atom_i].set(h)
            fd_q = float(_e_fn(pos, q + dq_v, sig, eps, box) - _e_fn(pos, q - dq_v, sig, eps, box)) / (2.0 * h)
            np.testing.assert_allclose(float(gq[atom_i]), fd_q, rtol=1e-6, atol=1e-6)
            ds_v = jnp.zeros_like(sig).at[atom_i].set(h)
            fd_s = float(_e_fn(pos, q, sig + ds_v, eps, box) - _e_fn(pos, q, sig - ds_v, eps, box)) / (2.0 * h)
            np.testing.assert_allclose(float(gsig[atom_i]), fd_s, rtol=1e-6, atol=1e-6)
            de_v = jnp.zeros_like(eps).at[atom_i].set(h)
            fd_e = float(_e_fn(pos, q, sig, eps + de_v, box) - _e_fn(pos, q, sig, eps - de_v, box)) / (2.0 * h)
            np.testing.assert_allclose(float(geps[atom_i]), fd_e, rtol=1e-6, atol=1e-6)

        if is_tri:
            s_frac = pos @ jnp.linalg.inv(box)
            g_vir = jax.grad(lambda bx_: _e_fn(s_frac @ bx_, q, sig, eps, bx_))(box)
            for r_i, c_i in ((0, 0), (1, 0), (2, 2)):
                db = jnp.zeros_like(box).at[r_i, c_i].set(h)
                fd_bx = float(_e_fn(pos, q, sig, eps, box + db) - _e_fn(pos, q, sig, eps, box - db)) / (2.0 * h)
                fd_vir = float(
                    _e_fn(s_frac @ (box + db), q, sig, eps, box + db)
                    - _e_fn(s_frac @ (box - db), q, sig, eps, box - db)
                ) / (2.0 * h)
                np.testing.assert_allclose(float(gbox[r_i, c_i]), fd_bx, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(float(g_vir[r_i, c_i]), fd_vir, rtol=1e-5, atol=1e-5)
        else:
            for c_i in range(3):
                db = jnp.zeros_like(box).at[c_i].set(h)
                fd_bx = float(_e_fn(pos, q, sig, eps, box + db) - _e_fn(pos, q, sig, eps, box - db)) / (2.0 * h)
                np.testing.assert_allclose(float(gbox[c_i]), fd_bx, rtol=1e-5, atol=1e-5)

        # 3. Validation checks
        with pytest.raises(ValueError, match="Unsupported electrostatic_splitting"):
            pallas_morton_tile_pairs_forces(
                pos, q, sig, eps, box, tile_state=tp, dedup_excl=dedup_excl,
                cutoff=cutoff, interpret=True, electrostatic_splitting="invalid_split",
            )
        with pytest.raises(ValueError, match="finite positive cutoff"):
            pallas_morton_tile_pairs_forces(
                pos, q, sig, eps, box, tile_state=tp, dedup_excl=dedup_excl,
                cutoff=1e16, interpret=True, electrostatic_splitting="prolate_p1",
            )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_prolate_p1_tile_pairs_stablehlo_export_zero_custom_calls() -> None:
    """Verify Prolate P=1 energy/forces/VJP lower to portable StableHLO with zero custom calls."""
    pos64, q64, sig64, eps64, box64, excl_idx, excl_sv, excl_se = _make_prolate_cluster(False)
    pos = pos64.astype(jnp.float32)
    q = q64.astype(jnp.float32)
    sig = sig64.astype(jnp.float32)
    eps = eps64.astype(jnp.float32)
    box = box64.astype(jnp.float32)
    n = int(pos.shape[0])
    msk = jnp.ones((n,), dtype=jnp.bool_)
    dedup_excl = precompute_dedup_excl_edges(excl_idx, excl_sv, excl_se, n)

    with export_context():
        tp = build_tile_pair_neighbor_list(
            pos,
            box,
            charges=q,
            sigmas=sig,
            epsilons=eps,
            atom_mask=msk,
            dedup_excl=dedup_excl,
            n_act=n,
            cutoff=8.5,
            skin=1.5,
            is_triclinic=False,
        )

        def _exported_fn(p_, q_, s_, e_, b_):
            val_e, grads = jax.value_and_grad(
                lambda pp, qq, ss, ee, bb: pallas_morton_tile_pairs_energy(
                    pp,
                    qq,
                    ss,
                    ee,
                    bb,
                    atom_mask=msk,
                    tile_state=tp,
                    dedup_excl=dedup_excl,
                    n_act=n,
                    pme_alpha=0.0,
                    cutoff=8.5,
                    include_pme_excl_erf=True,
                    is_triclinic=False,
                    electrostatic_splitting="prolate_p1",
                ),
                argnums=(0, 1, 2, 3, 4),
            )(p_, q_, s_, e_, b_)
            e_f, f_out = pallas_morton_tile_pairs_forces(
                p_,
                q_,
                s_,
                e_,
                b_,
                atom_mask=msk,
                tile_state=tp,
                dedup_excl=dedup_excl,
                n_act=n,
                pme_alpha=0.0,
                cutoff=8.5,
                include_pme_excl_erf=True,
                is_triclinic=False,
                return_energy=True,
                electrostatic_splitting="prolate_p1",
            )
            return val_e, grads, e_f, f_out

        mlir_text = jax.jit(_exported_fn).lower(pos, q, sig, eps, box).as_text()
        exported = jax.export.export(jax.jit(_exported_fn))(pos, q, sig, eps, box)

    for text in (mlir_text, exported.mlir_module()):
        non_loc = "\n".join(line.split(" loc(")[0] for line in text.splitlines()).lower()
        for tok in FORBIDDEN_STABLEHLO_SUBSTRINGS:
            assert tok not in non_loc, f"Forbidden marker {tok!r} in StableHLO"
        targets = set(_CUSTOM_CALL_RE.findall(text)) | set(_TARGET_NAME_RE.findall(text))
        assert not targets, f"Unexpected custom_call targets: {sorted(targets)}"

    val_e, grads, e_f, f_out = exported.call(pos, q, sig, eps, box)
    assert bool(jnp.isfinite(val_e))
    assert np.isclose(float(val_e), float(e_f), rtol=1e-6, atol=1e-6)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
    np.testing.assert_allclose(np.asarray(f_out), np.asarray(-grads[0]), rtol=1e-5, atol=1e-5)


def _build_explicit_solvent_openmm_system(
    *,
    cutoff_a: float,
    is_triclinic: bool,
    seed: int = 3901,
) -> tuple[openmm.System, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if is_triclinic:
        box_a = np.asarray(
            triclinic_box_from_lengths_angles(
                28.0, 28.0, 28.0, 60.0, 60.0, 60.0, reduce=True, dtype=jnp.float64
            ),
            dtype=np.float64,
        )
    else:
        box_a = np.diag([24.0, 24.0, 24.0]).astype(np.float64)

    sys_omm = openmm.System()
    box_nm = box_a * 0.1
    sys_omm.setDefaultPeriodicBoxVectors(box_nm[0].tolist(), box_nm[1].tolist(), box_nm[2].tolist())

    # 4-atom solute + 12 rigid TIP3P waters = 40 atoms
    for m_val in (12.011, 1.008, 14.007, 15.999):
        sys_omm.addParticle(m_val)
    for _ in range(12):
        sys_omm.addParticle(15.999)
        sys_omm.addParticle(1.008)
        sys_omm.addParticle(1.008)

    sys_omm.addConstraint(0, 1, 0.109)
    hb = openmm.HarmonicBondForce()
    hb.setUsesPeriodicBoundaryConditions(True)
    hb.addBond(1, 2, 0.146, 260000.0)
    hb.addBond(2, 3, 0.142, 250000.0)
    sys_omm.addForce(hb)

    ha = openmm.HarmonicAngleForce()
    ha.setUsesPeriodicBoundaryConditions(True)
    ha.addAngle(0, 1, 2, 1.91, 420.0)
    ha.addAngle(1, 2, 3, 1.95, 450.0)
    sys_omm.addForce(ha)

    for w_idx in range(12):
        o_i = 4 + 3 * w_idx
        sys_omm.addConstraint(o_i, o_i + 1, 0.09572)
        sys_omm.addConstraint(o_i, o_i + 2, 0.09572)
        sys_omm.addConstraint(o_i + 1, o_i + 2, 0.15139)

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setExceptionsUsePeriodicBoundaryConditions(True)
    nb.setCutoffDistance((cutoff_a * 0.1) * unit.nanometer)
    nb.setUseDispersionCorrection(False)
    nb.setPMEParameters(0.45 * 10.0, 48, 48, 48)

    solute_nb = [
        (-0.18, 0.33997, 0.45773),
        (0.09, 0.24714, 0.06569),
        (0.34, 0.32500, 0.71128),
        (-0.25, 0.29599, 0.87864),
    ]
    for q_v, sig_v, eps_v in solute_nb:
        nb.addParticle(q_v, sig_v, eps_v)
    for _ in range(12):
        nb.addParticle(-0.834, 0.31507, 0.63597)
        nb.addParticle(0.417, 0.04000, 0.0)
        nb.addParticle(0.417, 0.04000, 0.0)

    nb.addException(0, 1, 0.0, 1.0, 0.0)
    nb.addException(1, 2, 0.0, 1.0, 0.0)
    nb.addException(2, 3, 0.0, 1.0, 0.0)
    nb.addException(0, 2, 0.0, 1.0, 0.0)
    nb.addException(1, 3, 0.0, 1.0, 0.0)
    nb.addException(
        0,
        3,
        (solute_nb[0][0] * solute_nb[3][0]) / 1.2,
        0.5 * (solute_nb[0][1] + solute_nb[3][1]),
        0.5 * math.sqrt(solute_nb[0][2] * solute_nb[3][2]),
    )
    for w_idx in range(12):
        o_i = 4 + 3 * w_idx
        nb.addException(o_i, o_i + 1, 0.0, 1.0, 0.0)
        nb.addException(o_i, o_i + 2, 0.0, 1.0, 0.0)
        nb.addException(o_i + 1, o_i + 2, 0.0, 1.0, 0.0)
    sys_omm.addForce(nb)

    center = 0.5 * np.sum(box_a, axis=0)
    pos = np.zeros((40, 3), dtype=np.float64)
    pos[0] = center + np.array([-2.0, -0.5, 0.0])
    pos[1] = pos[0] + np.array([1.09, 0.0, 0.0])
    pos[2] = pos[1] + np.array([1.46, 0.25, 0.0])
    pos[3] = pos[2] + np.array([1.40, -0.35, 0.20])

    # Place 12 waters on a well-separated 3D fractional lattice avoiding solute
    r_oh, r_hh = 0.9572, 1.5139
    hx = 0.5 * r_hh
    hy = math.sqrt(r_oh * r_oh - hx * hx)
    placed = 0
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                if placed >= 12:
                    break
                frac = np.array([(ix + 0.5) / 3.0, (iy + 0.5) / 3.0, (iz + 0.5) / 3.0])
                o_pos = frac @ box_a + rng.uniform(-0.2, 0.2, size=(3,))
                if np.min(np.linalg.norm(pos[:4] - o_pos[None, :], axis=-1)) < 3.0:
                    continue
                o_i = 4 + 3 * placed
                pos[o_i] = o_pos
                pos[o_i + 1] = o_pos + np.array([hx, hy, 0.0])
                pos[o_i + 2] = o_pos + np.array([-hx, hy, 0.0])
                placed += 1
    assert placed == 12
    return sys_omm, pos * 0.1, box_a


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize("cutoff_a", [7.0, 9.0])
@pytest.mark.parametrize("method_name", ["prolate_pme", "prolate"])
@pytest.mark.parametrize("is_triclinic", [False, True])
def test_ensemble_plan_prolate_pme_total_parity_and_rollout(
    cutoff_a: float,
    method_name: str,
    is_triclinic: bool,
) -> None:
    """Verify EnsemblePlan `prolate_pme` & `prolate` match converged Ewald PME at r_c=7.0 & 9.0 A."""
    if is_triclinic and method_name == "prolate":
        # Keep runtime fast: cover both r_c=7.0 and 9.0 for ortho+triclinic with prolate_pme,
        # plus ortho alias check for "prolate".
        return

    sys_omm, pos_nm, box_a = _build_explicit_solvent_openmm_system(
        cutoff_a=cutoff_a,
        is_triclinic=is_triclinic,
    )
    grid_dims = (48, 48, 48)
    alpha_ewald = 0.48 if cutoff_a <= 7.5 else 0.42

    ks_ewald = KnobSurface(
        nonbonded=NonbondedControls(
            nonbonded_method="pme",
            cutoff_angstrom=cutoff_a,
            pme_alpha=alpha_ewald,
            pme_grid_dims=grid_dims,
            dispersion_correction=False,
        ),
        constraints=ConstraintControls(r_oh_angstrom=0.9572, r_hh_angstrom=1.5139),
        pallas=PallasControls(nonbonded_engine="morton_tile_pairs", precision="single"),
    )
    ks_prolate = KnobSurface(
        nonbonded=NonbondedControls(
            nonbonded_method=method_name,
            cutoff_angstrom=cutoff_a,
            pme_grid_dims=grid_dims,
            dispersion_correction=False,
        ),
        constraints=ConstraintControls(r_oh_angstrom=0.9572, r_hh_angstrom=1.5139),
        pallas=PallasControls(nonbonded_engine="morton_tile_pairs", precision="single"),
    )

    plan_ew = EnsemblePlan.from_openmm_systems(
        [sys_omm],
        positions_list=[pos_nm * unit.nanometer],
        knob_surface=ks_ewald,
    )
    plan_pr = EnsemblePlan.from_openmm_systems(
        [sys_omm],
        positions_list=[pos_nm * unit.nanometer],
        knob_surface=ks_prolate,
    )

    entry_ew = plan_ew._build_morton_soa_runner(
        plan_ew.bundles, integration_prefix=None, gamma=1.0, nl_update_every=4, nb_cfg=None
    )
    entry_pr = plan_pr._build_morton_soa_runner(
        plan_pr.bundles, integration_prefix=None, gamma=1.0, nl_update_every=4, nb_cfg=None
    )
    assert entry_pr["electrostatic_splitting"] == "prolate_p1"
    assert entry_ew["electrostatic_splitting"] == "ewald"

    g_expected = prolate_p1_influence_function(
        grid_dims,
        jnp.asarray(box_a if is_triclinic else np.diag(box_a), dtype=jnp.float32),
        cutoff_a,
        order=4,
        deconv_mode="ik_rms16",
        is_triclinic=is_triclinic,
    )
    np.testing.assert_allclose(np.asarray(entry_pr["G_init"][0]), np.asarray(g_expected), rtol=1e-6, atol=1e-6)

    def _eval_ep_entry(entry: dict[str, Any], plan: EnsemblePlan) -> tuple[float, np.ndarray]:
        tp0 = entry["tp0"]
        n_act = entry["n_act"]
        n_act_pad = entry["n_act_pad"]
        pos_act = jnp.pad(
            plan.bundles[0].positions[:n_act].astype(jnp.float32)[None, ...],
            ((0, 0), (0, n_act_pad - n_act), (0, 0)),
        )
        pos_m = jnp.take_along_axis(pos_act, tp0.perm[:, :, None], axis=1)
        e_v, fx_m, fy_m, fz_m = entry["eval_morton_forces"](
            pos_m[:, :, 0].reshape(-1),
            pos_m[:, :, 1].reshape(-1),
            pos_m[:, :, 2].reshape(-1),
            tp0,
            entry["box_init_b"],
            entry["G_init"],
            entry["G6_init"],
            compute_energy=True,
        )
        f_m = jnp.stack([fx_m.reshape(1, n_act_pad), fy_m.reshape(1, n_act_pad), fz_m.reshape(1, n_act_pad)], axis=-1)
        f_un = jnp.take_along_axis(f_m, tp0.inv_perm[:, :n_act, None], axis=1)[0]
        return float(e_v[0]), np.asarray(f_un, dtype=np.float64)

    e_ew, f_ew = _eval_ep_entry(entry_ew, plan_ew)
    e_pr, f_pr = _eval_ep_entry(entry_pr, plan_pr)
    rel_e = abs(e_pr - e_ew) / max(abs(e_ew), 1e-6)
    rel_f = float(np.max(np.linalg.norm(f_pr - f_ew, axis=-1)) / np.max(np.linalg.norm(f_ew, axis=-1)))
    assert rel_e < 5e-4, f"Prolate vs Ewald energy mismatch at rc={cutoff_a}, tri={is_triclinic}: {rel_e}"
    assert rel_f < 1e-3, f"Prolate vs Ewald force mismatch at rc={cutoff_a}, tri={is_triclinic}: {rel_f}"

    # Verify self-energy and DC background coefficients for NPT
    q_np = np.asarray(plan_pr.bundles[0].charges[:40], dtype=np.float64)
    m_np = np.asarray(plan_pr.bundles[0].atom_mask[:40], dtype=bool)
    q_non_neutral = np.asarray(q_np + 0.01, dtype=np.float64)[None, :]
    _, c_net_q_pr = _compute_morton_npt_vol_constants(
        box_b=np.asarray([np.diag(box_a)], dtype=np.float64),
        sig_b=np.asarray([plan_pr.bundles[0].sigmas[:40]], dtype=np.float64),
        eps_b=np.asarray([plan_pr.bundles[0].epsilons[:40]], dtype=np.float64),
        q_b=q_non_neutral,
        am_b=np.asarray([m_np]),
        cutoff=cutoff_a,
        use_dispersion_correction=False,
        do_pme=True,
        pme_alpha=0.0,
        is_prolate_pme=True,
    )
    expected_dc = float(COULOMB_CONSTANT) * float(prolate_p1_dc_coeff(cutoff_a)) * (float(np.sum(q_non_neutral)) ** 2)
    np.testing.assert_allclose(c_net_q_pr[0], expected_dc, rtol=1e-6)
    assert float(prolate_p1_self_energy_coeff(cutoff_a)) < 0.0

    # Short NVT + NPT rollout smoke on 9.0 A orthorhombic
    if cutoff_a == 9.0 and not is_triclinic and method_name == "prolate_pme":
        traj_nvt = cast(
            "Any",
            plan_pr.run(n_steps=4, dt=2.0, kT=0.596, seed=7, nl_update_every=2, run_mode="inference"),
        )
        p_fin = jnp.asarray(traj_nvt.positions[0], dtype=jnp.float64)
        assert p_fin.shape == (40, 3)
        assert bool(jnp.all(jnp.isfinite(p_fin)))
        box_j = jnp.asarray(np.diag(box_a), dtype=jnp.float64)
        np.testing.assert_allclose(
            float(minimum_image_distance(p_fin[1], p_fin[0], box_j)), 1.09, atol=5e-4
        )
        np.testing.assert_allclose(
            float(minimum_image_distance(p_fin[5], p_fin[4], box_j)), 0.9572, atol=5e-4
        )

        plan_npt = EnsemblePlan.from_openmm_systems(
            [sys_omm],
            positions_list=[pos_nm * unit.nanometer],
            pressure_atm=1.0,
            barostat_interval=2,
            knob_surface=ks_prolate,
        )
        traj_npt = cast(
            "Any",
            plan_npt.run(n_steps=4, dt=2.0, kT=0.596, seed=9, nl_update_every=2, run_mode="inference"),
        )
        assert bool(jnp.all(jnp.isfinite(traj_npt.positions)))
        assert "box" in traj_npt.observable_values
        assert np.all(np.isfinite(np.asarray(traj_npt.observable_values["box"])))


@pytest.mark.slow
def test_prolate_p1_with_pair_chunk_mask_synergy() -> None:
    """Verify stacked Track A (pair_chunk_mask) + Track C (prolate_p1) energy, forces, VJP, and export."""
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        rng = np.random.default_rng(20261203)
        n = 72
        box_np = np.array([42.0, 42.0, 42.0], dtype=np.float64)
        # Two separated 3.2 A lattices with small jitter so energy stays moderate while chunk masks skip empty quarters
        grid_offsets = np.array(
            [[ix * 3.2, iy * 3.2, iz * 3.2] for ix in range(4) for iy in range(3) for iz in range(3)],
            dtype=np.float64,
        )
        pos_np = np.concatenate(
            [
                grid_offsets + 2.0 + rng.uniform(-0.15, 0.15, size=(36, 3)),
                grid_offsets + 24.0 + rng.uniform(-0.15, 0.15, size=(36, 3)),
            ],
            axis=0,
        )
        q_np = rng.uniform(-0.4, 0.4, size=(n,))
        q_np -= np.mean(q_np)
        sig_np = rng.uniform(2.8, 3.6, size=(n,))
        eps_np = rng.uniform(0.04, 0.18, size=(n,))
        excl_idx_np = np.full((n, 2), -1, dtype=np.int32)
        excl_sv_np = np.zeros((n, 2), dtype=np.float64)
        excl_se_np = np.zeros((n, 2), dtype=np.float64)
        excl_idx_np[0, 0] = 1
        excl_idx_np[1, 0] = 0
        excl_idx_np[0, 1] = 2
        excl_sv_np[0, 1] = 0.5
        excl_se_np[0, 1] = 1.0 / 1.2
        excl_idx_np[2, 0] = 0
        excl_sv_np[2, 0] = 0.5
        excl_se_np[2, 0] = 1.0 / 1.2

        pos = jnp.asarray(pos_np, dtype=jnp.float64)
        q = jnp.asarray(q_np, dtype=jnp.float64)
        sig = jnp.asarray(sig_np, dtype=jnp.float64)
        eps = jnp.asarray(eps_np, dtype=jnp.float64)
        box = jnp.asarray(box_np, dtype=jnp.float64)
        msk = jnp.ones((n,), dtype=jnp.bool_)
        dedup_excl = precompute_dedup_excl_edges(
            jnp.asarray(excl_idx_np), jnp.asarray(excl_sv_np), jnp.asarray(excl_se_np), n
        )
        bonded = prepare_fused_bonded_buffers(1)
        cutoff = 7.5

        tp = build_tile_pair_neighbor_list(
            pos,
            box,
            charges=q,
            sigmas=sig,
            epsilons=eps,
            atom_mask=msk,
            dedup_excl=dedup_excl,
            n_act=n,
            cutoff=cutoff,
            skin=2.0,
            is_triclinic=False,
            interpret=True,
        )
        assert tp.pair_chunk_mask is not None
        tp_no_mask = MortonTilePairState(
            perm=tp.perm,
            inv_perm=tp.inv_perm,
            mask_m=tp.mask_m,
            q_m=tp.q_m,
            sig_m=tp.sig_m,
            eps_m=tp.eps_m,
            pair_ti=tp.pair_ti,
            pair_tj=tp.pair_tj,
            excl_full_bits=tp.excl_full_bits,
            excl_14_bits=tp.excl_14_bits,
            n_valid_pairs=tp.n_valid_pairs,
            ref_positions=tp.ref_positions,
            n_act=tp.n_act,
            n_act_blocks=tp.n_act_blocks,
            max_pairs=tp.max_pairs,
            pair_chunk_mask=None,
        )

        # 1. Energy & forces parity between pair_chunk_mask active vs None under prolate_p1
        e_masked, f_masked = cast(
            "tuple[jax.Array, jax.Array]",
            pallas_morton_tile_pairs_forces(
                pos, q, sig, eps, box,
                atom_mask=msk, tile_state=tp, dedup_excl=dedup_excl, bonded=bonded,
                n_act=n, pme_alpha=0.0, cutoff=cutoff, include_pme_excl_erf=True,
                is_triclinic=False, return_energy=True, interpret=True,
                electrostatic_splitting="prolate_p1",
            ),
        )
        e_plain, f_plain = cast(
            "tuple[jax.Array, jax.Array]",
            pallas_morton_tile_pairs_forces(
                pos, q, sig, eps, box,
                atom_mask=msk, tile_state=tp_no_mask, dedup_excl=dedup_excl, bonded=bonded,
                n_act=n, pme_alpha=0.0, cutoff=cutoff, include_pme_excl_erf=True,
                is_triclinic=False, return_energy=True, interpret=True,
                electrostatic_splitting="prolate_p1",
            ),
        )
        np.testing.assert_allclose(float(e_masked), float(e_plain), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(np.asarray(f_masked), np.asarray(f_plain), rtol=1e-6, atol=1e-5)

        # 2. @jax.custom_vjp gradients wrt (pos, q, sig, eps, box) vs finite differences
        def _e_masked(p_, q_, s_, ep_, bx_):
            return pallas_morton_tile_pairs_energy(
                p_, q_, s_, ep_, bx_,
                atom_mask=msk, tile_state=tp, dedup_excl=dedup_excl, bonded=bonded,
                n_act=n, pme_alpha=0.0, cutoff=cutoff, include_pme_excl_erf=True,
                is_triclinic=False, interpret=True, electrostatic_splitting="prolate_p1",
            )

        e_vjp, (gp, gq, gsig, geps, gbox) = jax.value_and_grad(_e_masked, argnums=(0, 1, 2, 3, 4))(
            pos, q, sig, eps, box
        )
        np.testing.assert_allclose(float(e_vjp), float(e_masked), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(np.asarray(f_masked), np.asarray(-gp), rtol=1e-6, atol=1e-5)

        h = 1e-6
        for atom_i in (0, 5):
            dp = jnp.zeros_like(pos).at[atom_i, 0].set(h)
            fd_p = float(_e_masked(pos + dp, q, sig, eps, box) - _e_masked(pos - dp, q, sig, eps, box)) / (2.0 * h)
            np.testing.assert_allclose(float(gp[atom_i, 0]), fd_p, rtol=1e-5, atol=1e-5)
            dq_v = jnp.zeros_like(q).at[atom_i].set(h)
            fd_q = float(_e_masked(pos, q + dq_v, sig, eps, box) - _e_masked(pos, q - dq_v, sig, eps, box)) / (2.0 * h)
            np.testing.assert_allclose(float(gq[atom_i]), fd_q, rtol=1e-5, atol=1e-5)
            ds_v = jnp.zeros_like(sig).at[atom_i].set(h)
            fd_s = float(_e_masked(pos, q, sig + ds_v, eps, box) - _e_masked(pos, q, sig - ds_v, eps, box)) / (2.0 * h)
            np.testing.assert_allclose(float(gsig[atom_i]), fd_s, rtol=1e-5, atol=1e-5)
            de_v = jnp.zeros_like(eps).at[atom_i].set(h)
            fd_e = float(_e_masked(pos, q, sig, eps + de_v, box) - _e_masked(pos, q, sig, eps - de_v, box)) / (2.0 * h)
            np.testing.assert_allclose(float(geps[atom_i]), fd_e, rtol=1e-5, atol=1e-5)
        db = jnp.zeros_like(box).at[0].set(h)
        fd_bx = float(_e_masked(pos, q, sig, eps, box + db) - _e_masked(pos, q, sig, eps, box - db)) / (2.0 * h)
        np.testing.assert_allclose(float(gbox[0]), fd_bx, rtol=1e-5, atol=1e-5)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    # 3. Portable StableHLO export with pair_chunk_mask active under prolate_p1
    pos32 = pos.astype(jnp.float32)
    q32 = q.astype(jnp.float32)
    sig32 = sig.astype(jnp.float32)
    eps32 = eps.astype(jnp.float32)
    box32 = box.astype(jnp.float32)
    with export_context():
        tp_exp = build_tile_pair_neighbor_list(
            pos32, box32, charges=q32, sigmas=sig32, epsilons=eps32,
            atom_mask=msk, dedup_excl=dedup_excl, n_act=n, cutoff=7.5, skin=2.0,
        )
        assert tp_exp.pair_chunk_mask is not None

        def _export_synergy(p_, q_, s_, e_, b_):
            return pallas_morton_tile_pairs_forces(
                p_, q_, s_, e_, b_,
                atom_mask=msk, tile_state=tp_exp, dedup_excl=dedup_excl,
                n_act=n, pme_alpha=0.0, cutoff=7.5, include_pme_excl_erf=True,
                return_energy=True, electrostatic_splitting="prolate_p1",
            )

        exported = jax.export.export(jax.jit(_export_synergy))(pos32, q32, sig32, eps32, box32)

    mlir = exported.mlir_module()
    non_loc = "\n".join(line.split(" loc(")[0] for line in mlir.splitlines()).lower()
    for tok in FORBIDDEN_STABLEHLO_SUBSTRINGS:
        assert tok not in non_loc, f"Forbidden marker {tok!r} in StableHLO"
    targets = set(_CUSTOM_CALL_RE.findall(mlir)) | set(_TARGET_NAME_RE.findall(mlir))
    assert not targets, f"Unexpected custom_call targets: {sorted(targets)}"
