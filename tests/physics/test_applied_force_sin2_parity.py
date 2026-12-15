"""Debt #4022: 12-step sin^2(pi*n/12) applied-force, per-term/anti-dilution, and NPT barostat parity tests.

Covers the verifier gaps identified in ``.praxia/docs/research/261210_acemd-engine-audit.md``:
1. 12-step ``F_ext(n) = A * sin^2(pi * n / 12)`` per-constraint-group applied-force parity
   spanning a neighbor/tile-list rebuild boundary (Prolix Morton tile-pairs + NeighborList vs
   pure-JAX dense reference, plus an OpenMM-gated parity test).
2. Per-term force decomposition parity (``bonded``, ``lj``, ``coulomb``) and solute-vs-solvent
   anti-dilution checks via ``prolix.profiling.parity.compute_subgroup_force_parity``.
3. NPT barostat step response/parity checks (``SCR_Barostat_Step``, ``_compute_mc_barostat_dh``,
   and ``EnsemblePlan`` NPT): finite volume/energy, correct pressure-response sign, zero NaN/Inf.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax_md import partition
from prolix.profiling.parity import compute_subgroup_force_parity

from prolix.api.bundle_md import (
    active_positions,
    bonded_energy_fn_from_bundle,
    displacement_fn_for_bundle,
    energy_fn_from_bundle,
    physics_system_from_bundle,
    water_indices_for_integration,
)
from prolix.api.ensemble_plan import (
    EnsemblePlan,
    _compute_mc_barostat_dh,
    _compute_morton_npt_vol_constants,
)
from prolix.api.observables import KCAL_MOL_PER_A3_TO_BAR
from prolix.batched_energy import (
    _coulomb_energy_masked,
    _lj_energy_masked,
    _pme_exclusion_correction_from_pairs,
    single_padded_energy,
)
from prolix.pallas_kernels import _triton_gpu_available, pallas_nonbonded_tile_pairs
from prolix.physics import neighbor_list as nl_mod
from prolix.physics import settle
from prolix.physics.barostat import SCR_Barostat_Step
from prolix.physics.pallas_tile_pairs import (
    _pallas_bonded_and_tile_pairs_soa,
    estimate_max_tile_pairs,
    pallas_build_morton_tile_pairs_gpu,
    precompute_dedup_excl_edges,
    prepare_fused_bonded_buffers,
)
from prolix.physics.pme import make_spme_energy_fn
from prolix.physics.system import make_bundle_from_system
from prolix.simulate import AKMA_TIME_UNIT_FS, BOLTZMANN_KCAL
from prolix.typing import EnergyParams, IntegratorParams, IntegratorState, PhysicsSystem

_TIP3P_ROH = 0.9572
_TIP3P_RHH = 1.5139


def _make_solute_water_sin2_bundle(
    *,
    n_waters: int = 16,
    box_len: float = 28.0,
    cutoff: float = 7.5,
    pme_alpha: float = 0.34,
    water01_dz: float = 7.65,
    seed: int = 4022,
    dtype: Any = jnp.float32,
):
    """Build a periodic 6-atom solute (with RATTLE bond 4-5) + n_waters TIP3P bundle.

    Places Water 0 and Water 1 at an exact separation of ``water01_dz`` (> cutoff + skin)
    so a per-group sin^2 kick pushes them inside cutoff across the rebuild boundary.
    """
    rng = np.random.default_rng(seed)
    n_sol = 6
    n_atoms = n_sol + 3 * n_waters
    box = jnp.array([box_len, box_len, box_len], dtype=dtype)

    solute_pos = np.array(
        [
            [3.0, 3.5, 3.5],
            [4.5, 3.5, 3.5],
            [5.2, 4.8, 3.5],
            [6.7, 4.8, 3.7],
            [7.4, 6.1, 4.0],
            [8.9, 6.1, 4.0],
        ],
        dtype=np.float64,
    )
    # Keep (4, 5) at exact 1.50 A for RATTLE; small jitter on atoms 0..3 only
    solute_pos[:4] = solute_pos[:4] + rng.normal(scale=0.01, size=(4, 3))

    theta_half = math.asin(_TIP3P_RHH / (2.0 * _TIP3P_ROH))

    def _tip3p_triad(o_pt: np.ndarray) -> list[np.ndarray]:
        h1_pt = o_pt + np.array([_TIP3P_ROH * math.sin(theta_half), _TIP3P_ROH * math.cos(theta_half), 0.0])
        h2_pt = o_pt + np.array([-_TIP3P_ROH * math.sin(theta_half), _TIP3P_ROH * math.cos(theta_half), 0.0])
        return [o_pt, h1_pt, h2_pt]

    water_coords: list[np.ndarray] = []
    water_idx_list: list[list[int]] = []
    placed_oxygens: list[np.ndarray] = []

    # Water 0 and Water 1: separated by water01_dz (outside cutoff + skin)
    special_o = [
        np.array([14.0, 14.0, 14.0], dtype=np.float64),
        np.array([14.0, 14.0, 14.0 + water01_dz], dtype=np.float64),
    ]
    for o_pt in special_o:
        if len(water_idx_list) >= n_waters:
            break
        base = n_sol + 3 * len(water_idx_list)
        water_coords.extend(_tip3p_triad(o_pt))
        water_idx_list.append([base, base + 1, base + 2])
        placed_oxygens.append(o_pt)

    # Remaining waters on a 3D lattice avoiding solute and special waters
    grid_n = max(4, math.ceil((n_waters + 12) ** (1.0 / 3.0)) + 1)
    spacing = box_len / float(grid_n)
    for ix in range(grid_n):
        for iy in range(grid_n):
            for iz in range(grid_n):
                if len(water_idx_list) >= n_waters:
                    break
                o_pt = np.array([(ix + 0.5) * spacing, (iy + 0.5) * spacing, (iz + 0.5) * spacing], dtype=np.float64)
                d_sol = float(np.min(np.linalg.norm(solute_pos - o_pt[None, :], axis=-1)))
                if d_sol < 3.5:
                    continue
                if placed_oxygens:
                    dv_o = np.asarray(placed_oxygens) - o_pt[None, :]
                    dv_o = dv_o - box_len * np.round(dv_o / box_len)
                    if float(np.min(np.linalg.norm(dv_o, axis=-1))) < 3.5:
                        continue
                base = n_sol + 3 * len(water_idx_list)
                water_coords.extend(_tip3p_triad(o_pt))
                water_idx_list.append([base, base + 1, base + 2])
                placed_oxygens.append(o_pt)
            if len(water_idx_list) >= n_waters:
                break
        if len(water_idx_list) >= n_waters:
            break
    assert len(water_idx_list) == n_waters, f"Placed {len(water_idx_list)} < {n_waters} waters"

    pos_np = np.vstack([solute_pos] + [w[None, :] for w in water_coords])
    q_sol = np.array([0.15, -0.15, 0.20, -0.20, 0.10, -0.10], dtype=np.float64)
    q_wat = np.tile(np.array([-0.834, 0.417, 0.417], dtype=np.float64), n_waters)
    sig_sol = np.array([3.4, 3.2, 3.3, 3.1, 3.4, 3.0], dtype=np.float64)
    sig_wat = np.tile(np.array([3.1507, 1.0, 1.0], dtype=np.float64), n_waters)
    eps_sol = np.array([0.10, 0.08, 0.12, 0.09, 0.11, 0.07], dtype=np.float64)
    eps_wat = np.tile(np.array([0.1521, 0.0, 0.0], dtype=np.float64), n_waters)
    m_sol = np.array([12.01, 14.01, 12.01, 16.00, 12.01, 1.008], dtype=np.float64)
    m_wat = np.tile(np.array([15.999, 1.008, 1.008], dtype=np.float64), n_waters)

    # Bonds 0-1, 1-2, 2-3, 3-4 are harmonic; bond 4-5 is enforced by RATTLE constraint
    bonds = jnp.array([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=jnp.int32)
    bond_params = jnp.array([[1.50, 300.0]] * 4, dtype=dtype)
    angles = jnp.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]], dtype=jnp.int32)
    angle_params = jnp.array([[1.91, 55.0]] * 4, dtype=dtype)
    dihedrals = jnp.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]], dtype=jnp.int32)
    dihedral_params = jnp.array([[2.0, 0.0, 1.2], [3.0, math.pi, 0.8], [1.0, 0.5, 1.5]], dtype=dtype)

    ex_12_13 = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 2], [1, 3], [2, 4], [3, 5]]
    for o_i, h1_i, h2_i in water_idx_list:
        ex_12_13.extend([[o_i, h1_i], [o_i, h2_i], [h1_i, h2_i]])
    excl_spec = nl_mod.ExclusionSpec(
        n_atoms=n_atoms,
        idx_12_13=jnp.asarray(ex_12_13, dtype=jnp.int32),
        idx_14=jnp.array([[0, 3], [1, 4], [2, 5]], dtype=jnp.int32),
        scale_14_elec=1.0 / 1.2,
        scale_14_vdw=0.5,
        exception_pairs=jnp.zeros((0, 2), dtype=jnp.int32),
        exception_sigmas=jnp.zeros((0,), dtype=dtype),
        exception_epsilons=jnp.zeros((0,), dtype=dtype),
        exception_chargeprods=jnp.zeros((0,), dtype=dtype),
    )
    sys = PhysicsSystem.from_dict(
        {
            "charges": jnp.asarray(np.concatenate([q_sol, q_wat]), dtype=dtype),
            "sigmas": jnp.asarray(np.concatenate([sig_sol, sig_wat]), dtype=dtype),
            "epsilons": jnp.asarray(np.concatenate([eps_sol, eps_wat]), dtype=dtype),
            "masses": jnp.asarray(np.concatenate([m_sol, m_wat]), dtype=dtype),
            "bonds": bonds,
            "bond_params": bond_params,
            "angles": angles,
            "angle_params": angle_params,
            "dihedrals": dihedrals,
            "dihedral_params": dihedral_params,
            "impropers": jnp.zeros((0, 4), dtype=jnp.int32),
            "improper_params": jnp.zeros((0, 3), dtype=dtype),
        },
        positions=jnp.asarray(pos_np, dtype=dtype),
        box_size=box,
        cutoff_distance=cutoff,
    ).replace(
        water_indices=jnp.asarray(water_idx_list, dtype=jnp.int32),
        water_mask=jnp.ones((n_waters,), dtype=bool),
        constraint_pairs=jnp.array([[4, 5]], dtype=jnp.int32),
        constraint_lengths=jnp.array([1.50], dtype=dtype),
        constraint_mask=jnp.array([True], dtype=bool),
        pme_alpha=pme_alpha,
    )
    return make_bundle_from_system(sys, boundary_condition="periodic", exclusion_spec=excl_spec)


def _constraint_group_amplitudes(n_total: int, n_waters: int) -> np.ndarray:
    """Return (n_total, 3) identical per-constraint-group force amplitudes A_g (kcal/(mol*A))."""
    amp = np.zeros((n_total, 3), dtype=np.float64)
    # Solute RATTLE constraint group (atoms 4, 5): identical +x kick
    amp[4] = np.array([35.0, 0.0, 0.0])
    amp[5] = np.array([35.0, 0.0, 0.0])
    # Water 0 (atoms 6,7,8) and Water 1 (atoms 9,10,11): opposing z kicks toward each other
    amp[6:9] = np.array([0.0, 0.0, 45.0])
    amp[9:12] = np.array([0.0, 0.0, -45.0])
    # Remaining waters: alternating y kicks per rigid water group
    for w in range(2, n_waters):
        base = 6 + 3 * w
        sign = 1.0 if (w % 2 == 0) else -1.0
        amp[base : base + 3] = np.array([0.0, 15.0 * sign, 0.0])
    return amp


def _sin2_force(amplitudes: np.ndarray, step_idx: int, n_steps: int = 12) -> np.ndarray:
    """F_ext(n) = A * sin^2(pi * n / 12)."""
    return amplitudes * (math.sin(math.pi * float(step_idx) / float(n_steps)) ** 2)


def _assert_constraints_satisfied(
    pos: np.ndarray,
    box_len: float,
    water_idx: np.ndarray,
    rattle_pair: tuple[int, int] = (4, 5),
    rattle_len: float = 1.50,
    tol: float = 1e-4,
) -> None:
    """Verify TIP3P SETTLE and solute RATTLE bond lengths under minimum-image PBC."""
    def _mic_dist(a: np.ndarray, b: np.ndarray) -> float:
        d = a - b
        d = d - box_len * np.round(d / box_len)
        return float(np.linalg.norm(d))

    d_rattle = _mic_dist(pos[rattle_pair[0]], pos[rattle_pair[1]])
    assert abs(d_rattle - rattle_len) < tol, f"RATTLE bond drifted: {d_rattle:.6f} != {rattle_len}"
    for o_i, h1_i, h2_i in water_idx:
        d_oh1 = _mic_dist(pos[o_i], pos[h1_i])
        d_oh2 = _mic_dist(pos[o_i], pos[h2_i])
        d_hh = _mic_dist(pos[h1_i], pos[h2_i])
        assert abs(d_oh1 - _TIP3P_ROH) < tol, f"Water OH1 drifted: {d_oh1:.6f}"
        assert abs(d_oh2 - _TIP3P_ROH) < tol, f"Water OH2 drifted: {d_oh2:.6f}"
        assert abs(d_hh - _TIP3P_RHH) < tol, f"Water HH drifted: {d_hh:.6f}"


def _build_morton_tiled_force_fn(bundle: Any, *, pme_grid_points: int = 32):
    """Return (init_tp, maybe_rebuild_tp, eval_force_fn) for Prolix Morton tile-pairs + SPME."""
    n_act = int(np.asarray(bundle.n_atoms))
    n_pad_bundle = int(bundle.positions.shape[0])
    n_act_blocks = max(1, (n_act + 31) // 32)
    n_act_pad = n_act_blocks * 32
    pad_tail = n_act_pad - n_act
    box_len = float(np.asarray(bundle.box[0, 0]))
    box_vec = jnp.diag(bundle.box).astype(jnp.float32)
    cutoff = float(np.asarray(bundle.cutoff_distance))
    pme_alpha = float(np.asarray(bundle.pme_alpha))
    interpret = not _triton_gpu_available()

    dedup = precompute_dedup_excl_edges(
        bundle.excl_dense_indices,
        bundle.excl_dense_scales_vdw,
        bundle.excl_dense_scales_elec,
        n_act,
    )
    max_pairs = estimate_max_tile_pairs(n_act_blocks, cutoff=cutoff, skin=0.5)
    n_bonds = int(np.asarray(bundle.n_bonds))
    n_angles = int(np.asarray(bundle.n_angles))
    n_dihs = int(np.asarray(bundle.n_dihedrals))
    bbufs = prepare_fused_bonded_buffers(
        1,
        bonds=bundle.bond_idx[:n_bonds],
        bond_params=bundle.bond_params[:n_bonds],
        bond_mask=bundle.bond_mask[:n_bonds].astype(jnp.float32),
        angles=bundle.angle_idx[:n_angles],
        angle_params=bundle.angle_params[:n_angles],
        angle_mask=bundle.angle_mask[:n_angles].astype(jnp.float32),
        dihedrals=bundle.dihedral_idx[:n_dihs],
        dihedral_params=bundle.dihedral_params[:n_dihs, :3],
        dihedral_mask=bundle.dihedral_mask[:n_dihs].astype(jnp.float32),
    )
    spme_force_fn = make_spme_energy_fn(
        box_size=box_vec,
        alpha=pme_alpha,
        grid_spacing=box_len / float(pme_grid_points),
        grid_dims=(pme_grid_points, pme_grid_points, pme_grid_points),
        use_pallas_pme=False,
        n_atoms=n_pad_bundle,
        return_forces=True,
    )

    def build_tp(pos_full: jax.Array, skin: float):
        return pallas_build_morton_tile_pairs_gpu(
            pos_full[:n_act].astype(jnp.float32),
            bundle.charges[:n_act].astype(jnp.float32),
            bundle.sigmas[:n_act].astype(jnp.float32),
            bundle.epsilons[:n_act].astype(jnp.float32),
            bundle.atom_mask[:n_act].astype(jnp.bool_),
            box_vec,
            dedup,
            n_act=n_act,
            max_pairs=max_pairs,
            cutoff=cutoff,
            skin=skin,
            host_min_box=box_len,
            interpret=interpret,
        )

    def eval_forces(pos_full: jax.Array, *, tp_state: Any, ext_force: jax.Array | None = None) -> jax.Array:
        pos_act = pos_full[:n_act].astype(jnp.float32)
        if pad_tail > 0:
            pos_act = jnp.pad(pos_act, ((0, pad_tail), (0, 0)))
        pos_m = pos_act[tp_state.perm[0]]
        _, fx_m, fy_m, fz_m = _pallas_bonded_and_tile_pairs_soa(
            1,
            pos_m[:, 0],
            pos_m[:, 1],
            pos_m[:, 2],
            tp_state.q_m[0],
            tp_state.sig_m[0],
            tp_state.eps_m[0],
            tp_state.mask_m[0],
            tp_state.inv_perm[0],
            tp_state.pair_ti[0],
            tp_state.pair_tj[0],
            tp_state.excl_full_bits.reshape(max_pairs * 32),
            tp_state.excl_14_bits.reshape(max_pairs * 32),
            tp_state.n_valid_pairs.reshape(1),
            box_vec,
            jnp.ones((1,), dtype=jnp.float32),
            bbufs,
            n_act=n_act,
            n_act_blocks=n_act_blocks,
            max_pairs=max_pairs,
            pme_alpha=pme_alpha,
            cutoff=cutoff,
            lj_switch_width=0.0,
            include_pme_excl_erf=True,
            scale_14_vdw=dedup.scale_14_vdw,
            scale_14_elec=dedup.scale_14_elec,
            compute_energy=False,
            interpret=interpret,
        )
        f_m = jnp.stack([fx_m, fy_m, fz_m], axis=-1)
        f_canon_act = f_m[tp_state.inv_perm[0]][:n_act]
        f_dir = jnp.zeros((n_pad_bundle, 3), dtype=jnp.float32).at[:n_act].set(f_canon_act)
        f_rec = spme_force_fn(
            pos_full.astype(jnp.float32),
            bundle.charges.astype(jnp.float32),
            bundle.atom_mask,
        )
        f_tot = (f_dir + f_rec) * bundle.atom_mask[:, None]
        if ext_force is not None:
            f_tot = f_tot + ext_force.astype(f_tot.dtype) * bundle.atom_mask[:, None]
        return f_tot

    return build_tp, eval_forces


@pytest.mark.fast
def test_sin2_12step_constraint_group_tiled_and_nl_parity():
    """12-step sin^2(pi*n/12) constraint-group applied-force parity across rebuild boundary.

    Compares Prolix's fast Morton tile-pair kernel and JAX-MD NeighborList path against the
    pure-JAX dense reference, verifying displacement-triggered rebuilds and stale-list rejection.
    """
    n_waters = 16
    box_len = 28.0
    cutoff = 7.5
    # Keep skin (0.20 A) above single-step closing displacement at dt=1.5 fs so opposing
    # waters cannot cross inside cutoff mid-step before NeighborList rebuilds.
    skin = 0.20
    n_steps = 12
    dt_fs = 1.5
    dt_akma = dt_fs / float(AKMA_TIME_UNIT_FS)

    bundle = _make_solute_water_sin2_bundle(
        n_waters=n_waters,
        box_len=box_len,
        cutoff=cutoff,
        pme_alpha=0.34,
        water01_dz=7.75,
        seed=4022,
    )
    n_act = int(np.asarray(bundle.n_atoms))
    n_pad = int(bundle.positions.shape[0])
    box_vec = jnp.diag(bundle.box).astype(jnp.float32)
    disp_fn, shift_fn = displacement_fn_for_bundle(bundle)
    masses = bundle.masses
    wi = water_indices_for_integration(bundle)
    wm = bundle.water_mask[:n_waters]
    constraints = (bundle.constraint_pairs, bundle.constraint_lengths, bundle.constraint_mask)
    solute_mask = np.zeros((n_act,), dtype=bool)
    solute_mask[:6] = True

    amp_np = _constraint_group_amplitudes(n_pad, n_waters)
    amp_np[4:6, 0] = 42.0

    # 1. Pure-JAX dense reference
    e_dense_fn = energy_fn_from_bundle(
        bundle,
        pme_grid_points=32,
        use_pallas=False,
        use_pallas_pme=False,
        use_dispersion_correction=False,
    )

    def dense_force_fn(pos: jax.Array, *, ext_force: jax.Array | None = None) -> jax.Array:
        f = -jax.grad(e_dense_fn)(pos) * bundle.atom_mask[:, None]
        if ext_force is not None:
            f = f + ext_force.astype(f.dtype) * bundle.atom_mask[:, None]
        return f

    init_ref, apply_ref = settle.settle_langevin(
        dense_force_fn,
        shift_fn,
        dt=dt_akma,
        kT=0.0,
        gamma=0.0,
        mass=masses,
        water_indices=wi,
        water_mask=wm,
        atom_mask=bundle.atom_mask,
        box=box_vec,
        constraints=constraints,
        is_force_shaped=True,
        use_pallas=False,
    )

    # 2. Fast Morton tile-pair + SPME path
    build_tp, eval_tp_forces = _build_morton_tiled_force_fn(bundle, pme_grid_points=32)
    tp_state = build_tp(bundle.positions, skin)

    init_tp, apply_tp = settle.settle_langevin(
        eval_tp_forces,
        shift_fn,
        dt=dt_akma,
        kT=0.0,
        gamma=0.0,
        mass=masses,
        water_indices=wi,
        water_mask=wm,
        atom_mask=bundle.atom_mask,
        box=box_vec,
        constraints=constraints,
        is_force_shaped=True,
        use_pallas=False,
    )

    # 3. JAX-MD NeighborList path
    sys_nl_base = physics_system_from_bundle(
        bundle, bundle.positions, pme_grid_points=32, build_dense_exclusions=False
    )
    neighbor_fn = partition.neighbor_list(
        disp_fn, box_vec, r_cutoff=cutoff, dr_threshold=skin, capacity_multiplier=2.0
    )
    nbr0 = neighbor_fn.allocate(bundle.positions)
    nbr_state = nbr0

    def nl_force_fn(
        pos: jax.Array, *, neighbor: Any, ext_force: jax.Array | None = None
    ) -> jax.Array:
        f = (
            -jax.grad(
                lambda r: single_padded_energy(
                    sys_nl_base.replace(positions=r),
                    disp_fn,
                    implicit_solvent=False,
                    neighbor=neighbor,
                    use_pallas=False,
                    use_pallas_pme=False,
                    use_dispersion_correction=False,
                )
            )(pos)
            * bundle.atom_mask[:, None]
        )
        if ext_force is not None:
            f = f + ext_force.astype(f.dtype) * bundle.atom_mask[:, None]
        return f

    init_nl, apply_nl = settle.settle_langevin(
        nl_force_fn,
        shift_fn,
        dt=dt_akma,
        kT=0.0,
        gamma=0.0,
        mass=masses,
        water_indices=wi,
        water_mask=wm,
        atom_mask=bundle.atom_mask,
        box=box_vec,
        constraints=constraints,
        is_force_shaped=True,
        use_pallas=False,
    )

    key = jax.random.PRNGKey(4022)
    z_ext = jnp.zeros((n_pad, 3), dtype=jnp.float32)
    st_ref = init_ref(key, bundle.positions, ext_force=z_ext)
    st_tp = init_tp(key, bundle.positions, tp_state=tp_state, ext_force=z_ext)
    st_nl = init_nl(key, bundle.positions, neighbor=nbr_state, ext_force=z_ext)

    n_tp_rebuilds = 0
    n_nl_rebuilds = 0
    half_skin = 0.5 * skin
    half_skin_sq = half_skin * half_skin
    box_np = np.asarray(box_vec, dtype=np.float64)

    for n in range(n_steps):
        f_ext_n = jnp.asarray(_sin2_force(amp_np, n, n_steps=n_steps), dtype=jnp.float32)

        # Skin-based displacement check for Morton tile-pairs (matches EnsemblePlan._check_and_rebuild)
        dr_tp = np.asarray(st_tp.positions[:n_act], dtype=np.float64) - np.asarray(
            tp_state.ref_positions[0, :n_act], dtype=np.float64
        )
        dr_tp = dr_tp - box_np[None, :] * np.round(dr_tp / box_np[None, :])
        max_dr_tp_sq = float(np.max(np.sum(dr_tp * dr_tp, axis=-1)))
        if max_dr_tp_sq > half_skin_sq:
            tp_state = build_tp(st_tp.positions, skin)
            n_tp_rebuilds += 1

        # NeighborList update across rebuild boundary
        prev_ref_pos = np.asarray(nbr_state.reference_position[:n_act])
        nbr_state = neighbor_fn.update(st_nl.positions, nbr_state)
        assert not bool(nbr_state.did_buffer_overflow), f"NeighborList overflowed at step {n}"
        if not np.allclose(np.asarray(nbr_state.reference_position[:n_act]), prev_ref_pos, atol=1e-6):
            n_nl_rebuilds += 1

        st_ref = apply_ref(st_ref, ext_force=f_ext_n)
        st_tp = apply_tp(st_tp, tp_state=tp_state, ext_force=f_ext_n)
        st_nl = apply_nl(st_nl, neighbor=nbr_state, ext_force=f_ext_n)

    # Verify rebuild boundary was genuinely crossed
    assert n_tp_rebuilds >= 1, "Expected at least one Morton tile-pair rebuild over 12 steps"
    assert n_nl_rebuilds >= 1, "Expected at least one displacement-triggered NeighborList rebuild"

    pos0 = np.asarray(bundle.positions[:n_act], dtype=np.float64)
    pos_ref = np.asarray(st_ref.positions[:n_act], dtype=np.float64)
    pos_tp = np.asarray(st_tp.positions[:n_act], dtype=np.float64)
    pos_nl = np.asarray(st_nl.positions[:n_act], dtype=np.float64)

    assert np.all(np.isfinite(pos_ref))
    assert np.all(np.isfinite(pos_tp))
    assert np.all(np.isfinite(pos_nl))

    # Water 0 and Water 1 crossed from 7.75 A (outside cutoff+skin) into < 7.50 A cutoff
    dz_01 = pos_ref[6, 2] - pos_ref[9, 2]
    dz_01_mic = abs(dz_01 - box_len * round(dz_01 / box_len))
    assert dz_01_mic < cutoff, f"Expected Water 0-1 to cross inside cutoff={cutoff}, got {dz_01_mic:.4f}"

    # Verify constraints did not cancel the per-group sin^2 kick and bond lengths remain exact
    wi_np = np.asarray(wi, dtype=np.int32)
    _assert_constraints_satisfied(pos_ref, box_len, wi_np)
    _assert_constraints_satisfied(pos_tp, box_len, wi_np)
    _assert_constraints_satisfied(pos_nl, box_len, wi_np)

    # Check net displacements of Water 0 (+z), Water 1 (-z), and RATTLE pair 4-5 (+x)
    assert pos_tp[6, 2] - pos0[6, 2] > 0.10, "Water 0 +z kick was suppressed"
    assert pos_tp[9, 2] - pos0[9, 2] < -0.10, "Water 1 -z kick was suppressed"
    assert 0.5 * ((pos_tp[4, 0] - pos0[4, 0]) + (pos_tp[5, 0] - pos0[5, 0])) > 0.10, (
        "Solute RATTLE (4, 5) +x kick was suppressed"
    )

    # Trajectory coordinate & momentum parity across all 12 steps:
    # Tile-pairs and NeighborList share exact cutoff=7.5 A and agree strictly; dense
    # `_coulomb_energy_masked` does not apply cutoff in PME mode, leaving erfc(0.34*7.5)~3e-4 tail.
    dv_tp_nl = pos_tp - pos_nl
    dv_tp_nl = dv_tp_nl - box_len * np.round(dv_tp_nl / box_len)
    np.testing.assert_allclose(dv_tp_nl, 0.0, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(st_tp.momentum[:n_act]), np.asarray(st_nl.momentum[:n_act]), rtol=5e-4, atol=5e-3
    )

    dv_tp = pos_tp - pos_ref
    dv_tp = dv_tp - box_len * np.round(dv_tp / box_len)
    dv_nl = pos_nl - pos_ref
    dv_nl = dv_nl - box_len * np.round(dv_nl / box_len)
    np.testing.assert_allclose(dv_tp, 0.0, atol=1e-3)
    np.testing.assert_allclose(dv_nl, 0.0, atol=1e-3)
    np.testing.assert_allclose(
        np.asarray(st_tp.momentum[:n_act]), np.asarray(st_ref.momentum[:n_act]), rtol=2e-3, atol=2e-2
    )

    # Force parity at step 12 (with rebuilt lists) via compute_subgroup_force_parity
    f_ref_12 = np.asarray(dense_force_fn(st_ref.positions)[:n_act], dtype=np.float64)
    f_tp_12 = np.asarray(eval_tp_forces(st_ref.positions, tp_state=tp_state)[:n_act], dtype=np.float64)
    f_nl_12 = np.asarray(nl_force_fn(st_ref.positions, neighbor=nbr_state)[:n_act], dtype=np.float64)

    tp_vs_nl_metrics = compute_subgroup_force_parity(f_tp_12, f_nl_12, solute_mask=solute_mask)
    assert tp_vs_nl_metrics["force_all_rel_rms_err"] < 1e-4, f"metrics={tp_vs_nl_metrics}"
    assert tp_vs_nl_metrics["force_solute_rel_rms_err"] < 1e-4, f"metrics={tp_vs_nl_metrics}"

    tp_metrics = compute_subgroup_force_parity(f_tp_12, f_ref_12, solute_mask=solute_mask)
    nl_metrics = compute_subgroup_force_parity(f_nl_12, f_ref_12, solute_mask=solute_mask)
    assert tp_metrics["force_all_rel_rms_err"] < 2e-3, f"metrics={tp_metrics}"
    assert tp_metrics["force_solute_rel_rms_err"] < 2e-3, f"metrics={tp_metrics}"
    assert nl_metrics["force_all_rel_rms_err"] < 2e-3, f"metrics={nl_metrics}"
    assert nl_metrics["force_solute_rel_rms_err"] < 2e-3, f"metrics={nl_metrics}"

    # Negative control: stale un-rebuilt nbr0 misses the newly entered Water 0-1 pair
    f_stale_12 = np.asarray(nl_force_fn(st_ref.positions, neighbor=nbr0)[:n_act], dtype=np.float64)
    stale_err_w01 = float(np.max(np.abs(f_stale_12[6:12] - f_nl_12[6:12])))
    rebuilt_err_w01 = float(np.max(np.abs(f_tp_12[6:12] - f_nl_12[6:12])))
    assert stale_err_w01 > max(5e-3, 10.0 * rebuilt_err_w01), (
        f"Stale neighbor list did not fail as expected: stale={stale_err_w01:.3e}, "
        f"rebuilt={rebuilt_err_w01:.3e}"
    )


@pytest.mark.openmm
def test_sin2_12step_openmm_custom_external_force_parity():
    """OpenMM-gated 12-step sin^2(pi*n/12) applied-force parity (skips cleanly if openmm missing)."""
    openmm = pytest.importorskip("openmm")
    from openmm import unit as omm_unit

    n_waters = 16
    box_len = 28.0
    cutoff = 7.5
    pme_alpha = 0.34
    pme_grid = 64
    n_steps = 12
    dt_fs = 1.0
    dt_akma = dt_fs / float(AKMA_TIME_UNIT_FS)

    bundle = _make_solute_water_sin2_bundle(
        n_waters=n_waters, box_len=box_len, cutoff=cutoff, pme_alpha=pme_alpha, seed=4022
    )
    n_act = int(np.asarray(bundle.n_atoms))
    n_pad = int(bundle.positions.shape[0])
    pos0 = np.asarray(active_positions(bundle), dtype=np.float64)
    amp_np = _constraint_group_amplitudes(n_pad, n_waters)
    solute_mask = np.zeros((n_act,), dtype=bool)
    solute_mask[:6] = True

    # Build matching OpenMM System
    omm_sys = openmm.System()
    box_nm = box_len / 10.0
    omm_sys.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_nm, 0.0, 0.0),
        openmm.Vec3(0.0, box_nm, 0.0),
        openmm.Vec3(0.0, 0.0, box_nm),
    )
    masses_act = np.asarray(bundle.masses[:n_act], dtype=np.float64)
    for m_i in masses_act:
        omm_sys.addParticle(float(m_i))

    # Constraints: solute (4, 5) + rigid TIP3P waters
    omm_sys.addConstraint(4, 5, 1.50 / 10.0)
    wi_np = np.asarray(water_indices_for_integration(bundle), dtype=np.int32)
    for o_i, h1_i, h2_i in wi_np:
        omm_sys.addConstraint(int(o_i), int(h1_i), _TIP3P_ROH / 10.0)
        omm_sys.addConstraint(int(o_i), int(h2_i), _TIP3P_ROH / 10.0)
        omm_sys.addConstraint(int(h1_i), int(h2_i), _TIP3P_RHH / 10.0)

    # Bonded forces
    bond_f = openmm.HarmonicBondForce()
    bond_f.setUsesPeriodicBoundaryConditions(True)
    for i in range(int(np.asarray(bundle.n_bonds))):
        a, b = [int(x) for x in bundle.bond_idx[i]]
        r0_a, k_akma = [float(x) for x in bundle.bond_params[i]]
        bond_f.addBond(a, b, r0_a / 10.0, k_akma * 418.4)
    omm_sys.addForce(bond_f)

    angle_f = openmm.HarmonicAngleForce()
    angle_f.setUsesPeriodicBoundaryConditions(True)
    for i in range(int(np.asarray(bundle.n_angles))):
        a, b, c = [int(x) for x in bundle.angle_idx[i]]
        th0, k_akma = [float(x) for x in bundle.angle_params[i]]
        angle_f.addAngle(a, b, c, th0, k_akma * 4.184)
    omm_sys.addForce(angle_f)

    tor_f = openmm.PeriodicTorsionForce()
    tor_f.setUsesPeriodicBoundaryConditions(True)
    for i in range(int(np.asarray(bundle.n_dihedrals))):
        a, b, c, d = [int(x) for x in bundle.dihedral_idx[i]]
        per, phase, k_akma = [float(x) for x in bundle.dihedral_params[i, :3]]
        tor_f.addTorsion(a, b, c, d, round(per), phase, k_akma * 4.184)
    omm_sys.addForce(tor_f)

    nb_f = openmm.NonbondedForce()
    nb_f.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb_f.setCutoffDistance(cutoff / 10.0)
    nb_f.setPMEParameters(pme_alpha * 10.0, pme_grid, pme_grid, pme_grid)
    nb_f.setUseDispersionCorrection(False)
    for i in range(n_act):
        q_i = float(bundle.charges[i])
        sig_nm = float(bundle.sigmas[i]) / 10.0
        eps_kj = float(bundle.epsilons[i]) * 4.184
        nb_f.addParticle(q_i, sig_nm, eps_kj)
    # Solute 1-2, 1-3 exclusions + 1-4 exceptions + water exclusions
    sol_12_13 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 2), (1, 3), (2, 4), (3, 5)]
    for u, v in sol_12_13:
        nb_f.addException(u, v, 0.0, 0.1, 0.0)
    for u, v in ((0, 3), (1, 4), (2, 5)):
        q_prod = float(bundle.charges[u]) * float(bundle.charges[v]) / 1.2
        sig_14 = 0.5 * (float(bundle.sigmas[u]) + float(bundle.sigmas[v])) / 10.0
        eps_14 = 0.5 * math.sqrt(float(bundle.epsilons[u]) * float(bundle.epsilons[v])) * 4.184
        nb_f.addException(u, v, q_prod, sig_14, eps_14)
    for o_i, h1_i, h2_i in wi_np:
        for u, v in ((int(o_i), int(h1_i)), (int(o_i), int(h2_i)), (int(h1_i), int(h2_i))):
            nb_f.addException(u, v, 0.0, 0.1, 0.0)
    omm_sys.addForce(nb_f)

    # CustomExternalForce for F_ext(n) = A_g * sin^2(pi * n / 12)
    ext_f = openmm.CustomExternalForce("-amp * (ax*x + ay*y + az*z)")
    ext_f.addGlobalParameter("amp", 0.0)
    ext_f.addPerParticleParameter("ax")
    ext_f.addPerParticleParameter("ay")
    ext_f.addPerParticleParameter("az")
    for i in range(n_act):
        ext_f.addParticle(
            i,
            [float(amp_np[i, 0] * 41.84), float(amp_np[i, 1] * 41.84), float(amp_np[i, 2] * 41.84)],
        )
    omm_sys.addForce(ext_f)

    integrator = openmm.CustomIntegrator(dt_fs * omm_unit.femtoseconds)
    integrator.addGlobalVariable("amp_curr", 0.0)
    integrator.addGlobalVariable("amp_next", 0.0)
    integrator.addPerDofVariable("x_old", 0.0)
    integrator.addUpdateContextState()
    integrator.addComputeGlobal("amp", "amp_curr")
    integrator.addComputePerDof("v", "v + 0.5*dt*f/m")
    integrator.addComputePerDof("x_old", "x")
    integrator.addComputePerDof("x", "x + dt*v")
    integrator.addConstrainPositions()
    integrator.addComputePerDof("v", "(x - x_old)/dt")
    integrator.addComputeGlobal("amp", "amp_next")
    integrator.addComputePerDof("v", "v + 0.5*dt*f/m")
    integrator.addConstrainVelocities()
    platform = openmm.Platform.getPlatformByName("Reference")
    ctx = openmm.Context(omm_sys, integrator, platform)
    ctx.setPositions([openmm.Vec3(pos0[i, 0] / 10.0, pos0[i, 1] / 10.0, pos0[i, 2] / 10.0) for i in range(n_act)])
    ctx.setVelocities([openmm.Vec3(0.0, 0.0, 0.0) for _ in range(n_act)])

    # Check step-0 (amp=0) and peak (amp=1) forces against Prolix Morton tile-pairs + SPME
    build_tp, eval_tp_forces = _build_morton_tiled_force_fn(bundle, pme_grid_points=pme_grid)
    tp_state = build_tp(bundle.positions, skin=0.08)

    for step_probe in (0, 6):
        amp_val = math.sin(math.pi * float(step_probe) / float(n_steps)) ** 2
        ctx.setParameter("amp", amp_val)
        f_omm = np.asarray(
            ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
                omm_unit.kilocalories_per_mole / omm_unit.angstrom
            ),
            dtype=np.float64,
        )
        f_ext_j = jnp.asarray(_sin2_force(amp_np, step_probe, n_steps=n_steps), dtype=jnp.float32)
        f_prolix = np.asarray(
            eval_tp_forces(bundle.positions, tp_state=tp_state, ext_force=f_ext_j)[:n_act], dtype=np.float64
        )
        metrics = compute_subgroup_force_parity(f_prolix, f_omm, solute_mask=solute_mask)
        assert metrics["force_all_rel_rms_err"] < 1e-3, f"step={step_probe} metrics={metrics}"
        assert metrics["force_solute_rel_rms_err"] < 1e-3, f"step={step_probe} metrics={metrics}"
        assert metrics["force_solvent_rel_rms_err"] < 1e-3, f"step={step_probe} metrics={metrics}"

    # Run 12-step trajectory on both engines
    _, shift_fn = displacement_fn_for_bundle(bundle)
    box_vec = jnp.diag(bundle.box).astype(jnp.float32)
    init_tp, apply_tp = settle.settle_langevin(
        eval_tp_forces,
        shift_fn,
        dt=dt_akma,
        kT=0.0,
        gamma=0.0,
        mass=bundle.masses,
        water_indices=water_indices_for_integration(bundle),
        water_mask=bundle.water_mask[:n_waters],
        atom_mask=bundle.atom_mask,
        box=box_vec,
        constraints=(bundle.constraint_pairs, bundle.constraint_lengths, bundle.constraint_mask),
        is_force_shaped=True,
        use_pallas=False,
    )
    st_tp = init_tp(
        jax.random.PRNGKey(0),
        bundle.positions,
        tp_state=tp_state,
        ext_force=jnp.zeros((n_pad, 3), dtype=jnp.float32),
    )

    skin = 0.08
    half_skin_sq = (0.5 * skin) ** 2
    box_np = np.asarray(box_vec, dtype=np.float64)
    for n in range(n_steps):
        amp_curr = math.sin(math.pi * float(n) / float(n_steps)) ** 2
        amp_next = math.sin(math.pi * float(n + 1) / float(n_steps)) ** 2
        integrator.setGlobalVariableByName("amp_curr", amp_curr)
        integrator.setGlobalVariableByName("amp_next", amp_next)
        integrator.step(1)

        dr_tp = np.asarray(st_tp.positions[:n_act], dtype=np.float64) - np.asarray(
            tp_state.ref_positions[0, :n_act], dtype=np.float64
        )
        dr_tp = dr_tp - box_np[None, :] * np.round(dr_tp / box_np[None, :])
        if float(np.max(np.sum(dr_tp * dr_tp, axis=-1))) > half_skin_sq or n == 6:
            tp_state = build_tp(st_tp.positions, skin=skin)
        f_ext_next = jnp.asarray(_sin2_force(amp_np, n + 1, n_steps=n_steps), dtype=jnp.float32)
        st_tp = apply_tp(st_tp, tp_state=tp_state, ext_force=f_ext_next)

    pos_omm_12 = np.asarray(
        ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(omm_unit.angstrom),
        dtype=np.float64,
    )
    pos_tp_12 = np.asarray(st_tp.positions[:n_act], dtype=np.float64)
    assert np.all(np.isfinite(pos_omm_12))
    assert np.all(np.isfinite(pos_tp_12))
    _assert_constraints_satisfied(pos_omm_12, box_len, wi_np)
    _assert_constraints_satisfied(pos_tp_12, box_len, wi_np)

    # Matching constraint-group COM displacement signs and trajectory RMSD (Velocity-Verlet vs Leapfrog O(dt^2))
    assert (pos_omm_12[6, 2] - pos0[6, 2]) > 0.02 and (pos_tp_12[6, 2] - pos0[6, 2]) > 0.02
    assert (pos_omm_12[9, 2] - pos0[9, 2]) < -0.02 and (pos_tp_12[9, 2] - pos0[9, 2]) < -0.02
    dv_12 = pos_tp_12 - pos_omm_12
    dv_12 = dv_12 - box_len * np.round(dv_12 / box_len)
    rmsd_12 = float(np.sqrt(np.mean(np.sum(dv_12 * dv_12, axis=-1))))
    assert rmsd_12 < 1e-2, f"12-step OpenMM vs Prolix RMSD={rmsd_12:.4e} A exceeds 1e-2 A"


@pytest.mark.fast
def test_per_term_and_solute_anti_dilution_force_parity():
    """Per-term (bonded, lj, coulomb) and solute-vs-solvent anti-dilution force parity."""
    n_waters = 16
    box_len = 28.0
    cutoff = 9.0
    pme_alpha = 0.38
    pme_grid = 48

    bundle = _make_solute_water_sin2_bundle(
        n_waters=n_waters, box_len=box_len, cutoff=cutoff, pme_alpha=pme_alpha, seed=4023
    )
    n_act = int(np.asarray(bundle.n_atoms))
    n_pad = int(bundle.positions.shape[0])
    pos = bundle.positions
    box_vec = jnp.diag(bundle.box).astype(jnp.float32)
    disp_fn, _ = displacement_fn_for_bundle(bundle)
    interpret = not _triton_gpu_available()

    solute_mask = np.zeros((n_act,), dtype=bool)
    solute_mask[:6] = True

    # Candidate per-term forces (Prolix Pallas / Morton tile-pairs + SPME)
    dedup = precompute_dedup_excl_edges(
        bundle.excl_dense_indices, bundle.excl_dense_scales_vdw, bundle.excl_dense_scales_elec, n_act
    )
    n_act_blocks = max(1, (n_act + 31) // 32)
    n_act_pad = n_act_blocks * 32
    max_pairs = estimate_max_tile_pairs(n_act_blocks, cutoff=cutoff, skin=0.5)
    tp = pallas_build_morton_tile_pairs_gpu(
        pos[:n_act].astype(jnp.float32),
        bundle.charges[:n_act].astype(jnp.float32),
        bundle.sigmas[:n_act].astype(jnp.float32),
        bundle.epsilons[:n_act].astype(jnp.float32),
        bundle.atom_mask[:n_act].astype(jnp.bool_),
        box_vec,
        dedup,
        n_act=n_act,
        max_pairs=max_pairs,
        cutoff=cutoff,
        skin=0.5,
        host_min_box=box_len,
        interpret=interpret,
    )
    nv = int(np.asarray(tp.n_valid_pairs[0]))
    tp_nl = (
        jnp.stack([tp.pair_ti[0, :nv], tp.pair_tj[0, :nv]], axis=-1),
        tp.excl_full_bits[0, :nv],
        tp.excl_14_bits[0, :nv],
    )
    pos_m = jnp.pad(pos[:n_act].astype(jnp.float32), ((0, n_act_pad - n_act), (0, 0)))[tp.perm[0]]
    inv_perm = tp.inv_perm[0]

    # 1) Bonded force (Pallas vs pure-JAX reference)
    f_bonded_cand = np.asarray(
        -jax.grad(bonded_energy_fn_from_bundle(bundle, use_pallas=True))(pos)[:n_act], dtype=np.float64
    )
    f_bonded_ref = np.asarray(
        -jax.grad(bonded_energy_fn_from_bundle(bundle, use_pallas=False))(pos)[:n_act], dtype=np.float64
    )

    # 2) LJ force (Morton tile-pairs with zero charges vs dense _lj_energy_masked)
    _, f_lj_m = pallas_nonbonded_tile_pairs(
        pos_m,
        jnp.zeros_like(tp.q_m[0]),
        tp.sig_m[0],
        tp.eps_m[0],
        tp_nl,
        atom_mask=tp.mask_m[0],
        box=box_vec,
        pme_alpha=0.0,
        cutoff=cutoff,
        include_pme_excl_erf=False,
        scale_14_vdw=dedup.scale_14_vdw,
        scale_14_elec=dedup.scale_14_elec,
        return_forces=True,
        interpret=interpret,
    )
    f_lj_cand = np.asarray(f_lj_m[inv_perm][:n_act], dtype=np.float64)

    sys_ref = physics_system_from_bundle(bundle, pos, pme_grid_points=pme_grid, build_dense_exclusions=True)
    f_lj_ref = np.asarray(
        -jax.grad(
            lambda r: _lj_energy_masked(
                r,
                sys_ref.sigmas,
                sys_ref.epsilons,
                sys_ref.atom_mask,
                disp_fn,
                excl_scale_vdw=sys_ref.dense_excl_scale_vdw,
                cutoff=cutoff,
            )
        )(pos)[:n_act],
        dtype=np.float64,
    )

    # 3) Coulomb force (Morton direct Ewald + SPME reciprocal vs dense Coulomb + exclusion erf + SPME)
    _, f_coul_dir_m = pallas_nonbonded_tile_pairs(
        pos_m,
        tp.q_m[0],
        tp.sig_m[0],
        jnp.zeros_like(tp.eps_m[0]),
        tp_nl,
        atom_mask=tp.mask_m[0],
        box=box_vec,
        pme_alpha=pme_alpha,
        cutoff=cutoff,
        include_pme_excl_erf=True,
        scale_14_vdw=dedup.scale_14_vdw,
        scale_14_elec=dedup.scale_14_elec,
        return_forces=True,
        interpret=interpret,
    )
    spme_force_fn = make_spme_energy_fn(
        box_size=box_vec,
        alpha=pme_alpha,
        grid_spacing=box_len / float(pme_grid),
        grid_dims=(pme_grid, pme_grid, pme_grid),
        use_pallas_pme=False,
        n_atoms=n_pad,
        return_forces=True,
    )
    f_coul_rec = np.asarray(
        spme_force_fn(pos.astype(jnp.float32), bundle.charges.astype(jnp.float32), bundle.atom_mask)[:n_act],
        dtype=np.float64,
    )
    f_coul_cand = np.asarray(f_coul_dir_m[inv_perm][:n_act], dtype=np.float64) + f_coul_rec

    spme_e_ref = make_spme_energy_fn(
        box_size=box_vec,
        alpha=pme_alpha,
        grid_spacing=box_len / float(pme_grid),
        grid_dims=(pme_grid, pme_grid, pme_grid),
        use_pallas_pme=False,
        n_atoms=n_pad,
        return_forces=False,
    )

    def _dense_coul_total_e(r: jax.Array) -> jax.Array:
        e_dir = _coulomb_energy_masked(
            r,
            sys_ref.charges,
            sys_ref.atom_mask,
            disp_fn,
            excl_scale_elec=sys_ref.dense_excl_scale_elec,
            pme_alpha=pme_alpha,
            electrostatic_method="pme",
            cutoff=cutoff,
        )
        assert sys_ref.excl_pair_indices is not None
        assert sys_ref.excl_pair_scales_elec is not None
        e_ex = _pme_exclusion_correction_from_pairs(
            r,
            disp_fn,
            sys_ref.excl_pair_indices,
            sys_ref.excl_pair_scales_elec,
            jnp.where(sys_ref.atom_mask, sys_ref.charges, jnp.float32(0.0)),
            pme_alpha,
            n_pad,
        )
        e_rec = spme_e_ref(r, sys_ref.charges, sys_ref.atom_mask)
        return e_dir + e_ex + e_rec

    f_coul_ref = np.asarray(-jax.grad(_dense_coul_total_e)(pos)[:n_act], dtype=np.float64)

    # Combined candidate vs energy_fn_from_bundle dense reference
    f_total_cand = f_bonded_cand + f_lj_cand + f_coul_cand
    e_total_ref_fn = energy_fn_from_bundle(
        bundle,
        pme_grid_points=pme_grid,
        use_pallas=False,
        use_pallas_pme=False,
        use_dispersion_correction=False,
    )
    f_total_ref = np.asarray(-jax.grad(e_total_ref_fn)(pos)[:n_act], dtype=np.float64)
    np.testing.assert_allclose(f_bonded_ref + f_lj_ref + f_coul_ref, f_total_ref, rtol=1e-5, atol=1e-5)

    # Also cross-check against fused _pallas_bonded_and_tile_pairs_soa + SPME
    _, eval_tp_forces = _build_morton_tiled_force_fn(bundle, pme_grid_points=pme_grid)
    f_fused_cand = np.asarray(eval_tp_forces(pos, tp_state=tp)[:n_act], dtype=np.float64)
    np.testing.assert_allclose(f_fused_cand, f_total_cand, rtol=1e-4, atol=2e-4)

    metrics = compute_subgroup_force_parity(
        f_total_cand,
        f_total_ref,
        solute_mask=solute_mask,
        term_forces={
            "bonded": (f_bonded_cand, f_bonded_ref),
            "lj": (f_lj_cand, f_lj_ref),
            "coulomb": (f_coul_cand, f_coul_ref),
        },
    )
    assert metrics["force_all_rel_rms_err"] < 1e-4, f"metrics={metrics}"
    assert metrics["force_solute_rel_rms_err"] < 1e-4, f"metrics={metrics}"
    assert metrics["force_solvent_rel_rms_err"] < 1e-4, f"metrics={metrics}"
    assert metrics["force_solute_max_abs_err"] < 5e-3, f"metrics={metrics}"
    assert metrics["force_term_bonded_rel_rms_err"] < 1e-4, f"metrics={metrics}"
    assert metrics["force_term_lj_rel_rms_err"] < 1e-4, f"metrics={metrics}"
    assert metrics["force_term_coulomb_rel_rms_err"] < 1e-4, f"metrics={metrics}"


@pytest.mark.fast
def test_subgroup_force_parity_anti_dilution_and_lj_isolation():
    """Verify compute_subgroup_force_parity catches solute-localized and LJ-truncated errors."""
    n_waters = 16
    box_len = 28.0
    cutoff = 7.5
    bundle = _make_solute_water_sin2_bundle(n_waters=n_waters, box_len=box_len, cutoff=cutoff, seed=4024)
    n_act = int(np.asarray(bundle.n_atoms))
    pos = bundle.positions
    disp_fn, _ = displacement_fn_for_bundle(bundle)
    sys_ref = physics_system_from_bundle(bundle, pos, pme_grid_points=32, build_dense_exclusions=True)

    solute_mask = np.zeros((n_act,), dtype=bool)
    solute_mask[:6] = True

    f_lj_exact = np.asarray(
        -jax.grad(
            lambda r: _lj_energy_masked(
                r, sys_ref.sigmas, sys_ref.epsilons, sys_ref.atom_mask, disp_fn,
                excl_scale_vdw=sys_ref.dense_excl_scale_vdw, cutoff=cutoff,
            )
        )(pos)[:n_act],
        dtype=np.float64,
    )
    # Deliberate silent LJ cutoff truncation (7.5 A -> 5.0 A) while Coulomb stays exact
    f_lj_trunc = np.asarray(
        -jax.grad(
            lambda r: _lj_energy_masked(
                r, sys_ref.sigmas, sys_ref.epsilons, sys_ref.atom_mask, disp_fn,
                excl_scale_vdw=sys_ref.dense_excl_scale_vdw, cutoff=5.0,
            )
        )(pos)[:n_act],
        dtype=np.float64,
    )
    f_coul_exact = np.asarray(
        -jax.grad(
            lambda r: _coulomb_energy_masked(
                r, sys_ref.charges, sys_ref.atom_mask, disp_fn,
                excl_scale_elec=sys_ref.dense_excl_scale_elec, pme_alpha=0.34, cutoff=cutoff,
            )
        )(pos)[:n_act],
        dtype=np.float64,
    )

    # Case 1: Solute-localized error diluted by 88.9% solvent
    f_solute_corrupt = f_coul_exact.copy()
    f_solute_corrupt[:6] += 0.50
    m_dilute = compute_subgroup_force_parity(f_solute_corrupt, f_coul_exact, solute_mask=solute_mask)
    assert m_dilute["force_solvent_rms_err"] == 0.0
    assert m_dilute["force_solute_max_abs_err"] == pytest.approx(0.50, abs=1e-9)
    assert m_dilute["force_solute_to_all_rms_ratio"] > 2.5

    # Case 2: Silent LJ cutoff truncation isolated by term_forces even when total RMS looks modest
    m_lj = compute_subgroup_force_parity(
        f_lj_trunc + f_coul_exact,
        f_lj_exact + f_coul_exact,
        solute_mask=solute_mask,
        term_forces={
            "lj": (f_lj_trunc, f_lj_exact),
            "coulomb": (f_coul_exact, f_coul_exact),
        },
    )
    assert m_lj["force_term_coulomb_rms_err"] == 0.0
    assert m_lj["force_term_lj_max_abs_err"] > 1e-3
    assert m_lj["force_term_lj_rel_rms_err"] > m_lj["force_all_rel_rms_err"]


@pytest.mark.fast
def test_npt_scr_barostat_pressure_response_and_finiteness():
    """SCR_Barostat_Step exhibits finite volume/energy, zero NaN/Inf, and right pressure-response sign."""
    bundle = _make_solute_water_sin2_bundle(n_waters=16, box_len=28.0, cutoff=7.5, seed=4025)
    n_pad = int(bundle.positions.shape[0])
    box0 = jnp.diag(bundle.box).astype(jnp.float32)
    e_fn = energy_fn_from_bundle(
        bundle, pme_grid_points=32, use_pallas=False, use_pallas_pme=False, use_dispersion_correction=True
    )
    force0 = -jax.grad(e_fn)(bundle.positions) * bundle.atom_mask[:, None]

    scr = SCR_Barostat_Step(atom_mask=bundle.atom_mask, cutoff=7.5)
    base_state = IntegratorState(
        positions=bundle.positions,
        momentum=jnp.zeros_like(bundle.positions),
        force=force0,
        mass=bundle.masses[:, None],
        rng=jax.random.PRNGKey(7),
        box=box0,
        step_count=jnp.array(0, dtype=jnp.int32),
    )
    ep = EnergyParams(
        params={
            "charges": bundle.charges,
            "sigmas": bundle.sigmas,
            "epsilons": bundle.epsilons,
        }
    )

    def _run_scr(target_p_bar: float, steps: int):
        params = IntegratorParams(
            dt=1.0 / float(AKMA_TIME_UNIT_FS),
            kT=300.0 * BOLTZMANN_KCAL,
            gamma=1.0,
            energy_params=ep,
            box=box0,
            positions_old=bundle.positions,
            target_pressure_bar=target_p_bar,
            compressibility=4.5e-5,
            tau_barostat=50.0,
        )
        def _e_at_box(r: jax.Array, bx: jax.Array) -> jax.Array:
            return e_fn(r, box=bx)

        apply_j = jax.jit(scr.apply)
        grad_pos_j = jax.jit(jax.grad(_e_at_box, argnums=0))
        st = base_state
        for _ in range(steps):
            f_cur = -grad_pos_j(st.positions, st.box) * bundle.atom_mask[:, None]
            st = apply_j(
                st.replace(force=f_cur),
                dataclasses.replace(params, positions_old=st.positions, box=st.box),
            )
        return st

    # Single-step identical-noise response sign: high P compresses relative to low P
    st_low_1 = _run_scr(1.0, 1)
    st_high_1 = _run_scr(100_000.0, 1)
    v0 = float(jnp.prod(box0))
    v_low_1 = float(jnp.prod(st_low_1.box))
    v_high_1 = float(jnp.prod(st_high_1.box))
    assert math.isfinite(v_low_1) and v_low_1 > 0.0
    assert math.isfinite(v_high_1) and v_high_1 > 0.0
    assert v_high_1 < v_low_1 <= v0 * 1.05, (
        f"Expected high P ({v_high_1:.3f}) < low P ({v_low_1:.3f}) pressure response"
    )

    # Multi-step response: finite positions/momenta/energy/box, zero NaN/Inf, V_high < V_low
    st_low_8 = _run_scr(1.0, 8)
    st_high_8 = _run_scr(100_000.0, 8)
    for st in (st_low_8, st_high_8):
        assert bool(jnp.all(jnp.isfinite(st.positions)))
        assert bool(jnp.all(jnp.isfinite(st.momentum)))
        assert bool(jnp.all(jnp.isfinite(st.box)))
        assert bool(jnp.all(st.box > 0.0))
        e_fin = float(e_fn(st.positions, box=st.box))
        assert math.isfinite(e_fin)
    assert float(jnp.prod(st_high_8.box)) < float(jnp.prod(st_low_8.box))
    # Masked padding atoms remain zero-momentum
    np.testing.assert_allclose(np.asarray(st_high_8.momentum[int(bundle.n_atoms) : n_pad]), 0.0, atol=1e-7)


@pytest.mark.fast
def test_npt_mc_barostat_dh_and_ensemble_plan_response():
    """MC barostat dH pressure-sign parity and EnsemblePlan Morton NPT stability check."""
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        bundle = _make_solute_water_sin2_bundle(
            n_waters=16, box_len=28.0, cutoff=7.5, seed=4026, dtype=jnp.float64
        )
        n_act = int(np.asarray(bundle.n_atoms))
        box_old = jnp.diag(bundle.box).astype(jnp.float64)
        v_old = jnp.prod(box_old)

        c_tail_b, c_net_q_b = _compute_morton_npt_vol_constants(
            box_b=np.asarray(box_old[None, :]),
            sig_b=bundle.sigmas[None, :n_act],
            eps_b=bundle.epsilons[None, :n_act],
            q_b=bundle.charges[None, :n_act],
            am_b=bundle.atom_mask[None, :n_act],
            cutoff=7.5,
            lj_switch_width=0.0,
            combining_rule="lorentz_berthelot",
            use_dispersion_correction=True,
            do_pme=True,
            pme_alpha=0.34,
        )
        p_low_akma = 1.0 * 1.01325 / KCAL_MOL_PER_A3_TO_BAR
        p_high_akma = 20_000.0 * 1.01325 / KCAL_MOL_PER_A3_TO_BAR
        e_old = jnp.asarray([-100.0], dtype=jnp.float64)
        e_new = jnp.asarray([-100.0], dtype=jnp.float64)
        kT = jnp.asarray([300.0 * BOLTZMANN_KCAL], dtype=jnp.float64)

        for sign_dlnv in (0.004, -0.004):
            dlnv = jnp.asarray([sign_dlnv], dtype=jnp.float64)
            v_new = v_old * jnp.exp(dlnv)
            dh_low = float(
                np.asarray(
                    _compute_mc_barostat_dh(
                        e_old, e_new, v_old[None], v_new,
                        c_tail_b=jnp.asarray(c_tail_b, dtype=jnp.float64),
                        c_net_q_b=jnp.asarray(c_net_q_b, dtype=jnp.float64),
                        p0_akma=p_low_akma,
                        n_mols=17,
                        kT=kT,
                        dlnv=dlnv,
                    )[0]
                )
            )
            dh_high = float(
                np.asarray(
                    _compute_mc_barostat_dh(
                        e_old, e_new, v_old[None], v_new,
                        c_tail_b=jnp.asarray(c_tail_b, dtype=jnp.float64),
                        c_net_q_b=jnp.asarray(c_net_q_b, dtype=jnp.float64),
                        p0_akma=p_high_akma,
                        n_mols=17,
                        kT=kT,
                        dlnv=dlnv,
                    )[0]
                )
            )
            assert math.isfinite(dh_low) and math.isfinite(dh_high)
            expected_diff = (p_high_akma - p_low_akma) * float(v_new[0] - v_old)
            np.testing.assert_allclose(dh_high - dh_low, expected_diff, rtol=1e-12, atol=1e-12)
            if sign_dlnv > 0:
                assert dh_high > dh_low, "High pressure must penalize expansion"
            else:
                assert dh_high < dh_low, "High pressure must favor compression"

        # End-to-end EnsemblePlan Morton tile-pairs NPT run at low vs high pressure
        bundle_f32 = _make_solute_water_sin2_bundle(
            n_waters=16, box_len=28.0, cutoff=7.5, seed=4026, dtype=jnp.float32
        )
        e_eval_fn = energy_fn_from_bundle(
            bundle_f32, pme_grid_points=32, use_pallas=False, use_pallas_pme=False
        )
        for p_atm in (1.0, 20_000.0):
            plan = EnsemblePlan.from_bundle(
                bundle_f32,
                use_pallas=True,
                nonbonded_engine="morton_tile_pairs",
                pressure_atm=p_atm,
                barostat_interval=1,
            )
            traj = plan.run(
                n_steps=6,
                dt=1.0,
                kT=300.0 * BOLTZMANN_KCAL,
                gamma=5.0,
                seed=4026,
                run_mode="inference",
                use_neighbor_list=True,
                nl_update_every=3,
            )
            assert not isinstance(traj, list)
            assert bool(jnp.all(jnp.isfinite(traj.positions)))
            box_fin = jnp.asarray(traj.observable_values["box"], dtype=jnp.float32)
            assert bool(jnp.all(jnp.isfinite(box_fin)))
            assert float(jnp.prod(box_fin)) > 0.0
            pos_padded = jnp.zeros_like(bundle_f32.positions).at[:n_act].set(traj.positions[0, :n_act])
            e_fin = float(e_eval_fn(pos_padded, box=box_fin))
            assert math.isfinite(e_fin)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
