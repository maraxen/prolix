"""PR 3 TDD tests: EnsemblePlan persistent barostat counter, spanning-forest unwrap,
per-replica molecule count, bundle_md pme_order forwarding, and static-array warning check.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from typing import Any

import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.api import bundle_md as bmd_mod
from prolix.api import ensemble_plan as ep_mod
from prolix.api.bundle_md import energy_fn_from_bundle, physics_system_from_bundle
from prolix.api.ensemble_plan import EnsemblePlan
from prolix.physics import neighbor_list as nl_mod
from prolix.physics.system import make_bundle_from_system
from prolix.typing import PhysicsSystem


def _make_solute_water_bundle(
    *,
    n_solute: int = 6,
    n_waters: int = 4,
    box_len: float = 24.0,
    bond_spacing: float = 1.5,
    seed: int = 0,
    pme_alpha: float = 0.34,
    cutoff: float = 8.0,
    dtype: Any = jnp.float32,
    molecule_id: np.ndarray | None = None,
) -> Any:
    """Build a minimal periodic solute + TIP3P-like water MolecularBundle."""
    rng = np.random.default_rng(seed)
    n_atoms = n_solute + 3 * n_waters

    # Linear solute chain (optionally spanning > box_len / 2!)
    solute_pos = np.zeros((n_solute, 3), dtype=np.float64)
    for i in range(n_solute):
        solute_pos[i] = [2.0 + i * bond_spacing, 3.5, 3.5]

    grid_n = max(2, math.ceil((n_waters + 8) ** (1.0 / 3.0)) + 1)
    spacing = box_len / float(grid_n)
    water_coords: list[np.ndarray] = []
    water_idx_list: list[list[int]] = []
    for ix in range(grid_n):
        for iy in range(grid_n):
            for iz in range(grid_n):
                if len(water_idx_list) >= n_waters:
                    break
                o_pt = np.array(
                    [(ix + 0.5) * spacing, (iy + 0.5) * spacing, (iz + 0.5) * spacing],
                    dtype=np.float64,
                )
                d_sol = np.min(np.linalg.norm(solute_pos - o_pt[None, :], axis=-1))
                if d_sol < 2.8:
                    continue
                base = n_solute + 3 * len(water_idx_list)
                theta_half = math.asin(1.5139 / (2.0 * 0.9572))
                h1_pt = o_pt + np.array([0.9572 * math.sin(theta_half), 0.9572 * math.cos(theta_half), 0.0])
                h2_pt = o_pt + np.array([-0.9572 * math.sin(theta_half), 0.9572 * math.cos(theta_half), 0.0])
                water_coords.extend([o_pt, h1_pt, h2_pt])
                water_idx_list.append([base, base + 1, base + 2])
            if len(water_idx_list) >= n_waters:
                break
        if len(water_idx_list) >= n_waters:
            break
    assert len(water_idx_list) == n_waters

    pos_np = np.vstack([solute_pos] + [w[None, :] for w in water_coords]) + rng.normal(
        scale=0.005, size=(n_atoms, 3)
    )
    pos_wrapped = np.mod(pos_np, box_len)

    q_sol = np.array([0.05 if i % 2 == 0 else -0.05 for i in range(n_solute)], dtype=np.float64)
    q_sol[-1] -= float(np.sum(q_sol))
    q_wat = np.tile(np.array([-0.834, 0.417, 0.417], dtype=np.float64), n_waters)
    sig_sol = np.full((n_solute,), 3.3, dtype=np.float64)
    sig_wat = np.tile(np.array([3.1507, 1.0, 1.0], dtype=np.float64), n_waters)
    eps_sol = np.full((n_solute,), 0.09, dtype=np.float64)
    eps_wat = np.tile(np.array([0.1521, 0.0, 0.0], dtype=np.float64), n_waters)
    m_sol = np.full((n_solute,), 12.01, dtype=np.float64)
    m_wat = np.tile(np.array([15.999, 1.008, 1.008], dtype=np.float64), n_waters)

    bonds = np.array([[i, i + 1] for i in range(max(0, n_solute - 1))], dtype=np.int32)
    bond_params = np.array([[bond_spacing, 300.0]] * len(bonds), dtype=np.float64)
    angles = (
        np.array([[i, i + 1, i + 2] for i in range(max(0, n_solute - 2))], dtype=np.int32)
        if n_solute >= 3
        else np.zeros((0, 3), dtype=np.int32)
    )
    angle_params = np.array([[math.pi, 20.0]] * len(angles), dtype=np.float64)
    dihedrals = np.zeros((0, 4), dtype=np.int32)
    dihedral_params = np.zeros((0, 1, 3), dtype=np.float64)

    ex_12_13 = [[int(u), int(v)] for u, v in bonds]
    ex_12_13.extend([[int(a[0]), int(a[2])] for a in angles])
    for o_i, h1_i, h2_i in water_idx_list:
        ex_12_13.extend([[o_i, h1_i], [o_i, h2_i], [h1_i, h2_i]])
    excl_spec = nl_mod.ExclusionSpec(
        n_atoms=n_atoms,
        idx_12_13=jnp.asarray(ex_12_13, dtype=jnp.int32) if ex_12_13 else jnp.zeros((0, 2), dtype=jnp.int32),
        idx_14=jnp.zeros((0, 2), dtype=jnp.int32),
        scale_14_elec=0.8333333333333334,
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
            "bonds": jnp.asarray(bonds, dtype=jnp.int32) if len(bonds) else jnp.zeros((0, 2), dtype=jnp.int32),
            "bond_params": jnp.asarray(bond_params, dtype=dtype) if len(bonds) else jnp.zeros((0, 2), dtype=dtype),
            "angles": jnp.asarray(angles, dtype=jnp.int32),
            "angle_params": jnp.asarray(angle_params, dtype=dtype),
            "dihedrals": jnp.asarray(dihedrals, dtype=jnp.int32),
            "dihedral_params": jnp.asarray(dihedral_params, dtype=dtype),
            "impropers": jnp.zeros((0, 4), dtype=jnp.int32),
            "improper_params": jnp.zeros((0, 3), dtype=dtype),
        },
        jnp.asarray(pos_wrapped, dtype=dtype),
        box_size=np.array([box_len, box_len, box_len], dtype=np.float32 if dtype == jnp.float32 else np.float64),
        cutoff_distance=float(cutoff),
    ).replace(
        water_indices=jnp.asarray(water_idx_list, dtype=jnp.int32) if water_idx_list else jnp.zeros((0, 3), dtype=jnp.int32),
        water_mask=jnp.ones((n_waters,), dtype=jnp.bool_) if water_idx_list else jnp.zeros((0,), dtype=jnp.bool_),
        pme_alpha=float(pme_alpha),
    )
    bundle = make_bundle_from_system(sys, boundary_condition="periodic", exclusion_spec=excl_spec)
    if molecule_id is not None:
        padded_mid = np.full((int(bundle.atom_mask.shape[0]),), -1, dtype=np.int32)
        padded_mid[: len(molecule_id)] = np.asarray(molecule_id, dtype=np.int32)
        bundle = dataclasses.replace(bundle, molecule_id=jnp.asarray(padded_mid, dtype=jnp.int32))
    return bundle


@pytest.mark.fast
def test_ensemble_plan_persists_barostat_step_counter_across_short_runs(monkeypatch):
    """debt:4366: repeated short run(20) calls with barostat_interval=25 must trigger a move at global step 25."""
    bun = _make_solute_water_bundle(n_waters=4, box_len=24.0, seed=11)
    call_log: list[bool] = []
    orig_soa = ep_mod._pallas_bonded_and_tile_pairs_soa

    def _counting_soa(*args, **kwargs):
        ce = bool(kwargs.get("compute_energy", False))
        e_s, fx_s, fy_s, fz_s = orig_soa(*args, **kwargs)
        jax.experimental.io_callback(
            lambda flag: call_log.append(bool(np.asarray(flag))),
            None,
            jnp.bool_(ce),
            ordered=True,
        )
        return e_s, fx_s, fy_s, fz_s

    monkeypatch.setattr(ep_mod, "_pallas_bonded_and_tile_pairs_soa", _counting_soa)

    plan = EnsemblePlan.from_bundle(
        bun,
        use_pallas=True,
        nonbonded_engine="morton_tile_pairs",
        pressure_atm=1.0,
        barostat_interval=25,
    )

    # First run: global steps 0..20 -> should NOT cross step 25 (0 compute_energy=True calls)
    call_log.clear()
    traj1 = plan.run(
        n_steps=20,
        dt=1.0,
        kT=0.596,
        gamma=5.0,
        seed=42,
        run_mode="inference",
        use_neighbor_list=True,
        nl_update_every=20,
    )
    assert not isinstance(traj1, list)
    assert int(getattr(plan, "_global_step", -1)) == 20
    assert sum(call_log) == 0, f"Unexpected barostat energy eval in steps 0..20: {call_log}"

    # Second run: global steps 20..40 -> MUST cross step 25 (2 compute_energy=True calls: e_old + e_new)
    call_log.clear()
    traj2 = plan.run(
        n_steps=20,
        dt=1.0,
        kT=0.596,
        gamma=5.0,
        seed=43,
        run_mode="inference",
        use_neighbor_list=True,
        nl_update_every=20,
    )
    assert not isinstance(traj2, list)
    assert int(getattr(plan, "_global_step", -1)) == 40
    assert sum(call_log) == 2, (
        f"Expected 2 energy evals (e_old + e_new) crossing global step 25 during steps 20..40, got {sum(call_log)}"
    )

    # Third run: global steps 40..55 -> crosses step 50 (2 energy evals)
    call_log.clear()
    plan.run(
        n_steps=15,
        dt=1.0,
        kT=0.596,
        gamma=5.0,
        seed=44,
        run_mode="inference",
        use_neighbor_list=True,
        nl_update_every=20,
    )
    assert int(getattr(plan, "_global_step", -1)) == 55
    assert sum(call_log) == 2, (
        f"Expected 2 energy evals crossing global step 50 during steps 40..55, got {sum(call_log)}"
    )


@pytest.mark.fast
def test_ensemble_plan_morton_barostat_uses_spanning_forest_and_per_replica_n_mols():
    """debt:4433 & debt:4434 #2: Morton barostat uses spanning-forest unwrap and per-replica molecule counts."""
    assert hasattr(ep_mod, "build_molecule_spanning_forest")
    assert hasattr(ep_mod, "unwrap_positions_by_forest")

    # Build two bundles with different molecule counts (different molecule_id partitions)
    n_sol, n_wat = 6, 4
    mid_a = np.array([0] * n_sol + [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=np.int32)
    mid_b = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6], dtype=np.int32)
    bun_a = _make_solute_water_bundle(n_solute=n_sol, n_waters=n_wat, box_len=24.0, seed=1, molecule_id=mid_a)
    bun_b = _make_solute_water_bundle(n_solute=n_sol, n_waters=n_wat, box_len=24.0, seed=2, molecule_id=mid_b)

    plan = EnsemblePlan(
        [bun_a, bun_b],
        use_pallas=True,
        nonbonded_engine="morton_tile_pairs",
        pressure_atm=1.0,
        barostat_interval=1,
    )
    runner = plan._build_morton_soa_runner(
        [bun_a, bun_b],
        integration_prefix=None,
        gamma=5.0,
        nl_update_every=2,
        nb_cfg=None,
    )
    assert "n_mols_baro_b" in runner
    n_mols_b = np.asarray(runner["n_mols_baro_b"])
    assert n_mols_b.shape == (2,)
    assert int(n_mols_b[0]) == 5
    assert int(n_mols_b[1]) == 7

    # Also verify a long chain (> L/2) stays whole across a barostat step
    bun_long = _make_solute_water_bundle(
        n_solute=12, n_waters=2, box_len=20.0, bond_spacing=1.5, seed=9
    )
    # Chain length = 11 * 1.5 = 16.5 A > L/2 = 10.0 A
    plan_long = EnsemblePlan.from_bundle(
        bun_long,
        use_pallas=True,
        nonbonded_engine="morton_tile_pairs",
        pressure_atm=1.0,
        barostat_interval=1,
    )
    traj_long = plan_long.run(
        n_steps=2,
        dt=0.5,
        kT=0.596,
        gamma=5.0,
        seed=12,
        run_mode="inference",
        use_neighbor_list=True,
        nl_update_every=2,
    )
    assert not isinstance(traj_long, list)
    pos_out = np.asarray(traj_long.positions[0, :12])
    box_out = np.asarray(traj_long.observable_values["box"])
    dr = pos_out[1:] - pos_out[:-1]
    dr = dr - box_out[None, :] * np.round(dr / box_out[None, :])
    bond_lens = np.linalg.norm(dr, axis=-1)
    assert np.all(np.isfinite(bond_lens))
    assert float(np.max(bond_lens)) < 2.2, f"Long chain torn during NPT barostat step: {bond_lens}"


@pytest.mark.fast
def test_bundle_md_forwards_and_validates_pme_order(monkeypatch):
    """debt:4655: bundle_md.py validates pme_order in (3, 4) and forwards order=pme_order to make_spme_energy_fn."""
    seen_orders: list[Any] = []
    orig_make_spme = bmd_mod.make_spme_energy_fn

    def _spy_make_spme(*args, **kwargs):
        seen_orders.append(kwargs.get("order"))
        return orig_make_spme(*args, **kwargs)

    monkeypatch.setattr(bmd_mod, "make_spme_energy_fn", _spy_make_spme)

    bun = _make_solute_water_bundle(n_waters=2, box_len=20.0, seed=5)

    for valid_order in (3, 4):
        seen_orders.clear()
        object.__setattr__(bun, "pme_order", valid_order)
        energy_fn_from_bundle(bun, return_forces=True, build_dense_exclusions=False)
        assert seen_orders == [valid_order], f"Expected order={valid_order}, got {seen_orders}"

    # Invalid pme_order must raise ValueError (NOT swallowed by try/except!)
    object.__setattr__(bun, "pme_order", 5)
    with pytest.raises(ValueError, match="pme_order"):
        energy_fn_from_bundle(bun, return_forces=True, build_dense_exclusions=False)


@pytest.mark.fast
def test_bundle_md_physics_system_no_static_jax_array_warning():
    """backlog:4988: physics_system_from_bundle must not emit Equinox 'A JAX array is being set as static!'."""
    bun = _make_solute_water_bundle(n_waters=2, box_len=20.0, seed=7)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        sys_host = physics_system_from_bundle(bun, bun.positions, build_dense_exclusions=False)
        assert not isinstance(sys_host.box_size, jax.Array)

        # Also test under jax.jit (traced box)
        def _trace_build(pos, box):
            b_tr = dataclasses.replace(bun, positions=pos, box=box)
            ps = physics_system_from_bundle(b_tr, pos, build_dense_exclusions=False)
            return jnp.sum(ps.positions)

        val = jax.jit(_trace_build)(bun.positions, bun.box)
        assert bool(jnp.isfinite(val))

    static_warnings = [
        str(w.message)
        for w in caught
        if "JAX array is being set as static" in str(w.message)
    ]
    assert static_warnings == [], f"Unexpected Equinox static-array warning(s): {static_warnings}"
