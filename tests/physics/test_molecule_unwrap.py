"""Unit tests for host-side spanning-forest molecule unwrap and MC barostat integration.

Covers debt:4433 and debt:4434 (#1, #3):
- Host-side build_molecule_spanning_forest (including component check outside jit)
- JAX-jittable unwrap_positions_by_forest via jax.lax.fori_loop
- Molecules spanning > L/2 under orthorhombic and triclinic PBC
- Batched (B > 1) unwrapping
- Reverse-mode autodiff (jax.grad) compatibility
- MC_Barostat_Step with IntegratorParams forest fields and anchor fallback
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.physics import barostat, pbc
from prolix.typing import EnergyParams, IntegratorParams, IntegratorState


def _wrap_ortho(pos: np.ndarray, box: np.ndarray) -> np.ndarray:
    return np.mod(pos, box)


def _wrap_triclinic(pos: np.ndarray, box: np.ndarray) -> np.ndarray:
    inv_box = np.linalg.inv(box)
    frac = pos @ inv_box
    frac_w = frac - np.floor(frac)
    return frac_w @ box


def _make_linear_chain(n_atoms: int, bond_len: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    pos = np.zeros((n_atoms, 3), dtype=np.float32)
    pos[:, 0] = np.arange(n_atoms, dtype=np.float32) * bond_len
    bonds = np.column_stack([np.arange(n_atoms - 1), np.arange(1, n_atoms)]).astype(np.int32)
    return pos, bonds


def test_long_chain_unwrap_orthorhombic_exceeds_half_box():
    """A linear chain longer than L/2 (and even > L) must unwrap without bond tearing."""
    n_atoms = 16
    bond_len = 1.5  # total span = 22.5 A > L = 12.0 A (> L/2 = 6.0 A)
    box = np.array([12.0, 12.0, 12.0], dtype=np.float32)
    true_pos, bonds = _make_linear_chain(n_atoms, bond_len)
    true_pos[:, 0] += 8.0  # start near box boundary to force multiple wraps
    mol_ids = np.zeros(n_atoms, dtype=np.int32)

    wrapped = _wrap_ortho(true_pos, box)

    # Confirm anchor-atom MIC fails on this chain
    anchor_pos = wrapped[0:1]
    anchor_unw = anchor_pos + np.asarray(
        pbc.minimum_image_displacement(jnp.asarray(wrapped), jnp.asarray(anchor_pos), jnp.asarray(box))
    )
    anchor_bond_lens = np.linalg.norm(anchor_unw[bonds[:, 1]] - anchor_unw[bonds[:, 0]], axis=-1)
    assert np.max(np.abs(anchor_bond_lens - bond_len)) > 1.0

    # Spanning-forest unwrap recovers exact geometry up to whole-molecule translation
    parent_idx, child_idx, level_offsets, comp_ids = barostat.build_molecule_spanning_forest(
        n_atoms, bonds, molecule_indices=mol_ids
    )
    assert comp_ids.shape == (n_atoms,)
    assert np.all(comp_ids == 0)
    assert int(level_offsets[0]) == 0
    assert int(level_offsets[-1]) == n_atoms - 1

    unwrapped = np.asarray(
        jax.jit(barostat.unwrap_positions_by_forest)(
            jnp.asarray(wrapped),
            jnp.asarray(box),
            jnp.asarray(parent_idx),
            jnp.asarray(child_idx),
            jnp.asarray(level_offsets),
            True,
        )
    )
    # Shift by anchor difference to compare against true coordinates
    shift = unwrapped[0] - true_pos[0]
    np.testing.assert_allclose(unwrapped - shift, true_pos, atol=1e-5)
    forest_bond_lens = np.linalg.norm(unwrapped[bonds[:, 1]] - unwrapped[bonds[:, 0]], axis=-1)
    np.testing.assert_allclose(forest_bond_lens, bond_len, atol=1e-5)


def test_long_chain_unwrap_triclinic_box():
    """Spanning-forest unwrap must preserve bonds in a skewed lower-triangular triclinic box."""
    n_atoms = 14
    bond_len = 1.6  # span = 20.8 A in box with a_x = 12.0 A
    true_pos, bonds = _make_linear_chain(n_atoms, bond_len)
    true_pos[:, 1] = np.sin(np.arange(n_atoms) * 0.4) * 2.0
    true_pos[:, 2] = np.cos(np.arange(n_atoms) * 0.3) * 1.5
    true_pos[:, 0] += 9.0
    mol_ids = np.zeros(n_atoms, dtype=np.int32)

    box = np.array(
        [
            [12.0, 0.0, 0.0],
            [3.5, 11.0, 0.0],
            [-2.5, 2.0, 10.5],
        ],
        dtype=np.float32,
    )
    wrapped = _wrap_triclinic(true_pos, box)

    parent_idx, child_idx, level_offsets, _ = barostat.build_molecule_spanning_forest(
        n_atoms, bonds, molecule_indices=mol_ids
    )
    unwrapped = np.asarray(
        jax.jit(barostat.unwrap_positions_by_forest)(
            jnp.asarray(wrapped),
            jnp.asarray(box),
            jnp.asarray(parent_idx),
            jnp.asarray(child_idx),
            jnp.asarray(level_offsets),
            True,
        )
    )
    shift = unwrapped[0] - true_pos[0]
    np.testing.assert_allclose(unwrapped - shift, true_pos, atol=1e-4)
    true_lens = np.linalg.norm(true_pos[bonds[:, 1]] - true_pos[bonds[:, 0]], axis=-1)
    unw_lens = np.linalg.norm(unwrapped[bonds[:, 1]] - unwrapped[bonds[:, 0]], axis=-1)
    np.testing.assert_allclose(unw_lens, true_lens, atol=1e-4)


def test_batched_multi_replica_unwrap():
    """unwrap_positions_by_forest supports batched (B, N, 3) positions (B > 1)."""
    n_chain = 10
    n_atoms = 2 * n_chain
    bond_len = 1.5  # span = 13.5 A > L/2 = 6.0 A
    box = np.array([12.0, 12.0, 12.0], dtype=np.float32)

    p1, b1 = _make_linear_chain(n_chain, bond_len)
    p2, b2 = _make_linear_chain(n_chain, bond_len)
    p2[:, 1] += 4.0
    bonds = np.vstack([b1, b2 + n_chain]).astype(np.int32)
    mol_ids = np.concatenate([np.zeros(n_chain), np.ones(n_chain)]).astype(np.int32)

    base = np.vstack([p1, p2])
    batch_true = np.stack([base + np.array([0.0, 0.0, 0.0]), base + np.array([7.5, -3.2, 5.1])], axis=0)
    batch_wrapped = np.stack([_wrap_ortho(batch_true[b], box) for b in range(2)], axis=0).astype(np.float32)

    parent_idx, child_idx, level_offsets, comp_ids = barostat.build_molecule_spanning_forest(
        n_atoms, bonds, molecule_indices=mol_ids
    )
    assert len(np.unique(comp_ids)) == 2

    batch_unw = np.asarray(
        jax.jit(barostat.unwrap_positions_by_forest)(
            jnp.asarray(batch_wrapped),
            jnp.asarray(box),
            jnp.asarray(parent_idx),
            jnp.asarray(child_idx),
            jnp.asarray(level_offsets),
            True,
        )
    )
    assert batch_unw.shape == (2, n_atoms, 3)
    for b in range(2):
        lens = np.linalg.norm(batch_unw[b, bonds[:, 1]] - batch_unw[b, bonds[:, 0]], axis=-1)
        np.testing.assert_allclose(lens, bond_len, atol=1e-5)


def test_component_consistency_check_raises_on_mismatch():
    """Host-side build_molecule_spanning_forest rejects mismatched molecule_indices."""
    n_atoms = 6
    # Two disconnected chains: [0, 1, 2] and [3, 4, 5]
    bonds = np.array([[0, 1], [1, 2], [3, 4], [4, 5]], dtype=np.int32)

    # Valid assignment
    mol_ok = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    barostat.build_molecule_spanning_forest(n_atoms, bonds, molecule_indices=mol_ok)

    # Invalid: merges two disconnected components under one molecule id
    mol_merged = np.zeros(n_atoms, dtype=np.int32)
    with pytest.raises(ValueError, match="molecule_indices"):
        barostat.build_molecule_spanning_forest(n_atoms, bonds, molecule_indices=mol_merged)

    # Invalid: splits a connected component across two molecule ids
    mol_split = np.array([0, 0, 1, 2, 2, 2], dtype=np.int32)
    with pytest.raises(ValueError, match="molecule_indices"):
        barostat.build_molecule_spanning_forest(n_atoms, bonds, molecule_indices=mol_split)


def test_unwrap_monatomic_empty_bonds():
    """Unbonded/monatomic systems return empty forest arrays and preserve positions."""
    n_atoms = 5
    pos = jnp.arange(n_atoms * 3, dtype=jnp.float32).reshape(n_atoms, 3)
    box = jnp.array([10.0, 10.0, 10.0], dtype=jnp.float32)
    parent_idx, child_idx, level_offsets, comp_ids = barostat.build_molecule_spanning_forest(
        n_atoms, bonds=None, molecule_indices=np.arange(n_atoms, dtype=np.int32)
    )
    assert parent_idx.shape == (0,)
    assert child_idx.shape == (0,)
    assert level_offsets.shape == (1,)
    assert int(level_offsets[0]) == 0
    np.testing.assert_array_equal(comp_ids, np.arange(n_atoms, dtype=np.int32))

    out = barostat.unwrap_positions_by_forest(
        pos, box, jnp.asarray(parent_idx), jnp.asarray(child_idx), jnp.asarray(level_offsets), True
    )
    np.testing.assert_allclose(out, pos, atol=1e-6)


def test_unwrap_positions_by_forest_supports_jax_grad():
    """Reverse-mode AD (jax.grad) through unwrap_positions_by_forest must be finite and exact."""
    n_atoms = 8
    bond_len = 1.5
    box = jnp.array([10.0, 10.0, 10.0], dtype=jnp.float32)
    true_pos, bonds = _make_linear_chain(n_atoms, bond_len)
    wrapped = jnp.asarray(_wrap_ortho(true_pos + 7.0, np.asarray(box)), dtype=jnp.float32)
    parent_idx, child_idx, level_offsets, _ = barostat.build_molecule_spanning_forest(n_atoms, bonds)
    p_jnp = jnp.asarray(parent_idx)
    c_jnp = jnp.asarray(child_idx)
    l_jnp = jnp.asarray(level_offsets)

    def _bond_energy(pos: jax.Array) -> jax.Array:
        unw = barostat.unwrap_positions_by_forest(pos, box, p_jnp, c_jnp, l_jnp, True)
        dr = unw[bonds[:, 1]] - unw[bonds[:, 0]]
        r = jnp.linalg.norm(dr, axis=-1)
        return jnp.sum((r - bond_len) ** 2)

    grad = jax.grad(_bond_energy)(wrapped)
    assert jnp.all(jnp.isfinite(grad))


def test_mc_barostat_step_uses_forest_fields_and_keeps_long_chain_intact():
    """MC_Barostat_Step with IntegratorParams forest fields preserves bond lengths on volume moves."""
    n_atoms = 12
    bond_len = 1.5  # total span = 16.5 A > L = 12.0 A
    box = jnp.array([12.0, 12.0, 12.0], dtype=jnp.float32)
    true_pos, bonds = _make_linear_chain(n_atoms, bond_len)
    true_pos[:, 0] += 8.0
    wrapped = jnp.asarray(_wrap_ortho(true_pos, np.asarray(box)), dtype=jnp.float32)
    mol_ids = np.zeros(n_atoms, dtype=np.int32)

    parent_idx, child_idx, level_offsets, _ = barostat.build_molecule_spanning_forest(
        n_atoms, bonds, molecule_indices=mol_ids
    )

    def zero_energy(_pos: jax.Array, _box: jax.Array) -> jax.Array:
        return jnp.asarray(0.0, dtype=jnp.float32)

    mc_step = barostat.MC_Barostat_Step(
        barostat_interval=1,
        pressure=0.0,
        energy_fn=zero_energy,
        n_molecules=1,
        volume_scale_factor=0.1,
    )
    e_params = EnergyParams(
        params={
            "charges": jnp.zeros(n_atoms),
            "sigmas": jnp.ones(n_atoms),
            "epsilons": jnp.zeros(n_atoms),
        }
    )
    params_with_forest = IntegratorParams(
        dt=1.0,
        kT=10.0,
        gamma=1.0,
        energy_params=e_params,
        molecule_indices=jnp.asarray(mol_ids),
        forest_parent_idx=jnp.asarray(parent_idx),
        forest_child_idx=jnp.asarray(child_idx),
        forest_level_offsets=jnp.asarray(level_offsets),
    )
    state = IntegratorState(
        positions=wrapped,
        momentum=jnp.zeros_like(wrapped),
        force=jnp.zeros_like(wrapped),
        mass=jnp.ones(n_atoms, dtype=jnp.float32),
        rng=jax.random.PRNGKey(42),
        box=box,
        step_count=jnp.asarray(0, dtype=jnp.int32),
    )

    new_state = mc_step.apply(state, params_with_forest)
    assert not jnp.allclose(new_state.box, box)  # move accepted with zero energy & high kT
    new_unw = np.asarray(
        barostat.unwrap_positions_by_forest(
            new_state.positions,
            new_state.box,
            jnp.asarray(parent_idx),
            jnp.asarray(child_idx),
            jnp.asarray(level_offsets),
            True,
        )
    )
    lens = np.linalg.norm(new_unw[bonds[:, 1]] - new_unw[bonds[:, 0]], axis=-1)
    np.testing.assert_allclose(lens, bond_len, atol=1e-4)

    # Anchor fallback still runs cleanly when forest fields are omitted (None)
    params_fallback = IntegratorParams(
        dt=1.0,
        kT=10.0,
        gamma=1.0,
        energy_params=e_params,
        molecule_indices=jnp.asarray(mol_ids),
    )
    fallback_state = mc_step.apply(state, params_fallback)
    assert fallback_state.positions.shape == wrapped.shape
