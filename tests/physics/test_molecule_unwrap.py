"""Molecules longer than half the box must stay whole across PBC unwrapping and NPT moves.

Every expected coordinate below is written down from the construction of the input,
never computed with the code under test.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import openmm
import openmm.unit as unit
import pytest

from prolix.api.ensemble_plan import _build_mc_barostat_trees, _mc_barostat_proposal
from prolix.openmm.context import ProlixContext
from prolix.physics.barostat import MC_Barostat_Step
from prolix.physics.molecule_unwrap import build_unwrap_tree, unwrap_along_tree
from prolix.typing import EnergyParams, IntegratorParams, IntegratorState

L = 40.0
N = 29  # 1 A spacing: the chain spans 28 A = 0.7 L
BONDS = [(i, i + 1) for i in range(N - 1)]


def _chain(start: float, axis: int = 0) -> np.ndarray:
    """Straight chain along ``axis`` with atom 0 at the low end."""
    pos = np.full((N, 3), 10.0)
    pos[:, axis] = start + np.arange(N)
    return pos


def _unwrap(pos, box, edges, virtual_sites=None, n_atoms=None):
    tree = build_unwrap_tree(n_atoms or len(pos), edges, virtual_sites)
    fn = jax.jit(unwrap_along_tree, static_argnums=3)
    return np.asarray(
        fn(
            jnp.asarray(pos, jnp.float32),
            jnp.asarray(box, jnp.float32),
            jnp.asarray(tree.parent),
            tree.n_doublings,
        )
    )


def _chain_context(*, barostat: bool = False) -> ProlixContext:
    """One 29-atom chain in a periodic 4 nm box with non-interacting nonbonded terms."""
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(L / 10, 0, 0), openmm.Vec3(0, L / 10, 0), openmm.Vec3(0, 0, L / 10)
    )
    nonbonded = openmm.NonbondedForce()
    nonbonded.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(0.9 * unit.nanometer)
    for _ in range(N):
        system.addParticle(12.0)
        nonbonded.addParticle(0.0, 0.3, 0.0)
    bonds = openmm.HarmonicBondForce()
    for i, j in BONDS:
        bonds.addBond(i, j, 0.1 * unit.nanometer, 100000.0)
    system.addForce(nonbonded)
    system.addForce(bonds)
    if barostat:
        system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 2))
    return ProlixContext(system, openmm.VerletIntegrator(0.001))


def test_context_unwrap_leaves_whole_long_chain_unchanged():
    ctx = _chain_context()
    pos = _chain(5.0)
    whole, com = ctx._unwrap_molecules_and_com(pos, np.diag([L, L, L]))
    np.testing.assert_array_equal(whole, pos)
    np.testing.assert_allclose(com, np.tile([19.0, 10.0, 10.0], (N, 1)), atol=1e-5)


def test_context_virial_with_forces_keeps_long_chain_whole():
    ctx = _chain_context()
    pos = _chain(5.0)
    ctx.setPositions(pos / 10.0 * unit.nanometer)
    forces = np.zeros((N, 3))
    forces[-1, 0] = 1.0
    forces[0, 0] = -1.0
    # Zero net force, so W = sum r . F = x_last - x_first = 28 A.
    assert ctx._compute_virial(forces) == pytest.approx(28.0, abs=1e-4)


def test_context_scr_move_makes_per_atom_wrapped_chain_whole():
    ctx = _chain_context()
    expected = _chain(25.0)
    ctx.setPositions(np.mod(expected, L) / 10.0 * unit.nanometer)
    # Zero elapsed time gives mu = 1: the committed positions are the unwrapped ones.
    ctx._apply_scr_barostat({"pressure_akma": 0.0}, 0.0, 0.6)
    np.testing.assert_allclose(np.asarray(ctx._positions)[:N], expected, atol=1e-4)


def test_context_npt_steps_never_split_the_chain():
    ctx = _chain_context(barostat=True)
    ctx.setPositions(_chain(5.0) / 10.0 * unit.nanometer)
    volumes = set()
    for _ in range(20):
        ctx.getIntegrator().step(2)
        state = ctx.getState(getPositions=True)
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        volumes.add(round(state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3), 6))
        assert np.linalg.norm(np.diff(pos, axis=0), axis=1).max() < 0.3
    assert len(volumes) > 1, "no volume move was accepted, so the check above is vacuous"


@pytest.mark.parametrize("start", [5.0, 25.0, 33.0])
def test_per_atom_wrapped_chain_is_recovered(start):
    expected = _chain(start)
    out = _unwrap(np.mod(expected, L), [L, L, L], BONDS)
    np.testing.assert_allclose(out, expected, atol=1e-5)


def test_shuffled_atom_order():
    perm = np.random.default_rng(0).permutation(N)
    expected = np.empty((N, 3))
    expected[perm] = _chain(25.0)
    edges = [(int(perm[i]), int(perm[j])) for i, j in BONDS]
    out = _unwrap(np.mod(expected, L), [L, L, L], edges)
    # Atom 0 of the shuffled system is the reference image; it sits wherever it was wrapped.
    shift = np.mod(expected, L)[0] - expected[0]
    np.testing.assert_allclose(out, expected + shift, atol=1e-5)


def test_branched_and_ring_molecules():
    # A ring of 4 atoms with a tail, straddling the x face.
    expected = np.array(
        [[39.0, 1, 1], [40.0, 1, 1], [40.0, 2, 1], [39.0, 2, 1], [41.0, 2, 1], [42.0, 2, 1]]
    )
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5)]
    out = _unwrap(np.mod(expected, L), [L, L, L], edges)
    np.testing.assert_allclose(out, expected, atol=1e-5)


def test_triclinic_box():
    box = np.array([[L, 0, 0], [10.0, L, 0], [5.0, 8.0, L]])
    expected = _chain(25.0, axis=2)
    wrapped = expected - np.where(expected[:, 2:3] >= L, box[2], 0.0)
    np.testing.assert_allclose(_unwrap(wrapped, box, BONDS), expected, atol=1e-5)


def test_padding_atoms_do_not_move():
    pos = np.concatenate([np.mod(_chain(25.0), L), np.full((3, 3), 500.0)])
    out = _unwrap(pos, [L, L, L], BONDS, n_atoms=N + 3)
    np.testing.assert_allclose(out[:N], _chain(25.0), atol=1e-5)
    np.testing.assert_array_equal(out[N:], np.full((3, 3), 500.0, dtype=np.float32))


def test_virtual_sites_are_leaves_even_with_stale_coordinates():
    expected = np.array([[39.5, 5, 5], [40.5, 5, 5], [39.5, 6, 5]])
    pos = np.concatenate([np.mod(expected, L), [[1234.5, -77.0, 3.0]]])
    out = _unwrap(pos, [L, L, L], [(0, 1), (0, 2), (3, 0)], virtual_sites={3: [0, 1, 2]})
    np.testing.assert_allclose(out[:3], expected, atol=1e-5)


def test_atoms_joined_only_through_a_virtual_site():
    tree = build_unwrap_tree(3, [], virtual_sites={2: [0, 1]})
    assert tree.n_molecules == 1
    assert tree.parent.tolist() == [0, 0, 0]


def test_gradient_is_identity():
    tree = build_unwrap_tree(N, BONDS)
    weights = jnp.arange(N * 3, dtype=jnp.float32).reshape(N, 3)
    grad = jax.grad(
        lambda r: jnp.sum(
            weights
            * unwrap_along_tree(
                r, jnp.array([L, L, L]), jnp.asarray(tree.parent), tree.n_doublings
            )
        )
    )(jnp.asarray(np.mod(_chain(25.0), L), jnp.float32))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(weights))


def _mc_step(bonds):
    return MC_Barostat_Step(
        barostat_interval=1,
        pressure=0.0,
        # The starting box is strongly penalised, so the proposed move is accepted.
        energy_fn=lambda r, b: jnp.where(b[0] == L, 1.0e6, 0.0),
        n_molecules=1,
        volume_scale_factor=0.05,
        bonds=bonds,
    )


def _mc_inputs():
    pos = jnp.asarray(_chain(5.0), jnp.float32)
    box = jnp.array([L, L, L], jnp.float32)
    state = IntegratorState(
        positions=pos,
        momentum=jnp.zeros_like(pos),
        force=jnp.zeros_like(pos),
        mass=jnp.ones((N, 1), jnp.float32),
        rng=jax.random.PRNGKey(0),
        box=box,
        step_count=jnp.array(0, jnp.int32),
    )
    params = IntegratorParams(
        dt=0.5,
        kT=0.6,
        gamma=1.0,
        energy_params=EnergyParams(params={}),
        molecule_indices=jnp.zeros((N,), jnp.int32),
        box=box,
    )
    return state, params


def test_mc_barostat_step_translates_long_chain_rigidly():
    state, params = _mc_inputs()
    out = jax.jit(_mc_step(BONDS).apply)(state, params)
    mu = float(out.box[0]) / L
    assert mu != 1.0
    expected = _chain(5.0) + (mu - 1.0) * np.array([19.0, 10.0, 10.0])
    np.testing.assert_allclose(np.asarray(out.positions), expected, atol=1e-4)


def test_mc_barostat_step_requires_connectivity():
    state, params = _mc_inputs()
    with pytest.raises(ValueError, match="bonds"):
        _mc_step(None).apply(state, params)


def _stub_bundle(bonds, molecule_id):
    n = len(molecule_id)
    return SimpleNamespace(
        atom_mask=np.ones(n, bool),
        molecule_id=np.asarray(molecule_id),
        bond_idx=np.asarray(bonds, np.int32).reshape(-1, 2),
        bond_mask=np.ones(len(bonds), bool),
    )


def test_ensemble_barostat_proposal_keeps_long_chain_whole():
    parent, root, n_doublings, n_mols = _build_mc_barostat_trees(
        [_stub_bundle(BONDS, [0] * N)], N
    )
    assert n_mols == 1
    true = _chain(25.0)
    mu = 1.01
    new_pos, new_box = _mc_barostat_proposal(
        jnp.asarray(np.mod(true, L), jnp.float32)[None],
        jnp.full((1, 3), L, jnp.float32),
        jnp.array([mu], jnp.float32),
        parent,
        root,
        n_doublings,
        False,
    )
    np.testing.assert_allclose(np.asarray(new_box[0]), [L * mu] * 3, rtol=1e-6)
    # Rigid translation by (mu - 1) * atom 0, then per-atom wrap into the new box.
    expected = np.mod(true + (mu - 1.0) * true[0], L * mu)
    np.testing.assert_allclose(np.asarray(new_pos[0]), expected, atol=1e-4)


def test_ensemble_barostat_rejects_unconnected_molecule():
    with pytest.raises(ValueError, match="molecule_id"):
        _build_mc_barostat_trees([_stub_bundle([(0, 1)], [0, 0, 0])], 3)
