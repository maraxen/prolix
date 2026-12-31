"""Unit tests for SCR barostat mass-weighted molecular COM kinetic energy (debt:4360).

Verifies that ProlixContext._apply_scr_barostat pairs the molecular-COM virial
with true mass-weighted molecular center-of-mass kinetic energy:
    K_mol = 0.5 * sum_m M_m * ||v_COM,m||^2,   v_COM,m = (sum_{i in m} m_i v_i) / M_m
rather than all-atom kinetic energy (which overcounts rigid internal water DOF)
or number-averaged COM velocity via inv_mol_size.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from prolix.openmm import ProlixContext, ProlixOpenMMConfig
from prolix.openmm.context import _compute_molecular_com_ke
from prolix.openmm.units import BAR_PER_AKMA_PRESSURE

openmm = pytest.importorskip("openmm")
unit = pytest.importorskip("openmm.unit")


def _reference_mol_com_ke(vel: np.ndarray, masses: np.ndarray, mol_of_atom: np.ndarray) -> float:
    ke = 0.0
    for m_id in np.unique(mol_of_atom):
        mask = mol_of_atom == m_id
        m_sub = masses[mask]
        v_sub = vel[mask]
        M = float(np.sum(m_sub))
        if M <= 0.0:
            continue
        v_com = np.sum(m_sub[:, None] * v_sub, axis=0) / M
        ke += 0.5 * M * float(np.dot(v_com, v_com))
    return ke


def test_compute_molecular_com_ke_water_mass_weighted_vs_internal_and_unweighted():
    """Mass-weighted COM KE vanishes for pure internal motion and differs from inv_mol_size."""
    # Single heteronuclear water molecule (O, H1, H2)
    m_O = 15.9994
    m_H = 1.008
    masses = np.array([m_O, m_H, m_H], dtype=np.float64)
    mol_of_atom = np.array([0, 0, 0], dtype=np.int32)

    # Case 1: pure internal zero-momentum velocity (m_O v_O + m_H v_H1 + m_H v_H2 == 0)
    v_H1 = np.array([1.0, 0.5, -0.2], dtype=np.float64)
    v_H2 = np.array([-0.4, 0.8, 0.6], dtype=np.float64)
    v_O = -(m_H * v_H1 + m_H * v_H2) / m_O
    vel_internal = np.stack([v_O, v_H1, v_H2], axis=0)

    ke_mol = float(_compute_molecular_com_ke(jnp.asarray(vel_internal), jnp.asarray(masses), jnp.asarray(mol_of_atom), 1))
    ke_atomic = float(0.5 * np.sum(masses[:, None] * vel_internal**2))
    v_unweighted = np.mean(vel_internal, axis=0)
    ke_unweighted = float(0.5 * np.sum(masses) * np.dot(v_unweighted, v_unweighted))

    assert abs(ke_mol) < 1e-12
    assert ke_atomic > 1.0  # all-atom KE wrongly counts internal DOF
    assert ke_unweighted > 0.1  # number-averaged inv_mol_size is wrong for heteronuclear water

    # Case 2: combined translational + internal motion
    v_trans = np.array([0.3, -0.7, 0.2], dtype=np.float64)
    vel_both = vel_internal + v_trans[None, :]
    ke_mol_both = float(_compute_molecular_com_ke(jnp.asarray(vel_both), jnp.asarray(masses), jnp.asarray(mol_of_atom), 1))
    expected = _reference_mol_com_ke(vel_both, masses, mol_of_atom)
    np.testing.assert_allclose(ke_mol_both, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ke_mol_both, 0.5 * np.sum(masses) * np.dot(v_trans, v_trans), rtol=1e-6)


def _make_rigid_water_box_context(n_waters: int = 8, box_nm: float = 1.8):
    """Build a minimal periodic rigid TIP3P-like water box with ProlixContext."""
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_nm, 0.0, 0.0),
        openmm.Vec3(0.0, box_nm, 0.0),
        openmm.Vec3(0.0, 0.0, box_nm),
    )
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.7 * unit.nanometer)

    positions = []
    rng = np.random.default_rng(123)
    side = int(np.ceil(n_waters ** (1.0 / 3.0)))
    spacing = box_nm / side
    for idx in range(n_waters):
        ix = idx % side
        iy = (idx // side) % side
        iz = idx // (side * side)
        origin = np.array([ix + 0.5, iy + 0.5, iz + 0.5]) * spacing

        o_i = system.addParticle(15.9994)
        h1_i = system.addParticle(1.008)
        h2_i = system.addParticle(1.008)
        system.addConstraint(o_i, h1_i, 0.09572)
        system.addConstraint(o_i, h2_i, 0.09572)
        system.addConstraint(h1_i, h2_i, 0.15139)

        nb.addParticle(-0.834, 0.31507524, 0.635968)
        nb.addParticle(0.417, 1.0, 0.0)
        nb.addParticle(0.417, 1.0, 0.0)
        nb.addException(o_i, h1_i, 0.0, 1.0, 0.0)
        nb.addException(o_i, h2_i, 0.0, 1.0, 0.0)
        nb.addException(h1_i, h2_i, 0.0, 1.0, 0.0)

        p_o = origin
        p_h1 = origin + np.array([0.09572, 0.0, 0.0])
        ang = np.deg2rad(104.52)
        p_h2 = origin + np.array([0.09572 * np.cos(ang), 0.09572 * np.sin(ang), 0.0])
        positions.extend([p_o, p_h1, p_h2])

    system.addForce(nb)
    integrator = openmm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    cfg = ProlixOpenMMConfig(nonbonded_engine="dense", precision="double")
    ctx = ProlixContext(system, integrator, config=cfg)
    ctx.setPositions(np.asarray(positions) * unit.nanometer)

    # Pure internal zero-COM velocities with large amplitude so atomic KE >> 0 while mol COM KE == 0
    vels = np.zeros((3 * n_waters, 3), dtype=np.float64)
    for w in range(n_waters):
        v_h1 = rng.normal(0.0, 2.0, size=3)
        v_h2 = rng.normal(0.0, 2.0, size=3)
        v_o = -(1.008 * v_h1 + 1.008 * v_h2) / 15.9994
        vels[3 * w] = v_o
        vels[3 * w + 1] = v_h1
        vels[3 * w + 2] = v_h2
    ctx.setVelocities(vels * (unit.nanometer / unit.picosecond))
    return ctx


def test_apply_scr_barostat_matches_molecular_com_pressure():
    """SCR barostat scaling step matches mass-weighted molecular COM pressure (zero internal DOF leak)."""
    ctx = _make_rigid_water_box_context(n_waters=8, box_nm=1.8)
    masses_np = np.asarray(ctx._bundle.masses[: ctx._n_particles], dtype=np.float64)
    vel_np = np.asarray(ctx._velocities[: ctx._n_particles], dtype=np.float64)
    mol_np = np.asarray(ctx._mol_of_atom_jnp, dtype=np.int32)
    box_np = np.asarray(ctx._box_vectors, dtype=np.float64)
    volume = abs(float(np.linalg.det(box_np)))

    ke_mol_ref = _reference_mol_com_ke(vel_np, masses_np, mol_np)
    ke_atomic = float(0.5 * np.sum(masses_np[:, None] * vel_np**2))
    assert ke_mol_ref < 1e-10
    assert ke_atomic > 1.0

    # With pure internal motion, virial-only instantaneous pressure determines d(epsilon)
    virial = ctx._compute_virial()
    p_ref_akma = (2.0 * ke_mol_ref + virial) / (3.0 * volume)
    p_atomic_akma = (2.0 * ke_atomic + virial) / (3.0 * volume)
    # Sanity check: the difference is huge (> 100 bar)
    assert abs(p_atomic_akma - p_ref_akma) * BAR_PER_AKMA_PRESSURE > 100.0

    # Zero stochastic term via kT_akma = 0 so volume scaling is purely deterministic
    dt_chunk_akma = 0.01
    tau = 20.0
    compressibility_akma = 4.5e-5 * BAR_PER_AKMA_PRESSURE
    target_p_akma = p_ref_akma  # exact match -> mu must be 1.0 if mass-weighted COM KE is used

    ctx._apply_scr_barostat({"pressure_akma": target_p_akma}, dt_chunk_akma=dt_chunk_akma, kT_akma=0.0)
    new_box_np = np.asarray(ctx._box_vectors, dtype=np.float64)
    mu_actual = float(new_box_np[0, 0] / box_np[0, 0])
    mu_expected = float(np.clip(np.exp((dt_chunk_akma / tau) * compressibility_akma * (p_ref_akma - target_p_akma) / 3.0), 0.99, 1.01))
    np.testing.assert_allclose(mu_actual, mu_expected, rtol=1e-6, atol=1e-7)
