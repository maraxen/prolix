"""``ProlixContext`` must not split a molecule that is longer than half the box."""

from __future__ import annotations

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from prolix.openmm.config import ProlixOpenMMConfig
from prolix.openmm.context import ProlixContext

L = 40.0
N = 29  # 1 A spacing: the chain spans 28 A = 0.7 L


def _chain(start: float) -> np.ndarray:
    """Straight chain along x with atom 0 at the low end (Angstrom)."""
    pos = np.full((N, 3), 10.0)
    pos[:, 0] = start + np.arange(N)
    return pos


def _chain_system(*, barostat: bool = False) -> openmm.System:
    """One 29-atom chain in a periodic 4 nm box with non-interacting nonbonded terms."""
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(L / 10, 0, 0), openmm.Vec3(0, L / 10, 0), openmm.Vec3(0, 0, L / 10)
    )
    nonbonded = openmm.NonbondedForce()
    nonbonded.setNonbondedMethod(openmm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(0.9 * unit.nanometer)
    for _ in range(N):
        system.addParticle(12.0)
        nonbonded.addParticle(0.0, 0.3, 0.0)
    bonds = openmm.HarmonicBondForce()
    for i in range(N - 1):
        bonds.addBond(i, i + 1, 0.1 * unit.nanometer, 100000.0)
    system.addForce(nonbonded)
    system.addForce(bonds)
    if barostat:
        system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 2))
    return system


def _context() -> ProlixContext:
    return ProlixContext(_chain_system(), openmm.VerletIntegrator(0.001))


def test_unwrap_leaves_whole_long_chain_unchanged() -> None:
    pos = _chain(5.0)
    whole, com = _context()._unwrap_molecules_and_com(pos, np.diag([L, L, L]))
    np.testing.assert_array_equal(whole, pos)
    np.testing.assert_allclose(com, np.tile([19.0, 10.0, 10.0], (N, 1)), atol=1e-5)


def test_virial_with_forces_keeps_long_chain_whole() -> None:
    ctx = _context()
    ctx.setPositions(_chain(5.0) / 10.0 * unit.nanometer)
    forces = np.zeros((N, 3))
    forces[-1, 0] = 1.0
    forces[0, 0] = -1.0
    # Zero net force, so W = sum r . F = x_last - x_first = 28 A.
    assert ctx._compute_virial(forces) == pytest.approx(28.0, abs=1e-4)


def test_host_scr_move_makes_per_atom_wrapped_chain_whole() -> None:
    ctx = _context()
    expected = _chain(25.0)
    ctx.setPositions(np.mod(expected, L) / 10.0 * unit.nanometer)
    # Zero elapsed time gives mu = 1: the committed positions are the unwrapped ones.
    ctx._apply_scr_barostat({"pressure_akma": 0.0}, 0.0, 0.6)
    np.testing.assert_allclose(np.asarray(ctx._positions)[:N], expected, atol=1e-4)


@pytest.mark.parametrize("barostat_mode", ["mc", "scr"])
def test_morton_npt_never_splits_the_chain(barostat_mode: str) -> None:
    integrator = openmm.LangevinMiddleIntegrator(
        300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.0005 * unit.picosecond
    )
    config = ProlixOpenMMConfig(
        precision="mixed",
        nonbonded_engine="morton_tile_pairs",
        use_pallas=True,
        pallas_interpret=True,
        nl_update_every=2,
        barostat_mode=barostat_mode,
    )
    ctx = ProlixContext(_chain_system(barostat=True), integrator, config=config)
    ctx.setPositions(_chain(5.0) / 10.0 * unit.nanometer)
    ctx.setVelocitiesToTemperature(300.0, randomSeed=1)
    baro_info = ctx._converted_system.barostat
    assert ctx._can_use_morton_step_runner(True, barostat_mode, baro_info, "baoab")

    volumes = set()
    for _ in range(20):
        ctx.step(2)
        assert ctx._morton_runner is not None
        state = ctx.getState(getPositions=True)
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        volumes.add(round(state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3), 6))
        assert np.linalg.norm(np.diff(pos, axis=0), axis=1).max() < 0.3
    assert len(volumes) > 1, "no volume move was accepted, so the check above is vacuous"
