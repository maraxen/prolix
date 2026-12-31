"""Unit tests for EnsemblePlan barostat guard (backlog-7387) and OpenMM barostat propagation (debt-4365)."""

from __future__ import annotations

import dataclasses
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from prolix.api.ensemble_plan import EnsemblePlan
from prolix.knob_surface import BarostatControls, KnobSurface
from prolix.types.bundles import MolecularShapeSpec

openmm = pytest.importorskip("openmm")
unit = pytest.importorskip("openmm.unit")


def _make_periodic_system(
    n_particles: int = 4,
    box_nm: float = 3.0,
    *,
    barostat: openmm.Force | None = None,
) -> tuple[openmm.System, np.ndarray]:
    sys = openmm.System()
    for _ in range(n_particles):
        sys.addParticle(12.0)
    sys.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_nm, 0.0, 0.0),
        openmm.Vec3(0.0, box_nm, 0.0),
        openmm.Vec3(0.0, 0.0, box_nm),
    )
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9 * unit.nanometer)
    for i in range(n_particles):
        nb.addParticle(0.1 * ((-1) ** i), 0.34, 0.1)
    sys.addForce(nb)
    if barostat is not None:
        sys.addForce(barostat)
    pos_nm = np.array(
        [[0.15 * (i % 4), 0.2 * ((i // 4) % 4), 0.25 * (i // 16)] for i in range(n_particles)],
        dtype=np.float64,
    )
    return sys, pos_nm


def _make_bundle(
    n_atoms: int = 4,
    box_a: tuple[float, float, float] = (30.0, 30.0, 30.0),
    *,
    has_pbc: bool = True,
    has_implicit: bool = False,
) -> object:
    sys, pos_nm = _make_periodic_system(n_particles=n_atoms, box_nm=box_a[0] / 10.0)
    plan = EnsemblePlan.from_openmm_systems([sys], [pos_nm], nonbonded_engine="dense")
    b = plan.bundles[0]
    if box_a != (box_a[0], box_a[0], box_a[0]):
        b = dataclasses.replace(b, box=jnp.diag(jnp.asarray(box_a, dtype=jnp.float32)))
    if not has_pbc or has_implicit:
        sp = dataclasses.replace(
            b.shape_spec,
            has_pbc=has_pbc,
            has_implicit_solvent=has_implicit,
        )
        b = dataclasses.replace(b, shape_spec=sp)
    return b


# ---------------------------------------------------------------------------
# backlog-7387: EnsemblePlan must raise when pressure_atm would be ignored
# ---------------------------------------------------------------------------


def test_pressure_atm_constructor_raises_on_trajectory_mode():
    b = _make_bundle()
    plan = EnsemblePlan([b], pressure_atm=1.0)
    with pytest.raises(ValueError, match="trajectory"):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="trajectory")


def test_pressure_atm_run_kwarg_raises_on_trajectory_mode():
    b = _make_bundle()
    plan = EnsemblePlan([b])
    with pytest.raises(ValueError, match="trajectory"):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="trajectory", pressure_atm=1.0)


def test_target_pressure_run_kwarg_raises_on_trajectory_mode():
    b = _make_bundle()
    plan = EnsemblePlan([b])
    with pytest.raises(ValueError, match="trajectory"):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="trajectory", target_pressure=1.0)


def test_pressure_atm_raises_on_cpu_auto_engine():
    b = _make_bundle()
    plan = EnsemblePlan([b], pressure_atm=1.0, nonbonded_engine="auto")
    with pytest.raises(ValueError, match="(?i)cpu"):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="inference")


def test_pressure_atm_raises_on_double_precision():
    b = _make_bundle()
    plan = EnsemblePlan([b], pressure_atm=1.0, precision="double")
    with pytest.raises(ValueError, match="(?i)double"):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="inference")


def test_pressure_atm_raises_on_flash_forces():
    b = _make_bundle()
    plan = EnsemblePlan([b], pressure_atm=1.0)
    with pytest.raises(ValueError, match="(?i)flash"):
        plan.run(
            n_steps=1,
            dt=1.0,
            kT=0.6,
            run_mode="inference",
            use_flash_forces=True,
        )


def test_pressure_atm_raises_on_xtc_path(tmp_path):
    b = _make_bundle()
    plan = EnsemblePlan([b], pressure_atm=1.0)
    xtc_file = tmp_path / "out.xtc"
    with pytest.raises(ValueError, match="(?i)xtc"):
        plan.run(
            n_steps=1,
            dt=1.0,
            kT=0.6,
            run_mode="inference",
            xtc_path=str(xtc_file),
            use_neighbor_list=False,
        )


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"nonbonded_engine": "dense"}, "dense"),
        ({"nonbonded_engine": "ragged_tile_pairs"}, "ragged_tile_pairs"),
        ({"backend": "jax"}, "jax"),
    ],
)
def test_pressure_atm_raises_on_unsupported_engine_or_backend(kwargs, pattern):
    b = _make_bundle()
    plan = EnsemblePlan([b], pressure_atm=1.0, **kwargs)
    with pytest.raises(ValueError, match=pattern):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="inference")


def test_pressure_atm_raises_on_non_identical_boxes():
    b0 = _make_bundle(n_atoms=4, box_a=(30.0, 30.0, 30.0))
    b1 = _make_bundle(n_atoms=4, box_a=(32.0, 32.0, 32.0))
    plan = EnsemblePlan([b0, b1], pressure_atm=1.0, nonbonded_engine="morton_tile_pairs")
    with pytest.raises(ValueError, match="(?i)box"):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="inference")


def test_pressure_atm_raises_on_ragged_atom_counts():
    b0 = _make_bundle(n_atoms=4, box_a=(30.0, 30.0, 30.0))
    b1 = _make_bundle(n_atoms=12, box_a=(30.0, 30.0, 30.0))
    plan = EnsemblePlan([b0, b1], pressure_atm=1.0, nonbonded_engine="morton_tile_pairs")
    with pytest.raises(ValueError, match="(?i)(atom|ragged|1\\.5)"):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="inference")


def test_pressure_atm_via_knob_surface_raises_on_unsupported_path():
    b = _make_bundle()
    ks = KnobSurface(barostat=BarostatControls(pressure_atm=1.0, barostat_interval=10))
    plan = EnsemblePlan([b], knob_surface=ks)
    with pytest.raises(ValueError, match="trajectory"):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="trajectory")


def test_nvt_default_still_runs_on_cpu_without_raising():
    b = _make_bundle()
    plan = EnsemblePlan([b], nonbonded_engine="dense")
    traj = plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="trajectory")
    assert traj.positions.shape[1] == 4


def test_morton_eligibility_unchanged_when_eligible():
    b = _make_bundle()
    plan = EnsemblePlan([b], pressure_atm=1.0, nonbonded_engine="morton_tile_pairs")
    with patch("prolix.api.ensemble_plan.jax.default_backend", return_value="gpu"):
        assert plan._can_use_morton_soa_runner(
            [b],
            use_neighbor_list=True,
            use_flash_forces=False,
        )


# ---------------------------------------------------------------------------
# debt-4365: EnsemblePlan.from_openmm_systems propagates MonteCarloBarostat
# ---------------------------------------------------------------------------


def test_from_openmm_systems_propagates_monte_carlo_barostat():
    baro = openmm.MonteCarloBarostat(2.0 * unit.bar, 300.0 * unit.kelvin, 10)
    sys, pos_nm = _make_periodic_system(barostat=baro)
    plan = EnsemblePlan.from_openmm_systems([sys], [pos_nm])
    expected_atm = 2.0 / 1.01325
    assert plan.pressure_atm == pytest.approx(expected_atm, rel=1e-6)
    assert plan.barostat_interval == 10
    assert plan.knob_surface is not None
    assert plan.knob_surface.barostat.pressure_atm == pytest.approx(expected_atm, rel=1e-6)
    assert plan.knob_surface.barostat.barostat_interval == 10
    # Composes with backlog-7387 guard on unsupported CPU/trajectory execution
    with pytest.raises(ValueError, match="(?i)cpu"):
        plan.run(n_steps=1, dt=1.0, kT=0.6, run_mode="inference")


def test_from_openmm_systems_explicit_kwargs_override_system_barostat():
    baro = openmm.MonteCarloBarostat(2.0 * unit.bar, 300.0 * unit.kelvin, 10)
    sys, pos_nm = _make_periodic_system(barostat=baro)
    plan = EnsemblePlan.from_openmm_systems(
        [sys], [pos_nm], pressure_atm=5.0, barostat_interval=7
    )
    assert plan.pressure_atm == pytest.approx(5.0, rel=1e-6)
    assert plan.barostat_interval == 7
    assert plan.knob_surface is not None
    assert plan.knob_surface.barostat.pressure_atm == pytest.approx(5.0, rel=1e-6)
    assert plan.knob_surface.barostat.barostat_interval == 7


def test_from_openmm_systems_frequency_zero_disables_barostat():
    baro = openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 0)
    sys, pos_nm = _make_periodic_system(barostat=baro)
    plan = EnsemblePlan.from_openmm_systems([sys], [pos_nm])
    assert plan.pressure_atm is None


def test_from_openmm_systems_duplicate_barostat_system_propagates():
    baro = openmm.MonteCarloBarostat(1.5 * unit.bar, 300.0 * unit.kelvin, 15)
    sys, pos_nm = _make_periodic_system(barostat=baro)
    plan = EnsemblePlan.from_openmm_systems([sys, sys], [pos_nm, pos_nm])
    assert plan.pressure_atm == pytest.approx(1.5 / 1.01325, rel=1e-6)
    assert plan.barostat_interval == 15


def test_from_openmm_systems_raises_on_mixed_barostat_presence():
    baro = openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 10)
    sys_npt, pos0 = _make_periodic_system(barostat=baro)
    sys_nvt, pos1 = _make_periodic_system(barostat=None)
    with pytest.raises(ValueError, match="(?i)mixed"):
        EnsemblePlan.from_openmm_systems([sys_npt, sys_nvt], [pos0, pos1])


def test_from_openmm_systems_raises_on_mismatched_barostat_pressures():
    b0 = openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 10)
    b1 = openmm.MonteCarloBarostat(5.0 * unit.bar, 300.0 * unit.kelvin, 10)
    sys0, pos0 = _make_periodic_system(barostat=b0)
    sys1, pos1 = _make_periodic_system(barostat=b1)
    with pytest.raises(ValueError, match="(?i)pressure"):
        EnsemblePlan.from_openmm_systems([sys0, sys1], [pos0, pos1])


def test_from_openmm_systems_raises_on_mismatched_barostat_frequencies():
    b0 = openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 10)
    b1 = openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25)
    sys0, pos0 = _make_periodic_system(barostat=b0)
    sys1, pos1 = _make_periodic_system(barostat=b1)
    with pytest.raises(ValueError, match="(?i)frequenc"):
        EnsemblePlan.from_openmm_systems([sys0, sys1], [pos0, pos1])
