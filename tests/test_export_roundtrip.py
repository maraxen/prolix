import os

import jax
import jax.numpy as jnp
import pytest
from jax_md import space

from prolix.constants import COULOMB_CONSTANT
from prolix.export import (
    WASM_ARTIFACT_MAX_BYTES,
    export_energy_fn,
    export_langevin_step,
    load_artifact,
    save_artifact,
)
from prolix.physics import pbc, system
from prolix.physics.system import make_energy_fn_pure
from prolix.types.integrators import IntegratorConfig, LangevinState

FORBIDDEN_STABLEHLO_MARKERS = (
    "triton",
    "pallas",
    "xla.gpu",
    "cusolver",
    "cublas",
    "cudnn",
)


def _empty_bonded(n_atoms: int) -> dict:
    return {
        "bonds": jnp.zeros((0, 2), dtype=jnp.int32),
        "bond_params": jnp.zeros((0, 2), dtype=jnp.float32),
        "angles": jnp.zeros((0, 3), dtype=jnp.int32),
        "angle_params": jnp.zeros((0, 2), dtype=jnp.float32),
        "proper_dihedrals": jnp.zeros((0, 4), dtype=jnp.int32),
        "dihedral_params": jnp.zeros((0, 3), dtype=jnp.float32),
        "impropers": jnp.zeros((0, 4), dtype=jnp.int32),
        "improper_params": jnp.zeros((0, 3), dtype=jnp.float32),
        "masses": jnp.ones(n_atoms),
    }


def _assert_portable_stablehlo(mlir_text: str, what: str) -> None:
    lowered = mlir_text.lower()
    leaked = [marker for marker in FORBIDDEN_STABLEHLO_MARKERS if marker in lowered]
    assert not leaked, f"{what}: non-portable backend markers in StableHLO: {leaked}"
    encoded = mlir_text.encode("utf-8")
    assert len(encoded) < WASM_ARTIFACT_MAX_BYTES, (
        f"{what}: StableHLO artifact is {len(encoded)} bytes; "
        f"limit is {WASM_ARTIFACT_MAX_BYTES}"
    )


def _argon_system(n_atoms: int = 8, box_edge: float = 15.0):
    positions = jax.random.uniform(jax.random.key(42), (n_atoms, 3)) * 10.0
    box_vec = jnp.array([box_edge, box_edge, box_edge])
    sys_dict = {
        "charges": jnp.zeros(n_atoms),
        "sigmas": jnp.full(n_atoms, 3.405),
        "epsilons": jnp.full(n_atoms, 0.238),
        **_empty_bonded(n_atoms),
    }
    displacement_fn, _ = pbc.create_periodic_space(box_vec)
    physics_system = system.PhysicsSystem.from_dict(sys_dict, positions, box_vec)
    return physics_system, displacement_fn, positions, box_vec


@pytest.mark.slow
def test_export_roundtrip():
    """Verify that energy functions can be exported, saved, and re-loaded as MLIR."""
    physics_system, displacement_fn, positions, _box_vec = _argon_system()
    params, fn_pure = make_energy_fn_pure(displacement_fn, physics_system)

    e_baseline = float(fn_pure(params, positions))
    lowered = export_energy_fn(fn_pure, params, positions)

    tmp_path = "outputs/tests/argon_energy.mlir"
    save_artifact(lowered, tmp_path)
    mlir_text = load_artifact(tmp_path)

    assert "module" in mlir_text
    assert "func.func" in mlir_text

    compiled = lowered.compile()
    e_compiled = float(compiled(params, positions))
    assert abs(e_baseline - e_compiled) < 1e-6

    if os.path.exists(tmp_path):
        os.remove(tmp_path)


@pytest.mark.fast
def test_export_langevin_step_stablehlo_lowering():
    """export_langevin_step must lower to portable StableHLO under the WASM size cap."""

    def step(state: LangevinState) -> LangevinState:
        return LangevinState(
            positions=state.positions + state.momenta * 0.5,
            momenta=state.momenta,
            forces=state.forces,
            key=state.key,
            box=state.box,
        )

    config = IntegratorConfig(
        thermostat="langevin",
        has_pbc=False,
        dt=0.5,
        kT=1.0,
        gamma=1.0,
    )
    exported = export_langevin_step(step, config)
    state = LangevinState(
        positions=jnp.zeros((4, 3)),
        momenta=jnp.ones((4, 3)),
        forces=jnp.zeros((4, 3)),
        key=jax.random.PRNGKey(0),
        box=jnp.zeros((3, 3)),
    )
    lowered = jax.jit(exported).lower(state)
    mlir_text = lowered.as_text()
    assert "module" in mlir_text
    _assert_portable_stablehlo(mlir_text, "export_langevin_step")
    compiled = lowered.compile()
    result = compiled(state)
    assert result.positions.shape == (4, 3)


@pytest.mark.fast
def test_make_energy_fn_pure_exact_coulomb_constant():
    """Vacuum two-charge energy must use prolix.constants.COULOMB_CONSTANT exactly."""
    n_atoms = 2
    positions = jnp.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    sys_dict = {
        "charges": jnp.array([1.0, -1.0]),
        "sigmas": jnp.ones(n_atoms),
        "epsilons": jnp.zeros(n_atoms),
        **_empty_bonded(n_atoms),
    }
    displacement_fn, _ = space.free()
    physics_system = system.PhysicsSystem.from_dict(sys_dict, positions, box_size=None)
    params, fn_pure = make_energy_fn_pure(
        displacement_fn,
        physics_system,
        cutoff_distance=0.0,
        pme_alpha=0.0,
        use_dispersion_correction=False,
    )
    energy = float(fn_pure(params, positions))
    expected = COULOMB_CONSTANT * (1.0 * -1.0) / 5.0
    assert energy == pytest.approx(expected, rel=0.0, abs=1e-5)
    assert COULOMB_CONSTANT == 332.06371329919216


@pytest.mark.fast
def test_make_energy_fn_pure_lj_switch_without_neighbor():
    """Dense LJ (`neighbor is None`) must honor lj_switch_width."""
    physics_system, displacement_fn, positions, _box_vec = _argon_system()
    params_off, fn_off = make_energy_fn_pure(
        displacement_fn,
        physics_system,
        cutoff_distance=9.0,
        lj_switch_width=0.0,
        pme_alpha=0.0,
    )
    params_on, fn_on = make_energy_fn_pure(
        displacement_fn,
        physics_system,
        cutoff_distance=9.0,
        lj_switch_width=2.0,
        pme_alpha=0.0,
    )
    e_off = float(fn_off(params_off, positions))
    e_on = float(fn_on(params_on, positions))
    assert e_off != pytest.approx(e_on, rel=0.0, abs=1e-8)


@pytest.mark.fast
def test_make_energy_fn_pure_pme_order_changes_energy():
    """Configurable pme_order in {3, 4} must change periodic PME energy."""
    n_atoms = 4
    positions = jnp.array(
        [
            [1.0, 1.0, 1.0],
            [4.0, 1.5, 1.2],
            [2.0, 5.0, 1.8],
            [6.0, 6.0, 6.0],
        ]
    )
    box_vec = jnp.array([12.0, 12.0, 12.0])
    sys_dict = {
        "charges": jnp.array([0.5, -0.5, 0.25, -0.25]),
        "sigmas": jnp.ones(n_atoms),
        "epsilons": jnp.zeros(n_atoms),
        **_empty_bonded(n_atoms),
    }
    displacement_fn, _ = pbc.create_periodic_space(box_vec)
    physics_system = system.PhysicsSystem.from_dict(sys_dict, positions, box_vec)
    params3, fn3 = make_energy_fn_pure(
        displacement_fn,
        physics_system,
        pme_grid_points=8,
        pme_alpha=0.34,
        pme_order=3,
        use_dispersion_correction=False,
    )
    params4, fn4 = make_energy_fn_pure(
        displacement_fn,
        physics_system,
        pme_grid_points=8,
        pme_alpha=0.34,
        pme_order=4,
        use_dispersion_correction=False,
    )
    e3 = float(fn3(params3, positions))
    e4 = float(fn4(params4, positions))
    assert jnp.isfinite(e3) and jnp.isfinite(e4)
    assert e3 != pytest.approx(e4, rel=0.0, abs=1e-8)


@pytest.mark.fast
def test_make_energy_fn_pure_lj_combining_rule():
    """Geometric vs Lorentz-Berthelot combining must change mixed-sigma LJ energy."""
    n_atoms = 2
    positions = jnp.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    sys_dict = {
        "charges": jnp.zeros(n_atoms),
        "sigmas": jnp.array([2.0, 4.0]),
        "epsilons": jnp.array([0.2, 0.4]),
        **_empty_bonded(n_atoms),
    }
    displacement_fn, _ = space.free()
    physics_system = system.PhysicsSystem.from_dict(sys_dict, positions, box_size=None)
    params_lb, fn_lb = make_energy_fn_pure(
        displacement_fn,
        physics_system,
        cutoff_distance=0.0,
        pme_alpha=0.0,
        lj_combining_rule="lorentz_berthelot",
        use_dispersion_correction=False,
    )
    params_geo, fn_geo = make_energy_fn_pure(
        displacement_fn,
        physics_system,
        cutoff_distance=0.0,
        pme_alpha=0.0,
        lj_combining_rule="geometric",
        use_dispersion_correction=False,
    )
    e_lb = float(fn_lb(params_lb, positions))
    e_geo = float(fn_geo(params_geo, positions))
    assert e_lb != pytest.approx(e_geo, rel=0.0, abs=1e-8)


@pytest.mark.fast
def test_export_energy_fn_lowering_portable():
    """export_energy_fn must lower make_energy_fn_pure to portable StableHLO."""
    physics_system, displacement_fn, positions, _box_vec = _argon_system(n_atoms=4)
    params, fn_pure = make_energy_fn_pure(
        displacement_fn,
        physics_system,
        pme_alpha=0.0,
        use_dispersion_correction=False,
    )
    lowered = export_energy_fn(fn_pure, params, positions)
    mlir_text = lowered.as_text()
    _assert_portable_stablehlo(mlir_text, "export_energy_fn")
    compiled = lowered.compile()
    e_compiled = float(compiled(params, positions))
    e_ref = float(fn_pure(params, positions))
    assert e_compiled == pytest.approx(e_ref, rel=1e-5, abs=1e-5)
