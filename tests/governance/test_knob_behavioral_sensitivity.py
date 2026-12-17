"""Behavioral sensitivity matrix and fail-closed negative controls NC-KB-1..5 (#7238)."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.api.ensemble_plan import EnsemblePlan
from prolix.api.knob_lowering import lower_knob_surface
from prolix.batched_energy import solve_ewald_alpha
from prolix.export import export_context
from prolix.governance import (
    DEFAULT_CONSUMER_PATHS,
    DEFAULT_EXCLUDED_DECLARATION_MODULES,
    DOCUMENTED_INERT_KNOBS,
    SUPERSET_ALIAS_MAP,
    UNIMPLEMENTED_FAIL_CLOSED_KNOBS,
    check_reachability,
)
from prolix.knob_surface import KnobSurface
from prolix.openmm.config import ProlixOpenMMConfig
from prolix.openmm.context import ProlixContext
from prolix.openmm.converter import from_openmm_system
from prolix.openmm.simulation import ProlixBatchSimulation
from prolix.physics import pbc
from prolix.physics.collective_variables import cv_plumed_kd_distance
from prolix.physics.cosolvent import (
    CosolventSpeciesSpec,
    cosolvent_repulsive_energy,
    place_cosolvents_from_knob_surface,
)
from prolix.physics.settle import validate_precision_accumulator_mode
from prolix.physics.softcore_minimizer import (
    compute_beutler_softcore_lj_energy,
    compute_positional_restraint_energy,
    run_softcore_from_knob_surface,
)


def _make_pme_system(*, cutoff_nm: float = 1.0, alpha_nm: float = 0.0):
    openmm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")
    system = openmm.System()
    box_nm = 2.5
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_nm, 0.0, 0.0) * unit.nanometer,
        openmm.Vec3(0.0, box_nm, 0.0) * unit.nanometer,
        openmm.Vec3(0.0, 0.0, box_nm) * unit.nanometer,
    )
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(cutoff_nm * unit.nanometer)
    nb.setEwaldErrorTolerance(5e-4)
    if alpha_nm > 0.0:
        nb.setPMEParameters(alpha_nm, 24, 24, 24)
    for q in (0.5, -0.5, 0.25, -0.25):
        system.addParticle(12.0)
        nb.addParticle(q, 0.3, 0.1)
    system.addForce(nb)
    return system


def _make_nonpbc_system():
    openmm = pytest.importorskip("openmm")
    system = openmm.System()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    for q in (0.4, -0.2, -0.2):
        system.addParticle(12.0)
        nb.addParticle(q, 0.3, 0.05)
    system.addForce(nb)
    return system


def test_sensitivity_thermostat_and_barostat_subsurfaces() -> None:
    """Sub-surfaces 1 & 2: ThermostatControls + BarostatControls lower and fail-closed properly."""
    low_t = lower_knob_surface(KnobSurface.from_flat_dict({"temperature_k": 300.0, "cmm_frequency": 0}))
    high_t = lower_knob_surface(KnobSurface.from_flat_dict({"temperature_k": 500.0, "cmm_frequency": 1}))
    assert high_t["temperature_k"] - low_t["temperature_k"] == pytest.approx(200.0)
    assert low_t["cmm_frequency"] == 0
    assert high_t["cmm_frequency"] == 1

    # Unsupported integrator_method fails closed on EnsemblePlan rather than silently using BAOAB.
    pme_sys = _make_pme_system()
    plan_nh = EnsemblePlan.from_openmm_systems(
        [pme_sys],
        [np.zeros((4, 3), dtype=np.float32)],
        knob_surface=KnobSurface.from_flat_dict({"integrator_method": "nose_hoover"}),
    )
    with pytest.raises(NotImplementedError, match="integrator_method"):
        plan_nh.run(1, 2.0, 0.6)

    # BarostatControls.anisotropic fails closed cleanly in both lowering and EnsemblePlan.
    with pytest.raises(NotImplementedError, match="Anisotropic"):
        lower_knob_surface(KnobSurface.from_flat_dict({"anisotropic": True}))
    with pytest.raises(NotImplementedError, match="Anisotropic"):
        EnsemblePlan.from_openmm_systems(
            [pme_sys],
            [np.zeros((4, 3), dtype=np.float32)],
            knob_surface=KnobSurface.from_flat_dict({"anisotropic": True}),
        )


def test_sensitivity_nonbonded_implicit_and_constraints_subsurfaces() -> None:
    """Sub-surfaces 3, 4, & 5: Nonbonded, ImplicitSolvent, and Constraint controls affect outputs."""
    a_9 = solve_ewald_alpha(9.0, 5e-4)
    a_6 = solve_ewald_alpha(6.0, 5e-4)
    assert a_6 > a_9 * 1.4

    ks_o3 = lower_knob_surface(KnobSurface.from_flat_dict({"pme_order": 3, "use_lj_pme": True, "switch_width_angstrom": 1.2}))
    assert ks_o3["pme_order"] == 3
    assert ks_o3["nonbonded_method"] == "lj_pme"
    assert ks_o3["switch_width_angstrom"] == 0.0
    assert ks_o3["dispersion_correction"] is False

    ks_rf = lower_knob_surface(
        KnobSurface.from_flat_dict(
            {
                "nonbonded_method": "cutoff_periodic",
                "reaction_field_dielectric": 1.0,
                "solvent_dielectric": 4.0,
                "solute_dielectric": 2.0,
                "dielectric_offset_angstrom": 0.12,
                "constraint_mode": "allbonds",
                "rattle_tolerance": 1e-6,
            }
        )
    )
    assert ks_rf["reaction_field_dielectric"] == pytest.approx(1.0)
    assert ks_rf["solvent_dielectric"] == pytest.approx(4.0)
    assert ks_rf["solute_dielectric"] == pytest.approx(2.0)
    assert ks_rf["dielectric_offset_angstrom"] == pytest.approx(0.12)
    assert ks_rf["constraint_mode"] == "allbonds"
    assert ks_rf["rattle_tolerance"] == pytest.approx(1e-6)


def test_sensitivity_cosolvent_softcore_cv_and_pallas_subsurfaces() -> None:
    """Sub-surfaces 6, 7, 8, & 9: Cosolvent, Softcore/Restraints, CV-bias, & Pallas controls."""
    # Sub-surface 6: CosolventControls
    box = jnp.array([30.0, 30.0, 30.0], dtype=jnp.float32)
    prot = jnp.array([[15.0, 15.0, 15.0]], dtype=jnp.float32)
    ks_cosolv = KnobSurface.from_flat_dict(
        {
            "cosolvent_entries": (CosolventSpeciesSpec(name="BEN", copies=2),),
            "protein_radius_angstrom": 4.5,
            "cosolvent_placement_radius_angstrom": 2.5,
            "repulsive_eps_kcal": 0.05,
            "repulsive_r0_angstrom": 8.0,
            "repulsive_cutoff_angstrom": 9.0,
        }
    )
    placed = place_cosolvents_from_knob_surface(prot, box, ks_cosolv, seed=7)
    assert placed.positions.shape[0] == 3
    disp = pbc.create_periodic_space(box)[0]
    e_dup = float(
        cosolvent_repulsive_energy(
            placed.positions,
            placed.cosolvent_group_id,
            placed.cosolvent_mol_id,
            disp,
            deduplicate_interaction_groups=False,
        )
    )
    e_dedup = float(
        cosolvent_repulsive_energy(
            placed.positions,
            placed.cosolvent_group_id,
            placed.cosolvent_mol_id,
            disp,
            deduplicate_interaction_groups=True,
        )
    )
    if e_dup > 0.0:
        assert e_dup == pytest.approx(2.0 * e_dedup, rel=1e-5)

    # Sub-surface 7: SoftcoreRestraintControls
    r_sc = jnp.array([2.5], dtype=jnp.float32)
    e_lam05 = float(
        compute_beutler_softcore_lj_energy(
            r_sc,
            None,
            jnp.array([3.0], dtype=jnp.float32),
            jnp.array([0.2], dtype=jnp.float32),
            None,
            lambda_lj=0.5,
            softcore_alpha=0.5,
            softcore_exponent=2,
        )
    )
    e_lam10 = float(
        compute_beutler_softcore_lj_energy(
            r_sc,
            None,
            jnp.array([3.0], dtype=jnp.float32),
            jnp.array([0.2], dtype=jnp.float32),
            None,
            lambda_lj=1.0,
            softcore_alpha=0.5,
            softcore_exponent=2,
        )
    )
    assert abs(e_lam10 - e_lam05) > 1e-2

    pos0 = jnp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=jnp.float32)
    ref0 = jnp.zeros((2, 3), dtype=jnp.float32)
    def _disp_free(a: jax.Array, b: jax.Array) -> jax.Array:
        return a - b

    e_rest = float(
        compute_positional_restraint_energy(
            pos0,
            ref0,
            jnp.array([False, True]),
            _disp_free,
            k_kcal_mol_a2=2.0,
            flat_bottom_radius_angstrom=1.0,
        )
    )
    assert e_rest == pytest.approx(8.0, rel=1e-5)
    ks_sc = KnobSurface.from_flat_dict(
        {
            "lambda_schedule": (0.5, 1.0),
            "restraint_k_kcal_mol_a2": 1.0,
            "per_stage_max_iterations": 2,
            "tolerance_kcal_mol_a": 100.0,
        }
    )
    _, hist = run_softcore_from_knob_surface(
        lambda x, _lam=1.0: jnp.sum(x * x),
        pos0,
        ref0,
        jnp.array([True, True]),
        _disp_free,
        ks_sc,
    )
    assert len(hist) == 2

    # Sub-surface 8: CollectiveVariableBiasControls
    cv_pos = jnp.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        dtype=jnp.float32,
    )
    cv_pairs = jnp.array([[0, 2], [1, 2]], dtype=jnp.int32)
    d_b20 = float(cv_plumed_kd_distance(cv_pos, cv_pairs, beta_nm=20.0))
    d_b2 = float(cv_plumed_kd_distance(cv_pos, cv_pairs, beta_nm=2.0))
    assert abs(d_b20 - d_b2) > 1e-4

    # Sub-surface 9: PallasControls
    ks_pal = lower_knob_surface(
        KnobSurface.from_flat_dict(
            {
                "backend": "pallas",
                "accumulator_mode": "fltflt",
                "precision": "mixed",
                "split_coulomb_only_tiles": True,
                "predictive_skin": True,
            }
        )
    )
    assert ks_pal["backend"] == "pallas"
    assert ks_pal["accumulator_mode"] == "fltflt"
    assert ks_pal["split_coulomb_only_tiles"] is True
    assert ks_pal["predictive_skin"] is True


def test_nc_kb_1_to_5_mandatory_negative_controls() -> None:
    """NC-KB-1..5: Fail-closed enforcement across backends, engines, precision, cutoffs, and AST hygiene."""
    openmm = pytest.importorskip("openmm")
    pme_sys = _make_pme_system(cutoff_nm=1.0)
    nonpbc_sys = _make_nonpbc_system()

    # NC-KB-1: Pinned backend='cuda_ffi' inside export_context or trajectory fails closed.
    with export_context():
        with pytest.raises(ValueError):
            ProlixContext(
                nonpbc_sys,
                openmm.VerletIntegrator(0.001),
                config=ProlixOpenMMConfig(backend="cuda_ffi"),
            )
    with pytest.raises(ValueError, match="backend='cuda_ffi'"):
        ProlixBatchSimulation(
            [pme_sys],
            openmm.VerletIntegrator(0.001),
            config=ProlixOpenMMConfig(backend="cuda_ffi", execution_mode="trajectory"),
        )
    if jax.default_backend() == "cpu":
        with pytest.raises(RuntimeError, match="backend='cuda_ffi'"):
            ProlixContext(
                pme_sys,
                openmm.VerletIntegrator(0.001),
                config=ProlixOpenMMConfig(backend="cuda_ffi"),
            )

    # NC-KB-2: Pinned nonbonded_engine never silently downgrades on incompatible system/precision.
    with pytest.raises(ValueError, match="morton_tile_pairs"):
        ProlixBatchSimulation(
            [pme_sys],
            openmm.VerletIntegrator(0.001),
            config=ProlixOpenMMConfig(nonbonded_engine="morton_tile_pairs", precision="double"),
        )
    with pytest.raises(ValueError, match="morton_tile_pairs"):
        ProlixBatchSimulation(
            [nonpbc_sys],
            openmm.VerletIntegrator(0.001),
            config=ProlixOpenMMConfig(nonbonded_engine="morton_tile_pairs"),
        )

    # NC-KB-3: ('single', 'fltflt') precision truncation trap fails closed everywhere.
    with pytest.raises(ValueError):
        validate_precision_accumulator_mode("single", "fltflt")
    with pytest.raises(ValueError):
        ProlixOpenMMConfig(precision="single", accumulator_mode="fltflt")
    plan_s = EnsemblePlan.from_openmm_systems([pme_sys], [np.zeros((4, 3), dtype=np.float32)])
    with pytest.raises(ValueError):
        EnsemblePlan(plan_s.bundles, precision="single", accumulator_mode="fltflt")

    # NC-KB-4: Unsplit cutoff_elec < cutoff_lj and explicit getPMEParameters() mismatch raise.
    with pytest.raises(ValueError, match="split electrostatics"):
        from_openmm_system(nonpbc_sys, config=ProlixOpenMMConfig(cutoff_elec_angstrom=6.0))
    explicit_sys = _make_pme_system(cutoff_nm=1.0, alpha_nm=3.2)
    with pytest.raises(ValueError, match="explicit PMEParameters"):
        from_openmm_system(explicit_sys, config=ProlixOpenMMConfig(cutoff_elec_angstrom=8.0))

    # NC-KB-5: Dead knob outside allowlists trips check_reachability and UNIMPLEMENTED stays explicit.
    @dataclasses.dataclass(frozen=True)
    class _DeadKnobProbe:
        temperature_k: float = 300.0
        unwired_ghost_knob_nc_kb_5: float = 42.0

    res = check_reachability(
        _DeadKnobProbe,
        DEFAULT_CONSUMER_PATHS,
        exclude_files=DEFAULT_EXCLUDED_DECLARATION_MODULES,
    )
    assert "unwired_ghost_knob_nc_kb_5" in res.unread_fields
    assert not res.passed
    assert "unwired_ghost_knob_nc_kb_5" not in DOCUMENTED_INERT_KNOBS
    assert "unwired_ghost_knob_nc_kb_5" not in UNIMPLEMENTED_FAIL_CLOSED_KNOBS
    assert SUPERSET_ALIAS_MAP.get("switching_distance") != "switch_width_angstrom"
    assert SUPERSET_ALIAS_MAP.get("use_cpu_pme") != "use_pallas_pme"
