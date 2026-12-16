"""Tests for fail-closed backend/accumulator dispatch and decoupled electrostatics (#4074)."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.api.ensemble_plan import (
    EnsemblePlan,
    _resolve_eff_accumulator_mode,
    _validate_ensemble_engine_and_backend,
)
from prolix.ffi.nonbonded import can_use_ffi_nonbonded, require_ffi_nonbonded
from prolix.ffi.spme import can_use_ffi_spme, require_ffi_spme
from prolix.knob_surface import KnobSurface
from prolix.openmm.config import ProlixOpenMMConfig
from prolix.openmm.context import ProlixContext
from prolix.openmm.converter import from_openmm_system
from prolix.openmm.simulation import ProlixBatchSimulation
from prolix.physics.settle import validate_precision_accumulator_mode


def _make_periodic_pme_system(*, cutoff_nm: float = 1.0, alpha_nm: float = 0.0):
    """Build a minimal 4-particle periodic OpenMM PME system for converter/API tests."""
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

    charges = [0.5, -0.5, 0.25, -0.25]
    for q in charges:
        system.addParticle(12.0)
        nb.addParticle(q, 0.3, 0.1)
    system.addForce(nb)
    return system


def _make_nonperiodic_system():
    """Build a minimal 3-particle non-periodic OpenMM system."""
    openmm = pytest.importorskip("openmm")

    system = openmm.System()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    for q in (0.4, -0.2, -0.2):
        system.addParticle(12.0)
        nb.addParticle(q, 0.3, 0.05)
    system.addForce(nb)
    return system


def test_openmm_config_new_knobs_and_fail_closed_contradictions() -> None:
    """Verify the 49 config fields, defaults, and fail-closed validation in ProlixOpenMMConfig."""
    assert len(dataclasses.fields(ProlixOpenMMConfig)) == 49
    assert len(KnobSurface.leaf_field_names()) == 99

    cfg_ok = ProlixOpenMMConfig(
        precision="mixed",
        backend="pallas",
        accumulator_mode="fltflt",
        nonbonded_engine="ragged_tile_pairs",
        cutoff_elec_angstrom=8.5,
        split_coulomb_only_tiles=True,
        predictive_skin=True,
    )
    assert cfg_ok.backend == "pallas"
    assert cfg_ok.accumulator_mode == "fltflt"
    assert cfg_ok.cutoff_elec_angstrom == pytest.approx(8.5)

    bad_configs: list[dict[str, Any]] = [
        {"backend": "unknown"},
        {"accumulator_mode": "f16"},
        {"precision": "single", "accumulator_mode": "fltflt"},
        {"precision": "single", "accumulator_mode": "f64"},
        {"precision": "double", "accumulator_mode": "f32"},
        {"precision": "double", "accumulator_mode": "fltflt"},
        {"backend": "cuda_ffi", "precision": "double"},
        {"backend": "pallas", "precision": "double"},
        {"backend": "cuda_ffi", "use_pallas": False},
        {"backend": "pallas", "use_pallas": False},
        {"backend": "jax", "use_pallas": True},
        {"backend": "jax", "use_pallas_pme": True},
        {"backend": "cuda_ffi", "accumulator_mode": "fltflt"},
        {"backend": "cuda_ffi", "deterministic_forces": True},
        {"cutoff_elec_angstrom": 0.0},
        {"cutoff_elec_angstrom": -1.0},
        {"cutoff_elec_angstrom": float("nan")},
        {"cutoff_elec_angstrom": True},
        {"split_coulomb_only_tiles": "yes"},
        {"predictive_skin": 1},
    ]
    for kwargs in bad_configs:
        with pytest.raises(ValueError):
            ProlixOpenMMConfig(**kwargs)


def test_settle_and_ensemble_validation_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate precision/accumulator and backend/engine helper contracts."""
    monkeypatch.delenv("PROLIX_BAOAB_ACCUMULATOR", raising=False)
    validate_precision_accumulator_mode("single", "auto")
    validate_precision_accumulator_mode("single", "f32")
    validate_precision_accumulator_mode("mixed", "fltflt")
    validate_precision_accumulator_mode("mixed", "f64")
    validate_precision_accumulator_mode("double", "f64")

    with pytest.raises(ValueError):
        validate_precision_accumulator_mode("single", "fltflt")
    with pytest.raises(ValueError):
        validate_precision_accumulator_mode("double", "f32")

    assert _validate_ensemble_engine_and_backend("auto", "cuda_ffi", "f32") == (
        "auto",
        "cuda_ffi",
        "f32",
    )
    with pytest.raises(ValueError):
        _validate_ensemble_engine_and_backend("neighbor_list", "cuda_ffi", "auto")
    with pytest.raises(ValueError):
        _validate_ensemble_engine_and_backend("auto", "cuda_ffi", "fltflt")
    with pytest.raises(ValueError):
        _validate_ensemble_engine_and_backend("auto", "bad_backend", "auto")
    with pytest.raises(ValueError):
        _validate_ensemble_engine_and_backend("auto", "auto", "bad_acc")

    assert _resolve_eff_accumulator_mode({"precision": "single", "accumulator_mode": "auto"}) == "auto"
    assert _resolve_eff_accumulator_mode({"precision": "mixed", "accumulator_mode": "auto"}) == "auto"
    assert _resolve_eff_accumulator_mode({"precision": "mixed", "accumulator_mode": "fltflt"}) == "fltflt"
    monkeypatch.setenv("PROLIX_BAOAB_ACCUMULATOR", "fltflt")
    assert _resolve_eff_accumulator_mode({"precision": "mixed", "accumulator_mode": "auto"}) == "fltflt"
    monkeypatch.delenv("PROLIX_BAOAB_ACCUMULATOR", raising=False)


def test_ffi_gate_fail_closed_preconditions() -> None:
    """Verify FFI gate helpers respect non-FFI backends and fail closed when pinned."""
    assert can_use_ffi_nonbonded(backend="pallas") is False
    assert can_use_ffi_nonbonded(backend="jax") is False
    assert can_use_ffi_spme(backend="pallas") is False
    assert can_use_ffi_spme(backend="jax") is False

    with pytest.raises(ValueError):
        can_use_ffi_nonbonded(backend="bogus")
    with pytest.raises(ValueError):
        can_use_ffi_spme(backend="bogus")

    # Unsupported kernel invariants always raise ValueError cleanly before GPU check.
    with pytest.raises(ValueError):
        require_ffi_nonbonded(interpret=True, unit_lam=True)
    with pytest.raises(ValueError):
        require_ffi_nonbonded(dtype=jnp.float64, unit_lam=True)
    with pytest.raises(ValueError):
        require_ffi_nonbonded(is_triclinic=True, unit_lam=True)
    with pytest.raises(ValueError):
        require_ffi_nonbonded(has_ljpme=True, unit_lam=True)
    with pytest.raises(ValueError):
        require_ffi_spme(interpret=True)
    with pytest.raises(ValueError):
        require_ffi_spme(order=5)

    # On CPU runners (or GPUs lacking compiled FFI .so), valid preconditions raise RuntimeError.
    if jax.default_backend() != "gpu":
        with pytest.raises(RuntimeError):
            require_ffi_nonbonded(unit_lam=True)
        with pytest.raises(RuntimeError):
            require_ffi_spme(order=4)


def test_converter_decoupled_cutoff_elec_validation_and_pme_alpha() -> None:
    """Decoupled cutoff_elec_angstrom validates bounds and sets Ewald alpha on cutoff_elec."""
    pme_sys = _make_periodic_pme_system(cutoff_nm=1.0)
    conv_same = from_openmm_system(
        pme_sys, config=ProlixOpenMMConfig(cutoff_elec_angstrom=10.0)
    )
    conv_decoupled = from_openmm_system(
        pme_sys, config=ProlixOpenMMConfig(cutoff_elec_angstrom=8.0)
    )
    assert conv_decoupled.cutoff_elec == pytest.approx(8.0)
    assert conv_decoupled.nonbonded_cutoff == pytest.approx(10.0)
    assert float(conv_decoupled.bundle.pme_alpha) > float(conv_same.bundle.pme_alpha)

    with pytest.raises(ValueError, match="cutoff_elec_angstrom"):
        from_openmm_system(pme_sys, config=ProlixOpenMMConfig(cutoff_elec_angstrom=11.0))

    explicit_alpha_sys = _make_periodic_pme_system(cutoff_nm=1.0, alpha_nm=3.2)
    with pytest.raises(ValueError, match="Explicit OpenMM NonbondedForce"):
        from_openmm_system(
            explicit_alpha_sys, config=ProlixOpenMMConfig(cutoff_elec_angstrom=8.0)
        )

    nonpbc_sys = _make_nonperiodic_system()
    with pytest.raises(ValueError, match="split electrostatics"):
        from_openmm_system(nonpbc_sys, config=ProlixOpenMMConfig(cutoff_elec_angstrom=8.0))


def test_context_fail_closed_and_engine_naming() -> None:
    """ProlixContext rejects impossible backends on CPU and never tags nonbonded_engine='pallas'."""
    openmm = pytest.importorskip("openmm")
    nonpbc_sys = _make_nonperiodic_system()

    ctx_auto = ProlixContext(
        nonpbc_sys,
        openmm.VerletIntegrator(0.001),
        config=ProlixOpenMMConfig(),
    )
    assert ctx_auto._nonbonded_engine != "pallas"
    assert ctx_auto._nonbonded_engine == "dense"

    if jax.default_backend() == "cpu":
        with pytest.raises(RuntimeError, match="backend='cuda_ffi'"):
            ProlixContext(
                nonpbc_sys,
                openmm.VerletIntegrator(0.001),
                config=ProlixOpenMMConfig(backend="cuda_ffi"),
            )
        with pytest.raises(ValueError, match="backend='pallas' on CPU"):
            ProlixContext(
                nonpbc_sys,
                openmm.VerletIntegrator(0.001),
                config=ProlixOpenMMConfig(backend="pallas"),
            )


def test_ensemble_plan_unconditional_knob_surface_and_batch_sim_fail_closed() -> None:
    """EnsemblePlan.from_openmm_systems populates KnobSurface even on default config."""
    pme_sys = _make_periodic_pme_system(cutoff_nm=1.0)
    pos_nm = [np.zeros((4, 3), dtype=np.float32)]

    plan_default = EnsemblePlan.from_openmm_systems(
        [pme_sys],
        pos_nm,
        config=ProlixOpenMMConfig(),
    )
    assert plan_default.knob_surface is not None
    assert plan_default.knob_surface.pallas.backend == "auto"
    assert plan_default.knob_surface.pallas.accumulator_mode == "auto"

    plan_split = EnsemblePlan.from_openmm_systems(
        [pme_sys],
        pos_nm,
        config=ProlixOpenMMConfig(
            cutoff_elec_angstrom=8.5,
            split_coulomb_only_tiles=True,
            predictive_skin=True,
            precision="mixed",
            accumulator_mode="fltflt",
            backend="jax",
            nl_skin=1.75,
        ),
    )
    assert plan_split.knob_surface is not None
    assert plan_split.knob_surface.nonbonded.cutoff_elec_angstrom == pytest.approx(8.5)
    assert plan_split.knob_surface.nonbonded.skin_angstrom == pytest.approx(1.75)
    assert plan_split.knob_surface.pallas.split_coulomb_only_tiles is True
    assert plan_split.knob_surface.pallas.predictive_skin is True
    assert plan_split.knob_surface.pallas.backend == "jax"
    assert plan_split.knob_surface.pallas.accumulator_mode == "fltflt"

    with pytest.raises(ValueError):
        EnsemblePlan(
            plan_default.bundles,
            backend="cuda_ffi",
            accumulator_mode="fltflt",
            precision="mixed",
        )
    with pytest.raises(ValueError):
        EnsemblePlan(
            plan_default.bundles,
            backend="jax",
            nonbonded_engine="morton_tile_pairs",
        )

    openmm = pytest.importorskip("openmm")
    with pytest.raises(ValueError, match="backend='cuda_ffi'"):
        ProlixBatchSimulation(
            [pme_sys],
            openmm.VerletIntegrator(0.001),
            config=ProlixOpenMMConfig(backend="cuda_ffi", execution_mode="trajectory"),
        )
    with pytest.raises(ValueError, match="backend='cuda_ffi'"):
        ProlixBatchSimulation(
            [_make_nonperiodic_system()],
            openmm.VerletIntegrator(0.001),
            config=ProlixOpenMMConfig(backend="cuda_ffi"),
        )
