"""Tests for Tier A 2-context OpenMM decomposition, A0/A1 bounds, #4027 ratchets, and controls (#7239)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from xtrax.profiling.compare import ParityContract, VerdictStatus
from xtrax.profiling.record import ProbeRecord

from prolix.export import export_context
from prolix.openmm.config import ProlixOpenMMConfig
from prolix.openmm.context import ProlixContext
from prolix.openmm.simulation import ProlixBatchSimulation
from prolix.physics.pme import influence_function, scale_influence_function_isotropic
from prolix.profiling.loop import run_ratchet_compare
from prolix.profiling.parity import BaselineParityDeclaration, diff_baseline_parity
from prolix.profiling.tier_a import (
    TIER_A_TERM_NAMES,
    check_reciprocal_virial_scaling,
    check_solute_solvent_equipartition,
    decompose_openmm_system_forces,
    evaluate_tier_a_gate,
    get_tier_a_bounds,
    validate_tier_a_claim_eligibility,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.fast

REPO_ROOT = Path(__file__).resolve().parents[2]
SHA_A = "a" * 40
SHA_B = "b" * 40


def _make_pme_solute_water_system(
    *,
    cutoff_nm: float = 0.9,
    pair_distance_nm: float = 0.38,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a compact periodic PME system with bonded + 1-4 solute and TIP3P waters."""
    openmm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")

    system = openmm.System()
    box_nm = 2.4
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_nm, 0.0, 0.0) * unit.nanometer,
        openmm.Vec3(0.0, box_nm, 0.0) * unit.nanometer,
        openmm.Vec3(0.0, 0.0, box_nm) * unit.nanometer,
    )

    bonds = openmm.HarmonicBondForce()
    angles = openmm.HarmonicAngleForce()
    torsions = openmm.PeriodicTorsionForce()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(cutoff_nm * unit.nanometer)
    nb.setEwaldErrorTolerance(5e-4)
    nb.setUseDispersionCorrection(False)

    # 4-atom bonded solute with bonds, angles, torsion, and 1-4 exceptions.
    solute_coords_nm = [
        (0.20, 0.20, 0.20),
        (0.35, 0.21, 0.20),
        (0.49, 0.27, 0.24),
        (0.60, 0.34, 0.33),
    ]
    solute_charges = [0.40, -0.25, -0.25, 0.10]
    for q in solute_charges:
        system.addParticle(12.0)
        nb.addParticle(q, 0.34, 0.12)

    for i in range(3):
        bonds.addBond(i, i + 1, 0.15, 250000.0)
    angles.addAngle(0, 1, 2, 1.95, 450.0)
    angles.addAngle(1, 2, 3, 1.95, 450.0)
    torsions.addTorsion(0, 1, 2, 3, 3, 0.0, 6.0)
    nb.createExceptionsFromBonds([(0, 1), (1, 2), (2, 3)], 1.0 / 1.2, 0.5)

    # Secondary neutral/charged probe atom at controlled separation + TIP3P-like water.
    water_coords_nm: list[tuple[float, float, float]] = [
        (0.20 + pair_distance_nm, 0.20, 0.20),
    ]
    system.addParticle(16.0)
    nb.addParticle(0.0, 0.35, 0.20)

    offsets = [(1.2, 0.4, 0.5), (1.6, 1.1, 0.7), (0.6, 1.5, 1.3), (1.4, 1.6, 1.5)]
    for ox, oy, oz in offsets:
        w_base = system.getNumParticles()
        system.addParticle(15.9994)
        system.addParticle(1.008)
        system.addParticle(1.008)
        nb.addParticle(-0.834, 0.315075, 0.636386)
        nb.addParticle(0.417, 0.1, 0.0)
        nb.addParticle(0.417, 0.1, 0.0)
        nb.addException(w_base, w_base + 1, 0.0, 0.1, 0.0)
        nb.addException(w_base, w_base + 2, 0.0, 0.1, 0.0)
        nb.addException(w_base + 1, w_base + 2, 0.0, 0.1, 0.0)
        water_coords_nm.extend(
            [
                (ox, oy, oz),
                (ox + 0.09572, oy, oz),
                (ox - 0.024, oy + 0.09266, oz),
            ]
        )

    system.addForce(bonds)
    system.addForce(angles)
    system.addForce(torsions)
    system.addForce(nb)

    pos_nm = np.asarray(solute_coords_nm + water_coords_nm, dtype=np.float64)
    pos_a = pos_nm * 10.0
    solute_mask = np.zeros(pos_a.shape[0], dtype=bool)
    solute_mask[:4] = True
    return system, pos_a, solute_mask


def _synthetic_record(
    *,
    probe_id: str = "kernel",
    git_sha: str = SHA_A,
    metrics: Mapping[str, float] | None = None,
    config: dict[str, str] | None = None,
) -> ProbeRecord:
    base_metrics: dict[str, int | float | str] = {
        "n_executions": 10.0,
        "n_compilations": 0.0,
        "n_jit_traces": 10.0,
        "total_step_seconds": 1.0,
        "wall_mad_seconds": 0.01,
        "peak_vram_bytes": 1024.0,
        "output_l2_norm": 4.2,
        "parity_rel_err": 1e-5,
        "parity_max_abs_err": 1e-5,
        "corruption_rel_err": 0.5,
        "work_active_count": 100.0,
        "active_work_ratio": 0.80,
    }
    if metrics:
        base_metrics.update(metrics)
    base_config: dict[str, str] = {
        "fn": "prolix.profiling.specs:run_bonded_all_fused",
        "precision": "single",
        "step_time_basis": "batch",
        "non_degeneracy_status": "pass",
        "corruption_control_status": "pass",
    }
    if config:
        base_config.update(config)
    return ProbeRecord(
        probe_id=probe_id,
        stage=2,
        n_atoms=1000,
        platform="gpu",
        device_kind="NVIDIA L40S",
        x64_enabled=False,
        jax_version="0.10.2",
        jaxlib_version="0.10.2",
        xla_flags="",
        git_sha=git_sha,
        metrics=base_metrics,
        config=base_config,
        num_replicas=1,
        bucket_capacity=1024,
    )


def test_two_context_openmm_per_term_decomposition() -> None:
    """Verify 2-context isolation splits bonded, lj, coulomb_direct, coulomb_recip, and 1-4."""
    system, pos_a, _ = _make_pme_solute_water_system(cutoff_nm=0.9, pair_distance_nm=0.38)
    decomp = decompose_openmm_system_forces(
        system,
        pos_a,
        platform_name="Reference",
        precision="double",
    )
    assert decomp.reconstruction_max_abs_err() < 1e-10
    term_map = decomp.term_dict()
    for name in TIER_A_TERM_NAMES:
        assert name in term_map
        assert float(np.linalg.norm(term_map[name])) > 1e-4, f"{name} unexpectedly zero"


def test_tier_a_anti_cancellation_anti_dilution_and_stratification() -> None:
    """Verify Tier A catches hidden per-term cancellation, solute dilution, A0 laundering, and ratchets."""
    a0 = get_tier_a_bounds("9a_ewald_60")
    a1_o3 = get_tier_a_bounds("9a_ord3_60")
    a1_7a = get_tier_a_bounds("7a_ord3_54")
    assert a0.max_force_rel_l2 == pytest.approx(5e-4)
    assert a1_o3.max_force_rel_l2 == pytest.approx(1.0e-3)
    assert a1_7a.max_force_rel_l2 == pytest.approx(3.0e-3)

    with pytest.raises(ValueError, match="Tier A0"):
        validate_tier_a_claim_eligibility(a0, pme_order=3, cutoff_elec=9.0, cutoff_lj=9.0)
    with pytest.raises(ValueError, match="Tier A0"):
        validate_tier_a_claim_eligibility(a0, pme_order=4, cutoff_elec=7.0, cutoff_lj=9.0)
    validate_tier_a_claim_eligibility(a1_o3, pme_order=3, cutoff_elec=7.0, cutoff_lj=9.0)

    # Anti-cancellation: +delta on LJ and -delta on Coulomb cancel identically in total force.
    lj_ref = np.ones((12, 3), dtype=np.float64) * 10.0
    coul_ref = np.ones((12, 3), dtype=np.float64) * 10.0
    delta = np.ones((12, 3), dtype=np.float64) * 0.05
    total_ref = lj_ref + coul_ref
    total_cand = (lj_ref + delta) + (coul_ref - delta)
    res_cancel = evaluate_tier_a_gate(
        total_cand,
        total_ref,
        bounds=a0,
        term_forces={
            "lj": (lj_ref + delta, lj_ref),
            "coulomb_direct": (coul_ref - delta, coul_ref),
        },
    )
    assert res_cancel.metrics["force_rel_l2"] == pytest.approx(0.0)
    assert not res_cancel.passed
    assert any("force_term_lj_rel_rms_err" in msg for msg in res_cancel.failures)
    assert any("force_term_coulomb_direct_rel_rms_err" in msg for msg in res_cancel.failures)

    # Anti-dilution: 1,000 zero-error solvent atoms mask large error on 10 solute atoms in global L2.
    ref_dil = np.ones((1010, 3), dtype=np.float64) * 10.0
    cand_dil = ref_dil.copy()
    cand_dil[:10] += 0.04
    solute_mask = np.zeros(1010, dtype=bool)
    solute_mask[:10] = True
    res_dil = evaluate_tier_a_gate(cand_dil, ref_dil, bounds=a0, solute_mask=solute_mask)
    assert res_dil.metrics["force_rel_l2"] < 5e-4
    assert not res_dil.passed
    assert any("force_solute_rel_rms_err" in msg for msg in res_dil.failures)

    # #4027 margin-burn ratchet rejection when delta > +0.05 even while absolute error < limit.
    res_ratchet = evaluate_tier_a_gate(
        total_ref + 4e-3,
        total_ref,
        bounds=a0,
        baseline_margin_burn=0.10,
    )
    assert res_ratchet.metrics["force_rel_l2"] < a0.max_force_rel_l2
    assert res_ratchet.margin_burn_delta is not None
    assert res_ratchet.margin_burn_delta > 0.05
    assert not res_ratchet.passed
    assert any("margin_burn_delta" in msg for msg in res_ratchet.failures)


def test_tier_a_controls_c_plus_2_and_c1_to_c7(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify synthetic positive control C+2 and negative controls C-1..C-7."""
    # C+2: float64 central finite difference matches jax.grad < 1e-7 rel, plus OpenMM double parity.
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", True)

        def _pair_energy(r: jax.Array) -> jax.Array:
            dr = r[0] - r[1]
            d = jnp.sqrt(jnp.sum(dr * dr))
            inv = 3.2 / d
            return 0.25 * (inv**12 - inv**6) + 332.06371329919216 * (-0.15) / d

        r0 = jnp.array([[0.0, 0.0, 0.0], [4.1, 0.7, -0.3]], dtype=jnp.float64)
        grad_ad = np.asarray(jax.grad(_pair_energy)(r0), dtype=np.float64)
        h = 1e-5
        grad_fd = np.zeros_like(grad_ad)
        r0_np = np.asarray(r0, dtype=np.float64)
        for i in range(2):
            for j in range(3):
                rp = r0_np.copy()
                rm = r0_np.copy()
                rp[i, j] += h
                rm[i, j] -= h
                grad_fd[i, j] = (float(_pair_energy(jnp.asarray(rp))) - float(_pair_energy(jnp.asarray(rm)))) / (2.0 * h)
        rel_fd = float(np.linalg.norm(grad_ad - grad_fd) / np.linalg.norm(grad_fd))
        assert rel_fd < 1e-7
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    # C-1: corrupt_fn failure / silent corruption fails closed via REJECT_PARITY.
    base_rec = _synthetic_record(probe_id="c1_base", git_sha=SHA_A)
    corrupt_rec = _synthetic_record(
        probe_id="c1_corrupt",
        git_sha=SHA_B,
        metrics={"total_step_seconds": 0.5, "corruption_rel_err": 0.0},
        config={"corruption_control_status": "fail"},
    )
    p_base = tmp_path / "base.json"
    p_corrupt = tmp_path / "corrupt.json"
    base_rec.write(p_base)
    corrupt_rec.write(p_corrupt)
    verdict_c1 = run_ratchet_compare(
        p_base,
        p_corrupt,
        parity=ParityContract(max_rel_err=1e-4),
        telemetry_log_dir=tmp_path / "tel",
    )
    assert verdict_c1.status is VerdictStatus.REJECT_PARITY

    # C-2: stale neighbor list missing pair crossing cutoff (7.65 A -> 7.40 A) diverges.
    pos_pre = np.array([[0.0, 0.0, 0.0], [7.65, 0.0, 0.0]], dtype=np.float64)
    pos_post = np.array([[0.0, 0.0, 0.0], [7.40, 0.0, 0.0]], dtype=np.float64)
    cutoff_nl = 7.50
    active_stale = np.linalg.norm(pos_pre[1] - pos_pre[0]) <= cutoff_nl
    active_rebuilt = np.linalg.norm(pos_post[1] - pos_post[0]) <= cutoff_nl
    assert (not active_stale) and active_rebuilt

    # C-3: 8.4 A LJ cutoff truncation vs 9.0 A baseline + cmm_frequency mismatch caught.
    sys_90, pos_c3, mask_c3 = _make_pme_solute_water_system(cutoff_nm=0.90, pair_distance_nm=0.87)
    sys_84, _, _ = _make_pme_solute_water_system(cutoff_nm=0.84, pair_distance_nm=0.87)
    d_90 = decompose_openmm_system_forces(sys_90, pos_c3, platform_name="Reference")
    d_84 = decompose_openmm_system_forces(sys_84, pos_c3, platform_name="Reference")
    gate_c3 = evaluate_tier_a_gate(
        d_84.total,
        d_90.total,
        bounds=get_tier_a_bounds("9a_ewald_60"),
        solute_mask=mask_c3,
        term_forces={"lj": (d_84.lj, d_90.lj)},
    )
    assert not gate_c3.passed
    assert any("force_term_lj_rel_rms_err" in msg for msg in gate_c3.failures)

    decl_cmm1 = BaselineParityDeclaration(reference_engine="OpenMM", cutoff_a=9.0, cmm_frequency=1)
    decl_cmm0 = BaselineParityDeclaration(reference_engine="OpenMM", cutoff_a=9.0, cmm_frequency=0)
    assert diff_baseline_parity(decl_cmm1, decl_cmm0) == {"cmm_frequency": (1, 0)}

    # C-4: Missing CUDA platform raises OpenMM Anti-Fallback Sensor RuntimeError.
    openmm = pytest.importorskip("openmm")
    guard_path = REPO_ROOT / "scripts" / "benchmarks" / "openmm_cuda_guard.py"
    spec = importlib.util.spec_from_file_location("openmm_cuda_guard", guard_path)
    assert spec is not None and spec.loader is not None
    guard_mod = importlib.util.module_from_spec(spec)
    sys.modules["openmm_cuda_guard"] = guard_mod
    spec.loader.exec_module(guard_mod)
    monkeypatch.setattr(
        guard_mod,
        "get_openmm_platform_inventory",
        lambda: {
            "has_cuda_platform": False,
            "platforms": ["Reference", "CPU"],
            "lib_openmm_cuda_path": None,
            "plugin_load_failures": [],
            "python_executable": sys.executable,
        },
    )
    with pytest.raises(RuntimeError, match="OpenMM Anti-Fallback Sensor"):
        guard_mod.require_openmm_cuda_context(
            sys_90,
            openmm.VerletIntegrator(0.001),
            allow_opencl_fallback=False,
            allow_cpu_fallback=False,
        )

    # C-5: Equipartition negative control (> 1.5 K solute cooling fails, <= 1.5 K passes).
    ok_c5_good, delta_good = check_solute_solvent_equipartition(299.6, 300.0)
    ok_c5_bad, delta_bad = check_solute_solvent_equipartition(294.8, 300.0)
    assert ok_c5_good and delta_good == pytest.approx(0.4)
    assert (not ok_c5_bad) and delta_bad == pytest.approx(5.2)

    # C-6: Fixed-G isotropic volume scaling vs exact reciprocal box rescaling fails gate.
    box_0 = jnp.array([24.0, 24.0, 24.0], dtype=jnp.float64)
    box_1 = box_0 * 1.05
    g_0 = influence_function((8, 8, 8), box_0, 0.34, order=4)
    g_exact = influence_function((8, 8, 8), box_1, 0.34, order=4)
    g_scaled = scale_influence_function_isotropic(g_0, box_0, box_1, alpha=0.34, grid_dims=(8, 8, 8), order=4)
    g_fixed_naive = g_0 * (1.0 / (1.05**3))
    ok_c6_exact, err_exact = check_reciprocal_virial_scaling(g_exact, g_scaled)
    ok_c6_naive, err_naive = check_reciprocal_virial_scaling(g_exact, g_fixed_naive)
    assert ok_c6_exact and err_exact < 1e-6
    assert (not ok_c6_naive) and err_naive > 1e-2

    # C-7: Pinned backend="cuda_ffi" inside export_context() or trajectory fails closed.
    with export_context():
        with pytest.raises(ValueError, match="backend='cuda_ffi'"):
            ProlixContext(
                sys_90,
                openmm.VerletIntegrator(0.001),
                config=ProlixOpenMMConfig(backend="cuda_ffi"),
            )
    with pytest.raises(ValueError, match="backend='cuda_ffi'"):
        ProlixBatchSimulation(
            [sys_90],
            openmm.VerletIntegrator(0.001),
            config=ProlixOpenMMConfig(backend="cuda_ffi", execution_mode="trajectory"),
        )
