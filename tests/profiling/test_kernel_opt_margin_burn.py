"""Unit tests for #4027 margin-burn ratchets, subgroup force parity, and baseline_parity."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from xtrax.profiling.compare import ParityContract, VerdictStatus
from xtrax.profiling.record import ProbeRecord

from prolix.profiling.loop import assess_margin_burn_delta, run_ratchet_compare
from prolix.profiling.parity import (
    BaselineParityDeclaration,
    compute_margin_burn_metrics,
    compute_subgroup_force_parity,
    diff_baseline_parity,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

pytestmark = pytest.mark.fast

SHA_A = "a" * 40
SHA_B = "b" * 40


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


def test_compute_margin_burn_metrics_exact_ratios_and_none_handling() -> None:
    out = compute_margin_burn_metrics(
        {
            "parity_rel_err": 2.5e-5,
            "parity_max_abs_err": 5e-4,
            "parity_vjp_rel_err": 1e-4,
        },
        max_rel_err=1e-4,
        max_abs_err=None,
        max_vjp_rel_err=2e-4,
    )
    assert out["parity_rel_err_threshold"] == pytest.approx(1e-4)
    assert out["parity_rel_err_margin_burn"] == pytest.approx(0.25)
    assert out["parity_vjp_rel_err_threshold"] == pytest.approx(2e-4)
    assert out["parity_vjp_rel_err_margin_burn"] == pytest.approx(0.50)
    assert "parity_max_abs_err_margin_burn" not in out
    assert "parity_max_abs_err_threshold" not in out
    assert out["parity_max_margin_burn"] == pytest.approx(0.50)


def test_compute_subgroup_force_parity_anti_dilution_and_anti_cancellation() -> None:
    # Anti-dilution: 1,000 zero-error solvent atoms + 10 high-error solute atoms.
    n_solv = 1000
    n_sol = 10
    ref = np.ones((n_solv + n_sol, 3), dtype=np.float64)
    cand = ref.copy()
    cand[:n_sol] += 0.1  # large error concentrated purely on solute
    solute_mask = np.zeros(n_solv + n_sol, dtype=bool)
    solute_mask[:n_sol] = True

    sub = compute_subgroup_force_parity(cand, ref, solute_mask=solute_mask)
    assert sub["force_solute_rms_err"] == pytest.approx(0.1)
    assert sub["force_solvent_rms_err"] == pytest.approx(0.0)
    assert sub["force_all_rms_err"] == pytest.approx(0.1 * np.sqrt(n_sol / (n_sol + n_solv)))
    assert sub["force_solute_to_all_rms_ratio"] == pytest.approx(
        np.sqrt((n_sol + n_solv) / n_sol), rel=1e-6
    )

    # Anti-cancellation: +delta LJ error + -delta Coulomb error cancel in total force.
    lj_ref = np.ones((8, 3), dtype=np.float64)
    coul_ref = np.full((8, 3), 2.0, dtype=np.float64)
    delta = np.full((8, 3), 0.25, dtype=np.float64)
    total_ref = lj_ref + coul_ref
    total_cand = (lj_ref + delta) + (coul_ref - delta)

    anti = compute_subgroup_force_parity(
        total_cand,
        total_ref,
        term_forces={
            "lj": (lj_ref + delta, lj_ref),
            "coulomb": (coul_ref - delta, coul_ref),
        },
    )
    assert anti["force_all_rms_err"] == pytest.approx(0.0)
    assert anti["force_term_lj_rms_err"] == pytest.approx(0.25)
    assert anti["force_term_coulomb_rms_err"] == pytest.approx(0.25)


def test_baseline_parity_declaration_serialization_validation_and_diff() -> None:
    decl_a = BaselineParityDeclaration(
        reference_engine="OpenMM CUDA",
        cutoff_a=9.0,
        switch_distance_a=None,
        pme_alpha_inv_a=0.31,
        pme_grid=(48, 48, 48),
        pme_order=4,
        constraints="HBonds",
        precision="single",
        timestep_fs=2.0,
        nl_update_every=10,
        ensemble="NVE",
        extra=(("water_model", "TIP3P"),),
    )
    decl_b = BaselineParityDeclaration(
        reference_engine="OpenMM CUDA",
        cutoff_a=7.0,
        switch_distance_a=None,
        pme_alpha_inv_a=0.31,
        pme_grid=(48, 48, 48),
        pme_order=5,
        constraints="None",
        precision="single",
        timestep_fs=2.0,
        nl_update_every=10,
        ensemble="NVE",
        extra=(("water_model", "OPC"),),
    )
    cfg = decl_a.to_config_dict()
    assert cfg["baseline_parity.reference_engine"] == "OpenMM CUDA"
    assert cfg["baseline_parity.pme_grid"] == "48x48x48"
    assert cfg["baseline_parity.switch_distance_a"] == "none"
    assert cfg["baseline_parity.extra.water_model"] == "TIP3P"

    js = decl_a.to_json_dict()
    assert js["pme_grid"] == [48, 48, 48]
    assert js["extra"] == {"water_model": "TIP3P"}

    diffs = diff_baseline_parity(decl_a, decl_b)
    assert diffs == {
        "cutoff_a": (9.0, 7.0),
        "pme_order": (4, 5),
        "constraints": ("HBonds", "None"),
        "extra.water_model": ("TIP3P", "OPC"),
    }

    with pytest.raises(ValueError, match="cutoff_a"):
        BaselineParityDeclaration(reference_engine="OpenMM CUDA", cutoff_a=0.0)
    with pytest.raises(ValueError, match="pme_grid"):
        BaselineParityDeclaration(
            reference_engine="OpenMM CUDA",
            cutoff_a=9.0,
            pme_grid=(48, 0, 48),
        )


def test_run_ratchet_compare_margin_burn_ratchet_and_baseline_parity_mismatch(
    tmp_path: Path,
) -> None:
    decl_a = BaselineParityDeclaration(
        reference_engine="OpenMM CUDA",
        cutoff_a=9.0,
        constraints="HBonds",
    )
    base_rec = _synthetic_record(
        probe_id="base",
        git_sha=SHA_A,
        metrics={"total_step_seconds": 1.0, "parity_rel_err": 1e-5},
        config=decl_a.to_config_dict(),
    )
    # 20% faster, below max_rel_err=1e-4, but burns margin 0.10 -> 0.85!
    cand_burned = _synthetic_record(
        probe_id="cand-burned",
        git_sha=SHA_B,
        metrics={"total_step_seconds": 0.8, "parity_rel_err": 8.5e-5},
        config=decl_a.to_config_dict(),
    )
    base_path = tmp_path / "base.prod.json"
    cand_path = tmp_path / "cand_burned.prod.json"
    base_rec.write(base_path)
    cand_rec_path = cand_path
    cand_burned.write(cand_rec_path)

    contract = ParityContract(max_rel_err=1e-4)

    # Backwards-compat default: allowed since 8.5e-5 < 1e-4 and speedup is 1.25x.
    verdict_default = run_ratchet_compare(
        base_path,
        cand_rec_path,
        parity=contract,
        telemetry_log_dir=tmp_path / "tel1",
    )
    assert verdict_default.status is VerdictStatus.KEEP

    # Opt-in margin-burn increase limit rejects candidate.
    verdict_delta = run_ratchet_compare(
        base_path,
        cand_rec_path,
        parity=contract,
        max_margin_burn_increase=0.15,
        telemetry_log_dir=tmp_path / "tel2",
    )
    assert verdict_delta.status is VerdictStatus.REJECT_PARITY

    # Opt-in absolute margin-burn ceiling also rejects candidate.
    verdict_cap = run_ratchet_compare(
        base_path,
        cand_rec_path,
        parity=contract,
        max_margin_burn_ratio=0.80,
        telemetry_log_dir=tmp_path / "tel3",
    )
    assert verdict_cap.status is VerdictStatus.REJECT_PARITY

    # Mismatched baseline_parity.constraints triggers REJECT_UNVERIFIABLE via hold_fixed_config.
    decl_mismatch = BaselineParityDeclaration(
        reference_engine="OpenMM CUDA",
        cutoff_a=9.0,
        constraints="None",
    )
    cand_mismatch = _synthetic_record(
        probe_id="cand-mismatch",
        git_sha=SHA_B,
        metrics={"total_step_seconds": 0.8, "parity_rel_err": 1e-5},
        config=decl_mismatch.to_config_dict(),
    )
    mismatch_path = tmp_path / "cand_mismatch.prod.json"
    cand_mismatch.write(mismatch_path)
    verdict_mismatch = run_ratchet_compare(
        base_path,
        mismatch_path,
        parity=contract,
        telemetry_log_dir=tmp_path / "tel4",
    )
    assert verdict_mismatch.status is VerdictStatus.REJECT_UNVERIFIABLE


def test_assess_margin_burn_delta_triggers_warnings() -> None:
    base = _synthetic_record(
        probe_id="base",
        metrics={"parity_rel_err": 1e-5, "parity_rel_err_margin_burn": 0.10},
    )
    cand = _synthetic_record(
        probe_id="cand",
        metrics={"parity_rel_err": 8.5e-5, "parity_rel_err_margin_burn": 0.85},
    )
    assessment: dict[str, Any] = assess_margin_burn_delta(base, cand)
    assert assessment["baseline_burn"] == pytest.approx(0.10)
    assert assessment["candidate_burn"] == pytest.approx(0.85)
    assert assessment["burn_delta"] == pytest.approx(0.75)
    assert assessment["warning_triggered"] is True
    assert len(assessment["reasons"]) == 2
