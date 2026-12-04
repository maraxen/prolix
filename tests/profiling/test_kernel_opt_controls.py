"""Negative controls, fail-closed compare guards, and CLI subprocess telemetry tests."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

import pytest
from xtrax.profiling.compare import VerdictStatus, compare_probe_pair
from xtrax.profiling.controls import HOST_LOOP, VMAPPED_TWIN, run_negative_controls
from xtrax.profiling.record import ProbeRecord
from xtrax.telemetry.profiling_events import (
    make_triage_subject_key,
    read_telemetry_events,
)

pytestmark = pytest.mark.fast

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40
SHA_D = "d" * 40

_PROFILE_SUBPROCESS_RUNNER = """
import json
import sys
from xtrax.cli.profile_verb import ProfileArgs, run_profile

raw = json.loads(sys.argv[1])
if raw.get("compare") is not None:
    raw["compare"] = tuple(raw["compare"])
run_profile(ProfileArgs(**raw))
"""


def _rec(
    *,
    probe_id: str = "kernel",
    stage: int = 2,
    n_atoms: int = 512,
    platform: str = "gpu",
    device_kind: str | None = "l40s",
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
        "parity_rel_err": 1e-6,
        "parity_max_abs_err": 1e-6,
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
        stage=stage,
        n_atoms=n_atoms,
        platform=platform,
        device_kind=device_kind,
        x64_enabled=False,
        jax_version="0.10.2",
        jaxlib_version="0.10.2",
        xla_flags="",
        git_sha=git_sha,
        metrics=base_metrics,
        config=base_config,
    )


def _run_xtrax_profile_subprocess(
    cli_flags: list[str],
    profile_kwargs: dict[str, Any],
    *,
    tmp_path: Path,
) -> subprocess.CompletedProcess[str]:
    """Run ``xtrax profile`` in an isolated subprocess (CLI binary if ``tyro`` is installed)."""
    home_dir = tmp_path / "isolated_home"
    xdg_dir = tmp_path / "isolated_xdg"
    home_dir.mkdir(exist_ok=True)
    xdg_dir.mkdir(exist_ok=True)

    env = dict(os.environ)
    env["HOME"] = str(home_dir)
    env["XDG_CONFIG_HOME"] = str(xdg_dir)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = ""
    for var in (
        "CISTERNAL_TELEMETRY_LOG_DIR",
        "CISTERNAL_LOG_DIR",
        "BTH_LOG_DIR",
        "CTXP_LOG_DIR",
        "XTRAX_PROFILE_TELEMETRY",
        "XTRAX_TELEMETRY_OPTOUT",
    ):
        env.pop(var, None)

    xtrax_bin = Path(sys.executable).parent / "xtrax"
    if importlib.util.find_spec("tyro") is not None and xtrax_bin.is_file():
        cmd = [str(xtrax_bin), "profile", *cli_flags]
    else:
        cmd = [sys.executable, "-c", _PROFILE_SUBPROCESS_RUNNER, json.dumps(profile_kwargs)]

    return subprocess.run(  # noqa: S603
        cmd,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        check=False,
    )


@pytest.mark.slow
def test_negative_controls_hold_at_batch_sizes_4_and_16() -> None:
    report = run_negative_controls(batch_sizes=(4, 16))
    assert report.held is True, report.reasons
    assert report.reasons == ()
    for batch_size in (4, 16):
        host = report.measurement(HOST_LOOP, batch_size)
        twin = report.measurement(VMAPPED_TWIN, batch_size)
        assert host.exec_per_element >= report.threshold
        assert twin.exec_per_element < report.threshold
        assert twin.steady_compile_count == 0


def test_bug_triton_atom1_work_drop_rejects_parity() -> None:
    base = _rec(git_sha=SHA_A, metrics={"work_active_count": 100.0, "total_step_seconds": 1.0})
    cand_drop = _rec(
        git_sha=SHA_B,
        metrics={"work_active_count": 50.0, "total_step_seconds": 0.25},
    )
    verdict = compare_probe_pair(base, cand_drop, hold_fixed_config=("fn", "precision"))
    assert verdict.status is VerdictStatus.REJECT_PARITY
    assert verdict.promotable is False

    # Even with require_parity=False, an explicit 0.5x work_active_count drop fails closed.
    bypass_verdict = compare_probe_pair(
        base,
        cand_drop,
        hold_fixed_config=("fn", "precision"),
        require_parity=False,
    )
    assert bypass_verdict.status is VerdictStatus.REJECT_PARITY
    assert bypass_verdict.promotable is False


def test_vacuous_corruption_control_rejects_parity() -> None:
    base = _rec(git_sha=SHA_A)
    cand_fail_tag = _rec(
        git_sha=SHA_B,
        metrics={"total_step_seconds": 0.5, "corruption_rel_err": 1e-8},
        config={"corruption_control_status": "fail"},
    )
    v1 = compare_probe_pair(base, cand_fail_tag, hold_fixed_config=("fn", "precision"))
    assert v1.status is VerdictStatus.REJECT_PARITY
    assert v1.promotable is False

    # Even if status says "pass", sub-threshold corruption_rel_err is vacuous and rejected.
    cand_sub_thresh = _rec(
        git_sha=SHA_B,
        metrics={"total_step_seconds": 0.5, "corruption_rel_err": 1e-7},
        config={"corruption_control_status": "pass"},
    )
    v2 = compare_probe_pair(base, cand_sub_thresh, hold_fixed_config=("fn", "precision"))
    assert v2.status is VerdictStatus.REJECT_PARITY
    assert v2.promotable is False


def test_clean_vs_dirty_git_sha_checks() -> None:
    base = _rec(git_sha=SHA_A, metrics={"total_step_seconds": 1.0})
    cand_clean = _rec(git_sha=SHA_B, metrics={"total_step_seconds": 0.5})
    v_clean = compare_probe_pair(base, cand_clean, hold_fixed_config=("fn", "precision"))
    assert v_clean.status is VerdictStatus.KEEP
    assert v_clean.promotable is True

    cand_dirty = _rec(git_sha=f"{SHA_B}-dirty", metrics={"total_step_seconds": 0.5})
    v_rej = compare_probe_pair(
        base,
        cand_dirty,
        hold_fixed_config=("fn", "precision"),
        allow_dirty=False,
    )
    assert v_rej.status is VerdictStatus.REJECT_UNVERIFIABLE
    assert v_rej.promotable is False

    v_adv = compare_probe_pair(
        base,
        cand_dirty,
        hold_fixed_config=("fn", "precision"),
        allow_dirty=True,
    )
    assert v_adv.status is VerdictStatus.ADVISORY_ONLY
    assert v_adv.promotable is False
    assert "dirty_git_sha_advisory_only" in v_adv.reasons


def test_hold_fixed_config_drift_rejects_unverifiable() -> None:
    base = _rec(git_sha=SHA_A, config={"precision": "single"})
    cand_drifted = _rec(
        git_sha=SHA_B,
        metrics={"total_step_seconds": 0.5},
        config={"precision": "mixed"},
    )
    v_drift = compare_probe_pair(base, cand_drifted, hold_fixed_config=("fn", "precision"))
    assert v_drift.status is VerdictStatus.REJECT_UNVERIFIABLE
    assert v_drift.promotable is False

    v_missing = compare_probe_pair(
        base,
        cand_drifted,
        hold_fixed_config=("fn", "nonexistent_held_key"),
    )
    assert v_missing.status is VerdictStatus.REJECT_UNVERIFIABLE
    assert v_missing.promotable is False


@pytest.mark.slow
def test_xtrax_profile_triage_compare_shadow_and_telemetry_summary_subprocesses(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cisternal.shadow")

    log_dir = tmp_path / "telemetry_logs"
    p_clean = tmp_path / "clean.prod.json"
    p_flagged = tmp_path / "flagged.prod.json"
    p_cand = tmp_path / "cand.prod.json"

    clean_rec = _rec(
        probe_id="cpu-clean",
        stage=1,
        platform="cpu",
        device_kind=None,
        git_sha=SHA_A,
        metrics={"total_step_seconds": 1.0, "host_seconds": 0.01, "active_work_ratio": 0.80},
    )
    flagged_rec = _rec(
        probe_id="cpu-flagged",
        stage=1,
        platform="cpu",
        device_kind=None,
        git_sha=SHA_B,
        metrics={
            "total_step_seconds": 1.0,
            "host_seconds": 0.01,
            "active_work_ratio": 0.10,
            "ctas_per_atomic_target": 128.0,
        },
    )
    cand_rec = _rec(
        probe_id="cpu-flagged",
        stage=1,
        platform="cpu",
        device_kind=None,
        git_sha=SHA_C,
        metrics={
            "total_step_seconds": 0.4,
            "host_seconds": 0.01,
            "active_work_ratio": 0.90,
            "ctas_per_atomic_target": 8.0,
        },
    )
    clean_rec.write(p_clean)
    flagged_rec.write(p_flagged)
    cand_rec.write(p_cand)

    # 1. Clean --triage -> exit 0
    proc_clean = _run_xtrax_profile_subprocess(
        ["--triage", str(p_clean), "--telemetry-log-dir", str(log_dir)],
        {"triage": str(p_clean), "telemetry_log_dir": str(log_dir)},
        tmp_path=tmp_path,
    )
    assert proc_clean.returncode == 0, proc_clean.stderr
    assert "shadow_subject_key: probe:" in proc_clean.stdout

    # 2. Flagged --triage -> exit 1 + emits shadow.verdict events
    proc_flagged = _run_xtrax_profile_subprocess(
        ["--triage", str(p_flagged), "--telemetry-log-dir", str(log_dir)],
        {"triage": str(p_flagged), "telemetry_log_dir": str(log_dir)},
        tmp_path=tmp_path,
    )
    assert proc_flagged.returncode == 1, proc_flagged.stderr
    assert "spatial_dead_work" in proc_flagged.stdout

    # 3. --compare --from-triage-probe ... --triage-category ... -> exit 0 + targeted shadow.label
    proc_cmp = _run_xtrax_profile_subprocess(
        [
            "--compare",
            str(p_flagged),
            str(p_cand),
            "--from-triage-probe",
            str(p_flagged),
            "--triage-category",
            "spatial_dead_work",
            "--telemetry-log-dir",
            str(log_dir),
        ],
        {
            "compare": [str(p_flagged), str(p_cand)],
            "from_triage_probe": str(p_flagged),
            "triage_category": "spatial_dead_work",
            "telemetry_log_dir": str(log_dir),
        },
        tmp_path=tmp_path,
    )
    assert proc_cmp.returncode == 0, proc_cmp.stderr
    assert "keep" in proc_cmp.stdout

    events = read_telemetry_events(log_dir)
    assert any(ev["name"] == "shadow.verdict" for ev in events)
    labels = [ev for ev in events if ev["name"] == "shadow.label"]
    assert len(labels) == 1
    assert labels[0]["fields"]["feature"] == "xtrax.triage.spatial_dead_work"
    assert labels[0]["fields"]["subject_key"] == make_triage_subject_key(flagged_rec)
    assert labels[0]["fields"]["label"] is True

    # 4. Clean --telemetry-summary -> exit 0
    proc_sum_clean = _run_xtrax_profile_subprocess(
        ["--telemetry-summary", "--telemetry-log-dir", str(log_dir)],
        {"telemetry_summary": True, "telemetry_log_dir": str(log_dir)},
        tmp_path=tmp_path,
    )
    assert proc_sum_clean.returncode == 0, proc_sum_clean.stderr
    assert "Algedonic Signals" in proc_sum_clean.stdout

    # 5. INSTRUMENT_DEGRADED -> --telemetry-summary returns exit 1
    deg_dir = tmp_path / "degraded_logs"
    deg_dir.mkdir()
    (deg_dir / "events.host.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "name": "xtrax.profile.dual_pass",
                        "ts": 1.0,
                        "fields": {
                            "device_kind": "l40s",
                            "jax_version": "0.10.2",
                            "pass_b_status": "failed",
                            "pass_c_status": "disabled",
                            "ptxas_warning_count": 0,
                        },
                    }
                ),
                json.dumps(
                    {
                        "name": "xtrax.profile.dual_pass",
                        "ts": 2.0,
                        "fields": {
                            "device_kind": "l40s",
                            "jax_version": "0.10.2",
                            "pass_b_status": "ok",
                            "pass_c_status": "skipped:exit_1",
                            "ptxas_warning_count": 0,
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_deg = _run_xtrax_profile_subprocess(
        ["--telemetry-summary", "--telemetry-log-dir", str(deg_dir)],
        {"telemetry_summary": True, "telemetry_log_dir": str(deg_dir)},
        tmp_path=tmp_path,
    )
    assert proc_deg.returncode == 1, proc_deg.stderr
    assert "instrument_degraded" in proc_deg.stdout

    # 6. NOISE_FLOOR_BLOWN -> --telemetry-summary returns exit 1
    nf_dir = tmp_path / "noise_logs"
    nf_dir.mkdir()
    (nf_dir / "events.host.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "name": "xtrax.profile.compare",
                        "ts": float(idx + 1),
                        "fields": {
                            "baseline_probe_id": "b",
                            "candidate_probe_id": f"c{idx}",
                            "baseline_sha": SHA_A,
                            "candidate_sha": sha,
                            "primary_metric": "total_step_seconds",
                            "verdict_status": "revert_noise",
                            "noise_floor_x": 1.15,
                            "bypass_parity": False,
                            "bypass_hold_fixed": False,
                            "allow_dirty": False,
                        },
                    }
                )
                for idx, sha in enumerate((SHA_B, SHA_C, SHA_D))
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_nf = _run_xtrax_profile_subprocess(
        ["--telemetry-summary", "--telemetry-log-dir", str(nf_dir)],
        {"telemetry_summary": True, "telemetry_log_dir": str(nf_dir)},
        tmp_path=tmp_path,
    )
    assert proc_nf.returncode == 1, proc_nf.stderr
    assert "noise_floor_blown" in proc_nf.stdout
