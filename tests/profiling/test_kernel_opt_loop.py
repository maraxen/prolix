"""End-to-end CPU integration tests for ``prolix.profiling.loop``, triage, and ratchet."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

import pytest
from xtrax.profiling.claims import ClaimValidityError
from xtrax.profiling.compare import (
    DeltaVerdict,
    VerdictStatus,
    compare_probe_pair,
    update_baseline_pointer,
)
from xtrax.profiling.record import ProbeRecord
from xtrax.profiling.triage import BottleneckCategory, triage_probe_bundle

from prolix.profiling.loop import (
    KernelCycleResult,
    run_kernel_probe_cycle,
    run_ratchet_compare,
)
from prolix.profiling.specs import get_kernel_probe_spec

pytestmark = pytest.mark.fast

REPO_ROOT = Path(__file__).resolve().parents[2]
SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40
SHA_D = "d" * 40
SHA_E = "e" * 40
SHA_F = "f" * 40


def _synthetic_record(
    *,
    probe_id: str = "kernel",
    stage: int = 2,
    n_atoms: int = 1000,
    platform: str = "gpu",
    device_kind: str | None = "NVIDIA L40S",
    x64_enabled: bool = False,
    git_sha: str = SHA_A,
    metrics: Mapping[str, float] | None = None,
    config: dict[str, str] | None = None,
    scopes: dict[str, tuple[float, int] | None] | None = None,
    attribution_method: dict[str, str] | None = None,
    num_replicas: int = 1,
    bucket_capacity: int | None = 1024,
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
        x64_enabled=x64_enabled,
        jax_version="0.10.2",
        jaxlib_version="0.10.2",
        xla_flags="",
        git_sha=git_sha,
        metrics=base_metrics,
        config=base_config,
        scopes=scopes,
        attribution_method=attribution_method,
        num_replicas=num_replicas,
        bucket_capacity=bucket_capacity,
    )


def _invoke_cycle(
    spec_name: str,
    tmp_path: Path,
    *,
    run_diag: bool,
    isolate_passes: bool = False,
) -> KernelCycleResult:
    """Invoke ``run_kernel_probe_cycle`` across minor keyword-name variations."""
    spec = get_kernel_probe_spec(spec_name)
    sig = inspect.signature(run_kernel_probe_cycle)
    params = sig.parameters

    kwargs: dict[str, Any] = {"run_diag": run_diag}
    if "scale" in params:
        kwargs["scale"] = spec.default_scale
    if "n_steady" in params:
        kwargs["n_steady"] = 2
    if "n_wall" in params:
        kwargs["n_wall"] = 2
    if "stage" in params:
        kwargs["stage"] = 1
    if "capture_ptx" in params:
        kwargs["capture_ptx"] = False
    if "isolate_passes" in params:
        kwargs["isolate_passes"] = isolate_passes

    for dir_key in ("out_dir", "output_dir", "artifacts_dir", "probe_dir", "prod_dir"):
        if dir_key in params:
            kwargs[dir_key] = tmp_path
            break
    if "prod_path" in params:
        kwargs["prod_path"] = tmp_path / f"{spec_name}.prod.json"
    if "diag_dir" in params:
        kwargs["diag_dir"] = tmp_path / "diagnostics"
    if "telemetry_log_dir" in params:
        kwargs["telemetry_log_dir"] = tmp_path / "telemetry"

    return run_kernel_probe_cycle(spec, **kwargs)


def _extract_prod_record(result: KernelCycleResult, tmp_path: Path) -> ProbeRecord:
    if hasattr(result, "prod_record") and result.prod_record is not None:
        return result.prod_record
    dual = getattr(result, "dual_pass", None)
    if dual is not None and getattr(dual, "prod_record", None) is not None:
        return dual.prod_record
    prod_files = sorted(tmp_path.rglob("*.prod.json"))
    assert prod_files, f"No .prod.json written under {tmp_path}"
    return ProbeRecord.read(prod_files[0])


def _extract_diag_record(result: KernelCycleResult, tmp_path: Path) -> ProbeRecord:
    if hasattr(result, "diag_record") and result.diag_record is not None:
        return result.diag_record
    dual = getattr(result, "dual_pass", None)
    if dual is not None and getattr(dual, "diag_record", None) is not None:
        return dual.diag_record
    diag_files = sorted(tmp_path.rglob("*.diag.json"))
    assert diag_files, f"No .diag.json written under {tmp_path}"
    return ProbeRecord.read(diag_files[0])


def _invoke_ratchet_compare(
    baseline_path: Path,
    candidate_path: Path,
    *,
    pointer_path: Path,
    rejected_dir: Path,
    initialize: bool = False,
) -> Any:
    """Invoke ``run_ratchet_compare`` matching its parameter names."""
    sig = inspect.signature(run_ratchet_compare)
    params = sig.parameters
    param_names = list(params.keys())

    args: list[Any] = []
    kwargs: dict[str, Any] = {}

    if "baseline_path" in params:
        kwargs["baseline_path"] = baseline_path
    elif "baseline" in params:
        kwargs["baseline"] = (
            ProbeRecord.read(baseline_path)
            if "ProbeRecord" in str(params["baseline"].annotation)
            and "Path" not in str(params["baseline"].annotation)
            else baseline_path
        )
    elif len(param_names) >= 1:
        args.append(baseline_path)

    if "candidate_path" in params:
        kwargs["candidate_path"] = candidate_path
    elif "candidate" in params:
        kwargs["candidate"] = (
            ProbeRecord.read(candidate_path)
            if "ProbeRecord" in str(params["candidate"].annotation)
            and "Path" not in str(params["candidate"].annotation)
            else candidate_path
        )
    elif len(param_names) >= 2:
        args.append(candidate_path)

    for ptr_key in ("pointer_path", "ratchet_pointer", "ratchet_path", "baseline_pointer"):
        if ptr_key in params:
            kwargs[ptr_key] = pointer_path
            break
    if "rejected_dir" in params:
        kwargs["rejected_dir"] = rejected_dir
    if "hold_fixed_config" in params:
        kwargs["hold_fixed_config"] = ("fn", "precision")
    if "initialize" in params:
        kwargs["initialize"] = initialize

    return run_ratchet_compare(*args, **kwargs)


def test_run_kernel_probe_cycle_prod_only(tmp_path: Path) -> None:
    result = _invoke_cycle("bonded_all_fused", tmp_path, run_diag=False)
    assert isinstance(result, KernelCycleResult)

    prod_files = sorted(tmp_path.rglob("*.prod.json"))
    assert prod_files, f"expected immutable .prod.json inside {tmp_path}"
    disk_prod = ProbeRecord.read(prod_files[0])
    mem_prod = _extract_prod_record(result, tmp_path)

    for rec in (disk_prod, mem_prod):
        assert rec.num_replicas >= 1
        assert rec.bucket_capacity is not None
        assert rec.bucket_capacity >= 1
        assert rec.config["precision"] in ("single", "mixed", "double")
        assert rec.config["step_time_basis"] == "batch"
        assert rec.config["non_degeneracy_status"] == "pass"
        assert rec.config["corruption_control_status"] == "pass"
        assert float(rec.metrics["work_active_count"]) > 0.0
        assert 0.0 < float(rec.metrics["active_work_ratio"]) <= 1.0

    # ProbeRecord is frozen/immutable.
    assert dataclasses.is_dataclass(disk_prod)
    field_name = "probe_id"
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        setattr(disk_prod, field_name, "mutated")


@pytest.mark.slow
def test_run_kernel_probe_cycle_with_diag_subprocess(tmp_path: Path) -> None:
    result = _invoke_cycle("bonded_all_fused", tmp_path, run_diag=True)
    assert isinstance(result, KernelCycleResult)

    prod = _extract_prod_record(result, tmp_path)
    diag = _extract_diag_record(result, tmp_path)

    diag_files = sorted(tmp_path.rglob("*.diag.json"))
    assert diag_files, f"expected Pass B .diag.json inside {tmp_path}"
    disk_diag = ProbeRecord.read(diag_files[0])

    assert disk_diag.config["paired_prod_probe_id"] == prod.probe_id
    assert disk_diag.config["diagnostic_mode"] == "cmdbuf_off"
    assert diag.config["paired_prod_probe_id"] == prod.probe_id
    assert diag.config["diagnostic_mode"] == "cmdbuf_off"

    findings = triage_probe_bundle(prod, diag=disk_diag)
    assert isinstance(findings, list)


def test_triage_probe_bundle_all_four_provisional_rules_and_controls() -> None:
    # 1. FP64_PIPE_SATURATION: mixed/single >= 1.35x on NVIDIA L40S with x64_enabled=True
    single_rec = _synthetic_record(
        probe_id="prec-single",
        device_kind="NVIDIA L40S",
        x64_enabled=True,
        metrics={"total_step_seconds": 1.0},
        config={"precision": "single"},
    )
    mixed_slow = _synthetic_record(
        probe_id="prec-mixed",
        device_kind="NVIDIA L40S",
        x64_enabled=True,
        metrics={"total_step_seconds": 1.40},
        config={"precision": "mixed"},
    )
    fp64_findings = triage_probe_bundle(mixed_slow, precision_pair=(single_rec, mixed_slow))
    assert any(f.category is BottleneckCategory.FP64_PIPE_SATURATION for f in fp64_findings)

    mixed_fast = _synthetic_record(
        probe_id="prec-mixed-fast",
        device_kind="NVIDIA L40S",
        x64_enabled=True,
        metrics={"total_step_seconds": 1.10},
        config={"precision": "mixed"},
    )
    fp64_neg = triage_probe_bundle(mixed_fast, precision_pair=(single_rec, mixed_fast))
    assert not any(f.category is BottleneckCategory.FP64_PIPE_SATURATION for f in fp64_neg)

    # 2. REGISTER_SPILL_PRESSURE: ptxas_spill_bytes_max > 0 / ptxas_regs_max >= 160 on .diag.json
    clean_prod = _synthetic_record(probe_id="spill-prod")
    diag_spill = _synthetic_record(
        probe_id="spill-prod:diag",
        config={"diagnostic_mode": "cmdbuf_off"},
        metrics={"ptxas_spill_bytes_max": 64.0, "ptxas_regs_max": 128.0},
    )
    assert any(
        f.category is BottleneckCategory.REGISTER_SPILL_PRESSURE
        for f in triage_probe_bundle(clean_prod, diag=diag_spill)
    )

    diag_high_regs = _synthetic_record(
        probe_id="regs-prod:diag",
        config={"diagnostic_mode": "cmdbuf_off"},
        metrics={"ptxas_spill_bytes_max": 0.0, "ptxas_regs_max": 160.0},
    )
    assert any(
        f.category is BottleneckCategory.REGISTER_SPILL_PRESSURE
        for f in triage_probe_bundle(clean_prod, diag=diag_high_regs)
    )

    diag_clean_regs = _synthetic_record(
        probe_id="clean-regs:diag",
        config={"diagnostic_mode": "cmdbuf_off"},
        metrics={"ptxas_spill_bytes_max": 0.0, "ptxas_regs_max": 64.0, "ptx_lmem_bytes_max": 0.0},
    )
    assert not any(
        f.category is BottleneckCategory.REGISTER_SPILL_PRESSURE
        for f in triage_probe_bundle(clean_prod, diag=diag_clean_regs)
    )

    # 3. SPATIAL_DEAD_WORK: active_work_ratio < 0.25 with top_kernel_pct >= 30.0
    dead_prod = _synthetic_record(probe_id="dead-prod", metrics={"active_work_ratio": 0.15})
    dom_diag = _synthetic_record(
        probe_id="dead-prod:diag",
        config={"diagnostic_mode": "cmdbuf_off"},
        scopes={"morton_tile_pairs": (0.8, 1), "bonded": (0.2, 1)},
        attribution_method={"morton_tile_pairs": "op_name", "bonded": "op_name"},
    )
    dead_findings = triage_probe_bundle(dead_prod, diag=dom_diag)
    assert any(
        f.category is BottleneckCategory.SPATIAL_DEAD_WORK
        and f.target_kernel == "morton_tile_pairs"
        for f in dead_findings
    )

    # Negative controls: active_work_ratio >= 0.25 OR top_kernel_pct < 30.0
    active_prod = _synthetic_record(probe_id="active-prod", metrics={"active_work_ratio": 0.50})
    assert not any(
        f.category is BottleneckCategory.SPATIAL_DEAD_WORK
        for f in triage_probe_bundle(active_prod, diag=dom_diag)
    )
    flat_diag = _synthetic_record(
        probe_id="dead-prod:flat",
        config={"diagnostic_mode": "cmdbuf_off"},
        scopes={"k1": (0.25, 1), "k2": (0.25, 1), "k3": (0.25, 1), "k4": (0.25, 1)},
        attribution_method={"k1": "op_name", "k2": "op_name", "k3": "op_name", "k4": "op_name"},
    )
    assert not any(
        f.category is BottleneckCategory.SPATIAL_DEAD_WORK
        for f in triage_probe_bundle(dead_prod, diag=flat_diag)
    )

    # 4. ATOMIC_CONTENTION: batch_scaling_pair with eta_rep < 0.50 vs >= 0.80 negative control
    lo_b = _synthetic_record(
        probe_id="scale-lo",
        num_replicas=1,
        metrics={"total_step_seconds": 1.0},
    )
    hi_b_contended = _synthetic_record(
        probe_id="scale-hi-bad",
        num_replicas=4,
        metrics={"total_step_seconds": 10.0},  # t_rep_lo=1.0, t_rep_hi=2.5 -> eta_rep=0.40 < 0.50
    )
    atomic_pos = triage_probe_bundle(clean_prod, batch_scaling_pair=(lo_b, hi_b_contended))
    assert any(f.category is BottleneckCategory.ATOMIC_CONTENTION for f in atomic_pos)

    hi_b_good = _synthetic_record(
        probe_id="scale-hi-good",
        num_replicas=4,
        metrics={"total_step_seconds": 4.5},  # t_rep_lo=1.0, t_rep_hi=1.125 -> eta_rep=0.889 >= 0.80
    )
    atomic_neg = triage_probe_bundle(clean_prod, batch_scaling_pair=(lo_b, hi_b_good))
    assert not any(f.category is BottleneckCategory.ATOMIC_CONTENTION for f in atomic_neg)


def test_ratchet_compare_keep_mismatch_and_rejected_sidecars(tmp_path: Path) -> None:
    p_base = tmp_path / "base.prod.json"
    p_cand = tmp_path / "cand.prod.json"
    p_reg = tmp_path / "reg.prod.json"
    p_noise = tmp_path / "noise.prod.json"
    p_disp = tmp_path / "disp.prod.json"
    p_vram = tmp_path / "vram.prod.json"

    base = _synthetic_record(probe_id="k1", git_sha=SHA_A, metrics={"total_step_seconds": 1.0})
    cand_keep = _synthetic_record(probe_id="k1", git_sha=SHA_B, metrics={"total_step_seconds": 0.5})
    cand_reg = _synthetic_record(probe_id="k1", git_sha=SHA_C, metrics={"total_step_seconds": 2.0})
    cand_noise = _synthetic_record(
        probe_id="k1",
        git_sha=SHA_D,
        metrics={"total_step_seconds": 0.495, "wall_mad_seconds": 0.05},
    )
    cand_disp = _synthetic_record(
        probe_id="k1",
        git_sha=SHA_E,
        metrics={"total_step_seconds": 0.5, "n_executions": 25.0},
    )
    cand_vram = _synthetic_record(
        probe_id="k1",
        git_sha=SHA_F,
        metrics={"total_step_seconds": 0.5, "peak_vram_bytes": 2048.0},
    )

    for rec, path in (
        (base, p_base),
        (cand_keep, p_cand),
        (cand_reg, p_reg),
        (cand_noise, p_noise),
        (cand_disp, p_disp),
        (cand_vram, p_vram),
    ):
        rec.write(path)

    ptr = tmp_path / "baseline.pointer.json"
    rej_dir = tmp_path / "rejected"
    rej_dir.mkdir()

    # Exercise prolix.profiling.loop.run_ratchet_compare on KEEP -> advances pointer
    loop_res = _invoke_ratchet_compare(
        p_base,
        p_cand,
        pointer_path=ptr,
        rejected_dir=rej_dir,
        initialize=True,
    )
    loop_verdict = getattr(loop_res, "verdict", loop_res)
    if isinstance(loop_verdict, DeltaVerdict):
        assert loop_verdict.status is VerdictStatus.KEEP
        assert loop_verdict.promotable is True
    ptr_payload = json.loads(ptr.read_text(encoding="utf-8"))
    assert ptr_payload["git_sha"] == SHA_B
    assert ptr_payload["previous_sha"] == SHA_A

    # Chain mismatch raises ClaimValidityError
    verdict_keep = compare_probe_pair(base, cand_keep, hold_fixed_config=("fn", "precision"))
    assert verdict_keep.status is VerdictStatus.KEEP
    with pytest.raises(ClaimValidityError, match="continuity"):
        update_baseline_pointer(ptr, verdict_keep, p_cand, initialize=False)
    with pytest.raises(ClaimValidityError):
        _invoke_ratchet_compare(
            p_base,
            p_cand,
            pointer_path=ptr,
            rejected_dir=rej_dir,
            initialize=False,
        )

    # REVERT_REGRESSION / REVERT_NOISE / REJECT_DISPATCH / REJECT_VRAM emit .verdict.json
    cases: tuple[tuple[ProbeRecord, Path, VerdictStatus], ...] = (
        (cand_reg, p_reg, VerdictStatus.REVERT_REGRESSION),
        (cand_noise, p_noise, VerdictStatus.REVERT_NOISE),
        (cand_disp, p_disp, VerdictStatus.REJECT_DISPATCH),
        (cand_vram, p_vram, VerdictStatus.REJECT_VRAM),
    )
    for bad_rec, bad_path, expected_status in cases:
        verdict = compare_probe_pair(
            cand_keep,
            bad_rec,
            hold_fixed_config=("fn", "precision"),
        )
        assert verdict.status is expected_status
        assert verdict.promotable is False
        sidecar = update_baseline_pointer(ptr, verdict, bad_path, rejected_dir=rej_dir)
        assert sidecar.parent == rej_dir
        assert sidecar.name.endswith(".verdict.json")
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        assert data["status"] == expected_status.value
        assert data["promotable"] is False

    # Also verify run_ratchet_compare writes a rejected sidecar on regression
    loop_rej_dir = tmp_path / "loop_rejected"
    loop_rej_dir.mkdir()
    reg_loop_res = _invoke_ratchet_compare(
        p_cand,
        p_reg,
        pointer_path=ptr,
        rejected_dir=loop_rej_dir,
        initialize=False,
    )
    reg_verdict = getattr(reg_loop_res, "verdict", reg_loop_res)
    if isinstance(reg_verdict, DeltaVerdict):
        assert reg_verdict.status is VerdictStatus.REVERT_REGRESSION
        assert reg_verdict.promotable is False
    loop_sidecars = list(loop_rej_dir.glob("*.verdict.json"))
    assert len(loop_sidecars) == 1
    assert json.loads(loop_sidecars[0].read_text(encoding="utf-8"))["status"] == "revert_regression"
    # Pointer stays pinned to SHA_B
    assert json.loads(ptr.read_text(encoding="utf-8"))["git_sha"] == SHA_B


@pytest.mark.slow
def test_run_kernel_opt_probe_cli_cpu_smoke(tmp_path: Path) -> None:
    script_path = REPO_ROOT / "scripts" / "benchmarks" / "run_kernel_opt_probe.py"
    assert script_path.is_file(), f"Missing benchmark driver {script_path}"

    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XTRAX_GIT_SHA"] = SHA_A
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "src"), str(REPO_ROOT), env.get("PYTHONPATH", "")]
    ).strip(os.pathsep)

    help_proc = subprocess.run(  # noqa: S603
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    help_text = help_proc.stdout + "\n" + help_proc.stderr

    def _dir_flags(out_file: Path, sub: Path) -> list[str]:
        flags: list[str] = []
        if "--out" in help_text:
            flags.extend(["--out", str(out_file)])
        if "--out-dir" in help_text:
            flags.extend(["--out-dir", str(sub / "baselines")])
        if "--diag-dir" in help_text:
            flags.extend(["--diag-dir", str(sub / "diagnostics")])
        if "--rejected-dir" in help_text:
            flags.extend(["--rejected-dir", str(sub / "rejected")])
        if "--telemetry-log-dir" in help_text:
            flags.extend(["--telemetry-log-dir", str(sub / "telemetry")])
        return flags

    # 1. --mode controls --cpu-smoke
    ctrl_sub = tmp_path / "controls_run"
    ctrl_sub.mkdir()
    controls_out = ctrl_sub / "controls.json"
    ctrl_cmd = [
        sys.executable,
        str(script_path),
        "--mode",
        "controls",
        "--cpu-smoke",
        *_dir_flags(controls_out, ctrl_sub),
    ]
    ctrl_proc = subprocess.run(  # noqa: S603
        ctrl_cmd,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        check=False,
    )
    assert ctrl_proc.returncode == 0, ctrl_proc.stderr

    assert controls_out.is_file(), f"Expected controls summary at {controls_out}"
    ctrl_payload = json.loads(controls_out.read_text(encoding="utf-8"))
    assert ctrl_payload["schema_version"] == "prolix_kernel_opt_probe_v1"
    assert ctrl_payload["mode"] == "controls"
    assert ctrl_payload["cpu_smoke"] is True
    assert ctrl_payload["controls_held"] is True
    assert ctrl_payload["work_drop_rejected"] is True
    assert ctrl_payload["negative_controls"]["held"] is True

    # 2. --mode baseline --cpu-smoke
    base_sub = tmp_path / "baseline_run"
    base_sub.mkdir()
    baseline_out = base_sub / "baseline.json"
    base_cmd = [
        sys.executable,
        str(script_path),
        "--mode",
        "baseline",
        "--cpu-smoke",
        *_dir_flags(baseline_out, base_sub),
    ]
    if "--kernels" in help_text:
        base_cmd.extend(["--kernels", "bonded_all_fused"])
    if "--precisions" in help_text:
        base_cmd.extend(["--precisions", "single"])
    if "--batch-sizes" in help_text:
        base_cmd.extend(["--batch-sizes", "1"])
    if "--no-diag" in help_text:
        base_cmd.append("--no-diag")

    base_proc = subprocess.run(  # noqa: S603
        base_cmd,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        check=False,
    )
    assert base_proc.returncode == 0, base_proc.stderr
    assert baseline_out.is_file(), f"Expected baseline summary at {baseline_out}"

    base_payload = json.loads(baseline_out.read_text(encoding="utf-8"))
    assert base_payload["schema_version"] == "prolix_kernel_opt_probe_v1"
    assert base_payload["mode"] == "baseline"
    assert base_payload["cpu_smoke"] is True
    assert base_payload["controls_held"] is True
    assert base_payload["work_drop_rejected"] is True
    assert base_payload["parity_all_passed"] is True
    assert base_payload["self_noise_ok"] is True
    assert base_payload["n_kernels_probed"] >= 1
    assert len(base_payload["cycles"]) >= 1

    prod_files = sorted(base_sub.rglob("*.prod.json"))
    assert prod_files, f"Expected .prod.json under {base_sub}"
    rec = ProbeRecord.read(prod_files[0])
    assert rec.probe_id
    assert rec.config["non_degeneracy_status"] == "pass"
    assert rec.config["corruption_control_status"] == "pass"
    assert float(rec.metrics["work_active_count"]) > 0.0
    assert 0.0 < float(rec.metrics["active_work_ratio"]) <= 1.0


@pytest.mark.slow
def test_run_kernel_probe_cycle_isolate_passes_uses_parity_worker(tmp_path: Path) -> None:
    result = _invoke_cycle(
        "bonded_all_fused",
        tmp_path,
        run_diag=False,
        isolate_passes=True,
    )
    assert result.parity.merged_config()["non_degeneracy_status"] == "pass"
    assert result.parity.merged_config()["corruption_control_status"] == "pass"
    assert result.parity.export_status == "pass"
    assert result.prod_record.x64_enabled is False


def test_run_ratchet_compare_direct_initialize_and_advance(tmp_path: Path) -> None:
    p_base = tmp_path / "base.prod.json"
    p_cand = tmp_path / "cand.prod.json"
    ptr = tmp_path / "ratchet.pointer.json"
    rej = tmp_path / "rejected"
    rej.mkdir()

    _synthetic_record(
        probe_id="k1",
        git_sha=SHA_A,
        metrics={"total_step_seconds": 1.0},
    ).write(p_base)
    _synthetic_record(
        probe_id="k1",
        git_sha=SHA_B,
        metrics={"total_step_seconds": 0.5},
    ).write(p_cand)

    verdict = run_ratchet_compare(
        p_base,
        p_cand,
        ratchet_pointer=ptr,
        rejected_dir=rej,
        hold_fixed_config=("fn", "precision"),
        initialize=True,
    )
    assert verdict.status is VerdictStatus.KEEP
    assert json.loads(ptr.read_text(encoding="utf-8"))["git_sha"] == SHA_B


@pytest.mark.slow
def test_baseline_cli_fails_when_cycle_fails_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.benchmarks import run_kernel_opt_probe as cli_mod

    monkeypatch.setattr(cli_mod, "_cycle_parity_ok", lambda _res: False)
    out_json = tmp_path / "failed_baseline.json"
    rc = cli_mod.main(
        [
            "--mode",
            "baseline",
            "--cpu-smoke",
            "--kernels",
            "bonded_all_fused",
            "--precisions",
            "single",
            "--batch-sizes",
            "1",
            "--no-diag",
            "--out",
            str(out_json),
            "--out-dir",
            str(tmp_path / "baselines"),
            "--diag-dir",
            str(tmp_path / "diagnostics"),
            "--rejected-dir",
            str(tmp_path / "rejected"),
            "--telemetry-log-dir",
            str(tmp_path / "telemetry"),
        ]
    )
    assert rc == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["parity_all_passed"] is False
    assert payload["cycles"][0]["parity_passed"] is False


def test_run_ratchet_compare_uses_precision_aware_spec_parity_contract(tmp_path: Path) -> None:
    cases = [
        ("e2e_explicit_step", "single", "10001", 1.6e-3, VerdictStatus.KEEP),
        ("e2e_explicit_step", "mixed", "11001", 1.6e-3, VerdictStatus.REJECT_PARITY),
        ("baoab_interstep", "single", "20001", 9.9e-3, VerdictStatus.KEEP),
        ("baoab_interstep", "mixed", "21001", 9.9e-3, VerdictStatus.REJECT_PARITY),
    ]
    for idx, (kernel, precision, scale, rel_err, expected_status) in enumerate(cases):
        case_dir = tmp_path / f"case_{idx}"
        rej = case_dir / "rejected"
        rej.mkdir(parents=True)
        p_base = case_dir / "base.prod.json"
        p_cand = case_dir / "cand.prod.json"
        ptr = case_dir / "ratchet.pointer.json"
        cfg = {
            "kernel": kernel,
            "precision": precision,
            "scale": scale,
        }
        _synthetic_record(
            probe_id=f"prolix.{kernel}.{precision}",
            git_sha=SHA_A,
            metrics={"total_step_seconds": 1.0, "parity_rel_err": rel_err},
            config=cfg,
        ).write(p_base)
        _synthetic_record(
            probe_id=f"prolix.{kernel}.{precision}",
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "parity_rel_err": rel_err},
            config=cfg,
        ).write(p_cand)

        verdict = run_ratchet_compare(
            p_base,
            p_cand,
            ratchet_pointer=ptr,
            rejected_dir=rej,
            initialize=True,
        )
        assert verdict.status is expected_status, (kernel, precision, verdict.reasons)


def test_live_compare_self_check_uses_precision_aware_parity_contract() -> None:
    import importlib.util
    from types import SimpleNamespace

    probe_path = REPO_ROOT / "scripts" / "benchmarks" / "run_kernel_opt_probe.py"
    spec = importlib.util.spec_from_file_location("run_kernel_opt_probe_test_mod", probe_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rec = _synthetic_record(
        probe_id="prolix.baoab_interstep.dhfr_24k.B1.single",
        metrics={
            "total_step_seconds": 1.663e-4,
            "parity_rel_err": 7.72e-3,
            "work_active_count": 23558.0,
        },
        config={
            "kernel": "baoab_interstep",
            "precision": "single",
            "scale": "20001",
        },
    )
    checks = mod._run_live_compare_self_check([SimpleNamespace(prod_record=rec)], allow_dirty=False)
    assert checks["self_noise_ok"] is True
    assert checks["self_status"] == VerdictStatus.REVERT_NOISE.value
    assert checks["live_work_drop_ok"] is True
    assert checks["live_work_drop_status"] == VerdictStatus.REJECT_PARITY.value


def test_resolve_cell_n_wall_elevates_micro_kernels_on_gpu() -> None:
    import importlib.util

    probe_path = REPO_ROOT / "scripts" / "benchmarks" / "run_kernel_opt_probe.py"
    spec = importlib.util.spec_from_file_location("run_kernel_opt_probe_nwall_mod", probe_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for micro in ("gbsa_tile", "spme_spread_gather", "bonded_all_fused", "baoab_interstep"):
        assert mod._resolve_cell_n_wall(micro, 5, 15, cpu_smoke=False) == 15
        assert mod._resolve_cell_n_wall(micro, 2, 15, cpu_smoke=True) == 2

    for macro in ("morton_tile_pairs", "ragged_tile_pairs", "e2e_explicit_step"):
        assert mod._resolve_cell_n_wall(macro, 5, 15, cpu_smoke=False) == 5
        assert mod._resolve_cell_n_wall(macro, 2, 15, cpu_smoke=True) == 2
