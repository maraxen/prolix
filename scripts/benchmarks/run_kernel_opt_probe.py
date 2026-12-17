# ruff: noqa: E402
"""Bathos-tracked closed-loop GPU kernel optimization driver for Prolix."""

import argparse
import dataclasses
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
  sys.path.insert(0, str(ROOT / "src"))

import jax
import jaxlib
from xtrax.cli.profile_verb import _EXEMPT_DIFF_CONFIG_KEYS
from xtrax.profiling.claims import ClaimValidityError
from xtrax.profiling.compare import DeltaVerdict, VerdictStatus, compare_probe_pair
from xtrax.profiling.controls import run_negative_controls
from xtrax.profiling.kernel_probe import compute_precision_ratio
from xtrax.profiling.record import ProbeRecord, normalize_device_kind
from xtrax.profiling.triage import BottleneckFinding, triage_probe_bundle
from xtrax.telemetry.profiling_events import (
  AlgedonicSignal,
  collect_triage_shadow_checks,
  detect_algedonic_signals,
  read_rejected_verdicts,
  read_telemetry_events,
)

from prolix.profiling.loop import (
  KernelCycleResult,
  resolve_parity_contract,
  run_kernel_probe_cycle,
  run_ratchet_compare,
  sanitize_probe_id,
)
from prolix.profiling.specs import (
  KERNEL_PROBE_SPECS,
  SYSTEM_PRESETS,
  KernelProbeSpec,
  encode_scale,
)

DEFAULT_BASELINE_KERNELS: tuple[str, ...] = (
  "morton_tile_pairs",
  "spme_spread_gather",
  "bonded_all_fused",
  "gbsa_tile",
  "ragged_tile_pairs",
  "baoab_interstep",
  "e2e_explicit_step",
)

_MICRO_KERNELS: frozenset[str] = frozenset(
  {
    "gbsa_tile",
    "spme_spread_gather",
    "bonded_all_fused",
    "baoab_interstep",
  }
)


def _resolve_cell_n_wall(
  spec_name: str,
  eff_n_wall: int,
  micro_n_wall: int,
  *,
  cpu_smoke: bool,
) -> int:
  if cpu_smoke:
    return eff_n_wall
  if spec_name in _MICRO_KERNELS:
    return max(int(eff_n_wall), int(micro_n_wall))
  return eff_n_wall


def _xtrax_version() -> str:
  try:
    return importlib.metadata.version("xtrax")
  except importlib.metadata.PackageNotFoundError:
    return "unknown"


def _resolve_hardware_tags(gpu_tag: str, cpu_smoke: bool) -> tuple[str, str]:
  devices = jax.devices()
  if not devices:
    return ("cpu_smoke" if cpu_smoke else "cpu"), "unknown"
  dev0 = devices[0]
  raw_kind = str(getattr(dev0, "device_kind", "cpu"))
  platform = str(getattr(dev0, "platform", "cpu"))
  if gpu_tag != "auto":
    return gpu_tag, raw_kind
  if cpu_smoke or platform != "gpu":
    return ("cpu_smoke" if cpu_smoke else "cpu"), raw_kind
  return normalize_device_kind(raw_kind), raw_kind


def _synthetic_baseline_record() -> ProbeRecord:
  return ProbeRecord(
    probe_id="prolix.synthetic_control.baseline",
    stage=1,
    n_atoms=64,
    platform="cpu",
    git_sha="a" * 40,
    x64_enabled=False,
    xla_flags="",
    jax_version=jax.__version__,
    jaxlib_version=jaxlib.__version__,
    device_kind=None,
    config={
      "kernel": "synthetic_control",
      "step_time_basis": "batch",
      "non_degeneracy_status": "pass",
      "corruption_control_status": "pass",
    },
    metrics={
      "total_step_seconds": 1.0,
      "n_executions": 1.0,
      "n_compilations": 0.0,
      "output_l2_norm": 1.0,
      "parity_rel_err": 0.0,
      "corruption_rel_err": 0.5,
      "work_active_count": 1000.0,
    },
  )


def _verify_work_drop_control() -> dict[str, Any]:
  base = _synthetic_baseline_record()
  dropped = dataclasses.replace(
    base,
    probe_id="prolix.synthetic_control.work_drop_0.5x",
    git_sha="b" * 40,
    metrics={**base.metrics, "total_step_seconds": 0.5, "work_active_count": 500.0},
  )
  verdict = compare_probe_pair(base, dropped, hold_fixed_config=("kernel",))
  return {
    "rejected": verdict.status is VerdictStatus.REJECT_PARITY,
    "status": verdict.status.value,
    "reasons": list(verdict.reasons),
  }


def _verify_silent_corruption_control() -> dict[str, Any]:
  base = _synthetic_baseline_record()
  silent_ctrl = dataclasses.replace(
    base,
    probe_id="prolix.synthetic_control.silent_corruption",
    git_sha="c" * 40,
    config={**base.config, "corruption_control_status": "fail"},
    metrics={**base.metrics, "total_step_seconds": 0.5, "corruption_rel_err": 0.0},
  )
  parity_drift = dataclasses.replace(
    base,
    probe_id="prolix.synthetic_control.parity_drift",
    git_sha="d" * 40,
    metrics={**base.metrics, "parity_rel_err": 0.5},
  )
  v_silent = compare_probe_pair(base, silent_ctrl, hold_fixed_config=("kernel",))
  v_drift = compare_probe_pair(base, parity_drift, hold_fixed_config=("kernel",))
  return {
    "rejected": (
      v_silent.status is VerdictStatus.REJECT_PARITY
      and v_drift.status is VerdictStatus.REJECT_PARITY
    ),
    "silent_control_status": v_silent.status.value,
    "parity_drift_status": v_drift.status.value,
  }


def _collect_algedonic_signals(
  telemetry_log_dir: Path,
  rejected_dir: Path,
) -> list[AlgedonicSignal]:
  events = read_telemetry_events(telemetry_log_dir) if telemetry_log_dir.is_dir() else []
  verdicts = read_rejected_verdicts(rejected_dir) if rejected_dir.is_dir() else []
  shadow_checks = collect_triage_shadow_checks(
    telemetry_log_dir if telemetry_log_dir.is_dir() else None,
    repo_root=ROOT,
  )
  return detect_algedonic_signals(events, verdicts=verdicts, shadow_checks=shadow_checks)


def _serialize_signal(sig: AlgedonicSignal) -> dict[str, Any]:
  return {
    "kind": sig.kind.value,
    "severity": sig.severity,
    "summary": sig.summary,
    "evidence": sig.evidence,
    "recommended_action": sig.recommended_action,
    "demote_feature": sig.demote_feature,
  }


def _serialize_finding(finding: BottleneckFinding) -> dict[str, Any]:
  return {
    "category": finding.category.value,
    "severity": finding.severity,
    "target_kernel": finding.target_kernel,
    "evidence": dict(finding.evidence),
    "summary": finding.summary,
    "playbook_ref": finding.playbook_ref,
    "threshold_status": finding.threshold_status,
  }


def _spec_lookup() -> dict[str, KernelProbeSpec]:
  if isinstance(KERNEL_PROBE_SPECS, dict):
    return dict(KERNEL_PROBE_SPECS)
  return {spec.name: spec for spec in KERNEL_PROBE_SPECS}


def _parse_csv(raw: str) -> list[str]:
  return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _resolve_kernels(raw_kernels: str, spec_map: dict[str, KernelProbeSpec]) -> list[KernelProbeSpec]:
  if raw_kernels.strip().lower() == "all":
    ordered = [spec_map[name] for name in DEFAULT_BASELINE_KERNELS if name in spec_map]
    extras = [spec for name, spec in spec_map.items() if name not in DEFAULT_BASELINE_KERNELS]
    return ordered + extras
  names = _parse_csv(raw_kernels)
  unknown = [name for name in names if name not in spec_map]
  if unknown:
    raise ValueError(f"Unknown kernel(s) {unknown}; available={sorted(spec_map)}")
  return [spec_map[name] for name in names]


def _resolve_systems(raw_systems: str | None, cpu_smoke: bool) -> list[tuple[int, str]]:
  if raw_systems is None:
    if cpu_smoke:
      return [(0, SYSTEM_PRESETS[0])]
    return sorted(SYSTEM_PRESETS.items())
  chosen = _parse_csv(raw_systems)
  index_by_name = {name: idx for idx, name in SYSTEM_PRESETS.items()}
  unknown = [name for name in chosen if name not in index_by_name]
  if unknown:
    raise ValueError(f"Unknown system(s) {unknown}; available={list(index_by_name)}")
  return [(index_by_name[name], name) for name in chosen]


def _resolve_batch_sizes(raw_batch_sizes: str, cpu_smoke: bool) -> list[int]:
  if cpu_smoke and raw_batch_sizes.strip() == "1,16":
    return [1, 2]
  sizes = [int(tok) for tok in _parse_csv(raw_batch_sizes)]
  if not sizes or any(b < 1 for b in sizes):
    raise ValueError(f"Invalid --batch-sizes={raw_batch_sizes!r}; all values must be >= 1")
  return sizes


_DEFAULT_GPU_BASELINE_CELLS: dict[str, tuple[tuple[str, tuple[int, ...], tuple[str, ...]], ...]] = {
  "morton_tile_pairs": (
    ("1uao_2k", (1, 16), ("single",)),
    ("dhfr_24k", (1, 16), ("single",)),
  ),
  "spme_spread_gather": (
    ("1uao_2k", (1,), ("single",)),
    ("dhfr_24k", (1,), ("single",)),
  ),
  "bonded_all_fused": (
    ("1uao_2k", (1,), ("single",)),
    ("dhfr_24k", (1,), ("single",)),
  ),
  "gbsa_tile": (("gbsa_5dfr", (1,), ("single",)),),
  "ragged_tile_pairs": (("triclinic_water", (1, 4), ("single",)),),
  "baoab_interstep": (("dhfr_24k", (1,), ("single", "mixed")),),
  "e2e_explicit_step": (
    ("1uao_2k", (1, 16), ("single", "mixed")),
    ("dhfr_24k", (1, 16), ("single", "mixed")),
  ),
}


def _expand_baseline_cells(
  args: argparse.Namespace,
  kernels: Sequence[KernelProbeSpec],
) -> list[tuple[KernelProbeSpec, int, str, str, int]]:
  """Expand `(spec, sys_idx, sys_name, precision, num_replicas)` cells for baseline capture."""
  index_by_name = {name: idx for idx, name in SYSTEM_PRESETS.items()}
  using_default_grid = (
    args.systems is None
    and args.precisions.strip() == "single,mixed"
    and args.batch_sizes.strip() == "1,16"
  )
  cells: list[tuple[KernelProbeSpec, int, str, str, int]] = []
  if not args.cpu_smoke and using_default_grid:
    for spec in kernels:
      cell_specs = _DEFAULT_GPU_BASELINE_CELLS.get(spec.name)
      if cell_specs is None:
        sys_name = SYSTEM_PRESETS[0]
        cell_specs = ((sys_name, (1,), ("single",)),)
      for sys_name, b_list, p_list in cell_specs:
        sys_idx = index_by_name[sys_name]
        for prec in p_list:
          for b in b_list:
            cells.append((spec, sys_idx, sys_name, prec, b))
    return cells

  systems = _resolve_systems(args.systems, args.cpu_smoke)
  precisions = _parse_csv(args.precisions)
  batch_sizes = _resolve_batch_sizes(args.batch_sizes, args.cpu_smoke)
  for spec in kernels:
    spec_precs = (
      [p for p in precisions if spec.supports_mixed or p == "single"]
      if using_default_grid
      else precisions
    ) or ["single"]
    spec_batches = (
      batch_sizes
      if (not using_default_grid or spec.supports_batch_scaling)
      else [batch_sizes[0]]
    )
    for sys_idx, sys_name in systems:
      for prec in spec_precs:
        for b in spec_batches:
          cells.append((spec, sys_idx, sys_name, prec, b))
  return cells


def _cycle_parity_ok(res: KernelCycleResult) -> bool:
  cfg = res.prod_record.config
  return (
    cfg.get("non_degeneracy_status") == "pass"
    and cfg.get("corruption_control_status") == "pass"
    and cfg.get("vjp_parity_status") != "fail"
    and cfg.get("export_guardrail_status") != "fail"
  )


def _cycle_summary(res: KernelCycleResult) -> dict[str, Any]:
  return {
    "spec_name": res.spec_name,
    "scale": res.scale,
    "probe_id": res.prod_record.probe_id,
    "prod_record_path": str(res.prod_record_path),
    "diag_record_path": str(res.diag_record_path) if res.diag_record_path is not None else None,
    "shadow_subject_key": res.shadow_subject_key,
    "parity_passed": _cycle_parity_ok(res),
    "ptx_capture_status": res.ptx_capture_status,
    "ptx_spill_source": res.ptx_spill_source,
    "diag_skipped_reason": res.diag_skipped_reason,
    "metrics": dict(res.prod_record.metrics),
    "config": dict(res.prod_record.config),
    "findings": [_serialize_finding(f) for f in res.findings],
  }


def _resolve_git_provenance() -> tuple[str, bool]:
  """Return ``(git_sha, git_dirty)`` for Bathos sidecar provenance."""
  try:
    sha_proc = subprocess.run(  # noqa: S603
      ["git", "rev-parse", "HEAD"],
      cwd=ROOT,
      capture_output=True,
      text=True,
      timeout=5,
      check=False,
    )
    sha = sha_proc.stdout.strip() or "unknown"
  except Exception:
    sha = "unknown"
  try:
    st_proc = subprocess.run(  # noqa: S603
      ["git", "status", "--porcelain"],
      cwd=ROOT,
      capture_output=True,
      text=True,
      timeout=5,
      check=False,
    )
    dirty = bool(st_proc.stdout.strip()) if st_proc.returncode == 0 else False
  except Exception:
    dirty = False
  return sha, dirty


def _cycle_margin_summary(results: Sequence[KernelCycleResult]) -> tuple[float, bool]:
  """Return ``(max_margin_burn, all_finite)`` across probed cycle metrics."""
  burns: list[float] = []
  all_finite = True
  for res in results:
    for val in res.prod_record.metrics.values():
      if isinstance(val, (int, float)) and not math.isfinite(float(val)):
        all_finite = False
    mb = res.prod_record.metrics.get("parity_max_margin_burn")
    if isinstance(mb, (int, float)):
      fmb = float(mb)
      if not math.isfinite(fmb):
        all_finite = False
      else:
        burns.append(fmb)
  return max(burns, default=0.0), all_finite


def _base_payload(
  *,
  mode: str,
  gpu_tag: str,
  device_kind: str,
  cpu_smoke: bool,
  controls_held: bool,
  work_drop_rejected: bool,
  parity_all_passed: bool,
  self_noise_ok: bool,
  n_kernels_probed: int,
  n_findings: int,
  signals: Sequence[AlgedonicSignal],
  t_start: float,
  verdict_status: str = "",
  promotable: bool = False,
  all_finite: bool = True,
  max_margin_burn: float = 0.0,
  margin_burn_delta: float = 0.0,
) -> dict[str, Any]:
  git_sha, git_dirty = _resolve_git_provenance()
  return {
    "schema_version": "prolix_kernel_opt_probe_v1",
    "mode": mode,
    "gpu_tag": gpu_tag,
    "device_kind": device_kind,
    "git_sha": git_sha,
    "git_dirty": git_dirty,
    "all_finite": bool(all_finite),
    "max_margin_burn": float(max_margin_burn),
    "margin_burn_delta": float(margin_burn_delta),
    "jax_version": jax.__version__,
    "xtrax_version": _xtrax_version(),
    "cpu_smoke": bool(cpu_smoke),
    "controls_held": bool(controls_held),
    "work_drop_rejected": bool(work_drop_rejected),
    "parity_all_passed": bool(parity_all_passed),
    "self_noise_ok": bool(self_noise_ok),
    "n_kernels_probed": int(n_kernels_probed),
    "n_findings": int(n_findings),
    "n_algedonic_signals": len(signals),
    "total_wall_s": float(time.perf_counter() - t_start),
    "verdict_status": verdict_status,
    "promotable": bool(promotable),
    "algedonic_signals": [_serialize_signal(s) for s in signals],
  }


def _write_summary(out_path: Path, payload: dict[str, Any]) -> None:
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _apply_probe_env_overrides(args: argparse.Namespace) -> dict[str, str]:
  """Propagate optional cutoff/grid/chunk-mask probe overrides to worker subprocesses."""
  extra_cfg: dict[str, str] = {}
  if args.cutoff is not None:
    os.environ["PROLIX_PROBE_CUTOFF_A"] = str(float(args.cutoff))
    extra_cfg["cutoff_a"] = str(float(args.cutoff))
  else:
    os.environ.pop("PROLIX_PROBE_CUTOFF_A", None)
  if args.prolate_grid is not None:
    os.environ["PROLIX_PROBE_PROLATE_GRID"] = str(args.prolate_grid)
    extra_cfg["prolate_grid"] = str(args.prolate_grid)
  else:
    os.environ.pop("PROLIX_PROBE_PROLATE_GRID", None)
  if args.pair_chunk_mask != "auto":
    os.environ["PROLIX_PROBE_PAIR_CHUNK_MASK"] = str(args.pair_chunk_mask)
    extra_cfg["pair_chunk_mask"] = str(args.pair_chunk_mask)
  else:
    os.environ.pop("PROLIX_PROBE_PAIR_CHUNK_MASK", None)
  pme_order = getattr(args, "pme_order", None)
  if pme_order is not None:
    os.environ["PROLIX_PROBE_PME_ORDER"] = str(int(pme_order))
    extra_cfg["pme_order"] = str(int(pme_order))
  else:
    os.environ.pop("PROLIX_PROBE_PME_ORDER", None)
  return extra_cfg


def _run_controls_mode(args: argparse.Namespace, t_start: float) -> tuple[dict[str, Any], int]:
  extra_cfg = _apply_probe_env_overrides(args)
  gpu_tag, device_kind = _resolve_hardware_tags(args.gpu_tag, args.cpu_smoke)
  neg_report = run_negative_controls(batch_sizes=(4, 16))
  work_drop = _verify_work_drop_control()
  corruption = _verify_silent_corruption_control()

  smoke_summary: dict[str, Any] | None = None
  smoke_findings = 0
  n_probed = 0
  parity_all_passed = True
  if args.smoke_kernel is not None:
    spec_map = _spec_lookup()
    if args.smoke_kernel not in spec_map:
      raise ValueError(f"Unknown --smoke-kernel={args.smoke_kernel!r}; available={sorted(spec_map)}")
    spec = spec_map[args.smoke_kernel]
    scale = spec.default_scale if args.cpu_smoke else spec.gpu_default_scale
    eff_stage = 1 if args.cpu_smoke else None
    cycle_res = run_kernel_probe_cycle(
      spec,
      scale=scale,
      out_dir=args.out_dir,
      diag_dir=args.diag_dir,
      stage=eff_stage,
      n_steady=args.n_steady,
      n_wall=args.n_wall,
      run_diag=not args.no_diag,
      capture_ptx=(False if args.cpu_smoke else not args.no_ptx),
      check_vjp=not args.no_vjp,
      check_export=not args.no_export,
      isolate_passes=(not args.cpu_smoke),
      extra_config=(extra_cfg or None),
      repo_root=ROOT,
      telemetry_log_dir=args.telemetry_log_dir,
    )
    n_probed = 1
    smoke_findings = len(cycle_res.findings)
    parity_all_passed = _cycle_parity_ok(cycle_res)
    smoke_summary = _cycle_summary(cycle_res)

  signals = _collect_algedonic_signals(args.telemetry_log_dir, args.rejected_dir)
  controls_held = bool(neg_report.held and corruption["rejected"])
  work_drop_rejected = bool(work_drop["rejected"])

  smoke_cycles = [cycle_res] if smoke_summary is not None else []
  max_burn, all_finite = _cycle_margin_summary(smoke_cycles)
  payload = _base_payload(
    mode="controls",
    gpu_tag=gpu_tag,
    device_kind=device_kind,
    cpu_smoke=args.cpu_smoke,
    controls_held=controls_held,
    work_drop_rejected=work_drop_rejected,
    parity_all_passed=parity_all_passed,
    self_noise_ok=True,
    n_kernels_probed=n_probed,
    n_findings=smoke_findings,
    signals=signals,
    t_start=t_start,
    all_finite=all_finite,
    max_margin_burn=max_burn,
    margin_burn_delta=0.0,
  )
  payload.update(
    {
      "held": controls_held,
      "controls": {
        "held": neg_report.held,
        "threshold": neg_report.threshold,
        "batch_sizes": list(neg_report.batch_sizes),
        "reasons": list(neg_report.reasons),
        "measurements": [dataclasses.asdict(m) for m in neg_report.measurements],
      },
      "negative_controls": {
        "held": neg_report.held,
        "threshold": neg_report.threshold,
        "batch_sizes": list(neg_report.batch_sizes),
        "reasons": list(neg_report.reasons),
        "measurements": [dataclasses.asdict(m) for m in neg_report.measurements],
      },
      "work_drop_control": work_drop,
      "silent_corruption_control": corruption,
      "smoke_kernel_result": smoke_summary,
    }
  )
  ok = controls_held and work_drop_rejected and parity_all_passed and len(signals) == 0
  return payload, (0 if ok else 1)


def _evaluate_paired_triages(
  by_cell: dict[tuple[str, str, str, int], KernelCycleResult],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
  precision_pairs: list[dict[str, Any]] = []
  batch_pairs: list[dict[str, Any]] = []
  extra_findings = 0

  prec_groups = sorted({(k, s, b) for k, s, _p, b in by_cell})
  for k_name, sys_name, b in prec_groups:
    s_res = by_cell.get((k_name, sys_name, "single", b))
    m_res = by_cell.get((k_name, sys_name, "mixed", b))
    if s_res is None or m_res is None:
      continue
    entry: dict[str, Any] = {"kernel": k_name, "system": sys_name, "batch_size": b}
    try:
      ratio = compute_precision_ratio(
        s_res.prod_record,
        m_res.prod_record,
        hold_fixed_config=("kernel", "system"),
      )
      findings = triage_probe_bundle(
        m_res.prod_record,
        diag=m_res.diag_record,
        precision_pair=(s_res.prod_record, m_res.prod_record),
      )
      extra_findings += len(findings)
      entry.update(
        {
          "mixed_over_single_ratio": ratio,
          "findings": [_serialize_finding(f) for f in findings],
        }
      )
    except ClaimValidityError as exc:
      entry["error"] = str(exc)
    precision_pairs.append(entry)

  batch_groups: dict[tuple[str, str, str], list[int]] = {}
  for k_name, sys_name, prec, b in by_cell:
    batch_groups.setdefault((k_name, sys_name, prec), []).append(b)
  for (k_name, sys_name, prec), bs in sorted(batch_groups.items()):
    if len(bs) < 2:
      continue
    b_lo, b_hi = min(bs), max(bs)
    lo_res = by_cell[(k_name, sys_name, prec, b_lo)]
    hi_res = by_cell[(k_name, sys_name, prec, b_hi)]
    lo_t = float(lo_res.prod_record.metrics.get("total_step_seconds", 0.0))
    hi_t = float(hi_res.prod_record.metrics.get("total_step_seconds", 0.0))
    eta_rep = ((lo_t / b_lo) / (hi_t / b_hi)) if (lo_t > 0.0 and hi_t > 0.0) else None
    entry = {
      "kernel": k_name,
      "system": sys_name,
      "precision": prec,
      "b_lo": b_lo,
      "b_hi": b_hi,
      "eta_rep": eta_rep,
    }
    try:
      findings = triage_probe_bundle(
        hi_res.prod_record,
        diag=hi_res.diag_record,
        batch_scaling_pair=(lo_res.prod_record, hi_res.prod_record),
      )
      extra_findings += len(findings)
      entry["findings"] = [_serialize_finding(f) for f in findings]
    except ClaimValidityError as exc:
      entry["error"] = str(exc)
    batch_pairs.append(entry)

  return precision_pairs, batch_pairs, extra_findings


def _run_live_compare_self_check(
  results: Sequence[KernelCycleResult],
  *,
  allow_dirty: bool,
) -> dict[str, Any]:
  if not results:
    return {"self_noise_ok": False, "live_work_drop_ok": False, "reason": "no_probed_records"}
  rec = results[0].prod_record
  hold_fixed = tuple(sorted(set(rec.config) - _EXEMPT_DIFF_CONFIG_KEYS))
  eff_parity = resolve_parity_contract(rec)
  self_v = compare_probe_pair(
    rec, rec, hold_fixed_config=hold_fixed, parity=eff_parity, allow_dirty=allow_dirty
  )
  out: dict[str, Any] = {
    "probe_id": rec.probe_id,
    "self_status": self_v.status.value,
    "self_noise_ok": self_v.status is VerdictStatus.REVERT_NOISE,
  }
  work_active_val = rec.metrics.get("work_active_count")
  if isinstance(work_active_val, (int, float)) and float(work_active_val) > 0.0:
    dropped = dataclasses.replace(
      rec,
      metrics={**rec.metrics, "work_active_count": 0.5 * float(work_active_val)},
    )
    drop_v = compare_probe_pair(
      rec, dropped, hold_fixed_config=hold_fixed, parity=eff_parity, allow_dirty=allow_dirty
    )
    out["live_work_drop_status"] = drop_v.status.value
    out["live_work_drop_ok"] = drop_v.status is VerdictStatus.REJECT_PARITY
  else:
    out["live_work_drop_status"] = "skipped_missing_work_active_count"
    out["live_work_drop_ok"] = False
  return out


def _run_baseline_mode(args: argparse.Namespace, t_start: float) -> tuple[dict[str, Any], int]:
  extra_cfg = _apply_probe_env_overrides(args)
  gpu_tag, device_kind = _resolve_hardware_tags(args.gpu_tag, args.cpu_smoke)
  spec_map = _spec_lookup()
  kernels = _resolve_kernels(args.kernels, spec_map)
  cells = _expand_baseline_cells(args, kernels)

  eff_stage = 1 if args.cpu_smoke else None
  eff_n_steady = 1 if (args.cpu_smoke and args.n_steady == 3) else args.n_steady
  eff_n_wall = 2 if (args.cpu_smoke and args.n_wall == 5) else args.n_wall

  neg_report = run_negative_controls(batch_sizes=(4, 16))
  work_drop = _verify_work_drop_control()
  corruption = _verify_silent_corruption_control()

  results: list[KernelCycleResult] = []
  by_cell: dict[tuple[str, str, str, int], KernelCycleResult] = {}
  for spec, sys_idx, sys_name, prec, b in cells:
    scale = encode_scale(system_idx=sys_idx, num_replicas=b, precision=prec)
    cell_n_wall = _resolve_cell_n_wall(
      spec.name,
      eff_n_wall,
      args.micro_n_wall,
      cpu_smoke=args.cpu_smoke,
    )
    res = run_kernel_probe_cycle(
      spec,
      scale=scale,
      out_dir=args.out_dir,
      diag_dir=args.diag_dir,
      stage=eff_stage,
      n_steady=eff_n_steady,
      n_wall=cell_n_wall,
      run_diag=(False if args.cpu_smoke else not args.no_diag),
      capture_ptx=(False if args.cpu_smoke else not args.no_ptx),
      check_vjp=not args.no_vjp,
      check_export=not args.no_export,
      isolate_passes=(not args.cpu_smoke),
      extra_config=(extra_cfg or None),
      repo_root=ROOT,
      telemetry_log_dir=args.telemetry_log_dir,
    )
    results.append(res)
    by_cell[(spec.name, sys_name, prec, b)] = res

  precision_pairs, batch_pairs, paired_findings = _evaluate_paired_triages(by_cell)
  live_checks = _run_live_compare_self_check(
    results,
    allow_dirty=(args.allow_dirty or args.cpu_smoke),
  )
  signals = _collect_algedonic_signals(args.telemetry_log_dir, args.rejected_dir)

  n_cycle_findings = sum(len(r.findings) for r in results)
  n_findings = n_cycle_findings + paired_findings
  controls_held = bool(neg_report.held and corruption["rejected"])
  work_drop_rejected = bool(
    work_drop["rejected"] and live_checks.get("live_work_drop_ok", False)
  )
  parity_all_passed = bool(results) and all(_cycle_parity_ok(r) for r in results)
  self_noise_ok = bool(live_checks.get("self_noise_ok", False))

  max_burn, all_finite = _cycle_margin_summary(results)
  payload = _base_payload(
    mode="baseline",
    gpu_tag=gpu_tag,
    device_kind=device_kind,
    cpu_smoke=args.cpu_smoke,
    controls_held=controls_held,
    work_drop_rejected=work_drop_rejected,
    parity_all_passed=parity_all_passed,
    self_noise_ok=self_noise_ok,
    n_kernels_probed=len(results),
    n_findings=n_findings,
    signals=signals,
    t_start=t_start,
    all_finite=all_finite,
    max_margin_burn=max_burn,
    margin_burn_delta=0.0,
  )
  payload.update(
    {
      "negative_controls": {"held": neg_report.held, "reasons": list(neg_report.reasons)},
      "work_drop_control": work_drop,
      "silent_corruption_control": corruption,
      "live_compare_checks": live_checks,
      "cycles": [_cycle_summary(r) for r in results],
      "precision_pairs": precision_pairs,
      "batch_scaling_pairs": batch_pairs,
    }
  )
  ok = (
    controls_held
    and work_drop_rejected
    and parity_all_passed
    and self_noise_ok
    and len(results) >= 1
    and len(signals) == 0
  )
  return payload, (0 if ok else 1)


def _verdict_payload(verdict: DeltaVerdict) -> dict[str, Any]:
  return {
    "status": verdict.status.value,
    "promotable": verdict.promotable,
    "primary_metric": verdict.primary_metric,
    "baseline_value": verdict.baseline_value,
    "candidate_value": verdict.candidate_value,
    "speedup_x": verdict.speedup_x,
    "rel_delta_pct": verdict.rel_delta_pct,
    "noise_floor_x": verdict.noise_floor_x,
    "baseline_probe_id": verdict.baseline_probe_id,
    "candidate_probe_id": verdict.candidate_probe_id,
    "baseline_sha": verdict.baseline_sha,
    "candidate_sha": verdict.candidate_sha,
    "reasons": list(verdict.reasons),
    "metric_deltas": dict(verdict.metric_deltas),
  }


def _run_compare_mode(args: argparse.Namespace, t_start: float) -> tuple[dict[str, Any], int]:
  gpu_tag, device_kind = _resolve_hardware_tags(args.gpu_tag, args.cpu_smoke)
  if args.baseline is None or args.candidate is None:
    signals = _collect_algedonic_signals(args.telemetry_log_dir, args.rejected_dir)
    payload = _base_payload(
      mode="compare",
      gpu_tag=gpu_tag,
      device_kind=device_kind,
      cpu_smoke=args.cpu_smoke,
      controls_held=False,
      work_drop_rejected=False,
      parity_all_passed=False,
      self_noise_ok=False,
      n_kernels_probed=0,
      n_findings=0,
      signals=signals,
      t_start=t_start,
      verdict_status="reject_unverifiable",
      promotable=False,
    )
    payload["error"] = "--baseline and --candidate are required in --mode compare"
    return payload, 2

  try:
    ratchet_pointer = args.ratchet_pointer
    if ratchet_pointer is None:
      baseline_probe_id = ProbeRecord.read(args.baseline).probe_id
      ratchet_pointer = args.out_dir / f"{sanitize_probe_id(baseline_probe_id)}.pointer.json"
    verdict = run_ratchet_compare(
      args.baseline,
      args.candidate,
      ratchet_pointer=ratchet_pointer,
      rejected_dir=args.rejected_dir,
      from_triage_probe=args.from_triage_probe,
      triage_category=args.triage_category,
      allow_dirty=args.allow_dirty,
      telemetry_log_dir=args.telemetry_log_dir,
      initialize=args.initialize_ratchet,
    )
  except (ClaimValidityError, ValueError, OSError) as exc:
    signals = _collect_algedonic_signals(args.telemetry_log_dir, args.rejected_dir)
    payload = _base_payload(
      mode="compare",
      gpu_tag=gpu_tag,
      device_kind=device_kind,
      cpu_smoke=args.cpu_smoke,
      controls_held=False,
      work_drop_rejected=False,
      parity_all_passed=False,
      self_noise_ok=False,
      n_kernels_probed=0,
      n_findings=0,
      signals=signals,
      t_start=t_start,
      verdict_status="reject_unverifiable",
      promotable=False,
    )
    payload["error"] = f"{type(exc).__name__}: {exc}"
    return payload, 2

  signals = _collect_algedonic_signals(args.telemetry_log_dir, args.rejected_dir)
  base_rec = ProbeRecord.read(args.baseline)
  cand_rec = ProbeRecord.read(args.candidate)
  base_burn = float(base_rec.metrics.get("parity_max_margin_burn", 0.0))
  cand_burn = float(cand_rec.metrics.get("parity_max_margin_burn", 0.0))
  burn_finite = math.isfinite(base_burn) and math.isfinite(cand_burn)
  burn_delta = (cand_burn - base_burn) if burn_finite else float("inf")
  payload = _base_payload(
    mode="compare",
    gpu_tag=gpu_tag,
    device_kind=device_kind,
    cpu_smoke=args.cpu_smoke,
    controls_held=False,
    work_drop_rejected=False,
    parity_all_passed=(verdict.status is not VerdictStatus.REJECT_PARITY),
    self_noise_ok=(verdict.status is not VerdictStatus.REVERT_NOISE),
    n_kernels_probed=2,
    n_findings=0,
    signals=signals,
    t_start=t_start,
    verdict_status=verdict.status.value,
    promotable=verdict.promotable,
    all_finite=burn_finite,
    max_margin_burn=(cand_burn if math.isfinite(cand_burn) else 0.0),
    margin_burn_delta=(burn_delta if math.isfinite(burn_delta) else 0.0),
  )
  payload["verdict"] = _verdict_payload(verdict)

  if verdict.status is VerdictStatus.REJECT_UNVERIFIABLE:
    return payload, 2
  if verdict.status is VerdictStatus.KEEP and verdict.promotable:
    return payload, 0
  return payload, 1


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=("controls", "baseline", "compare"), required=True)
  parser.add_argument("--kernels", default="all")
  parser.add_argument("--systems", default=None)
  parser.add_argument("--precisions", default="single,mixed")
  parser.add_argument("--batch-sizes", default="1,16")
  parser.add_argument("--smoke-kernel", default=None)
  parser.add_argument("--n-steady", type=int, default=3)
  parser.add_argument("--n-wall", type=int, default=5)
  parser.add_argument("--micro-n-wall", type=int, default=15)
  parser.add_argument("--no-diag", action="store_true")
  parser.add_argument("--no-ptx", action="store_true")
  parser.add_argument("--no-vjp", action="store_true")
  parser.add_argument("--no-export", action="store_true")
  parser.add_argument("--cpu-smoke", action="store_true")
  parser.add_argument(
    "--out",
    type=Path,
    default=Path("outputs/profiling/kernel_opt_probe_summary.json"),
  )
  parser.add_argument("--out-dir", type=Path, default=Path("outputs/profiling/baselines"))
  parser.add_argument("--diag-dir", type=Path, default=Path("outputs/profiling/diagnostics"))
  parser.add_argument("--rejected-dir", type=Path, default=Path("outputs/profiling/rejected"))
  parser.add_argument(
    "--telemetry-log-dir",
    type=Path,
    default=Path("outputs/profiling/telemetry"),
  )
  parser.add_argument(
    "--ratchet-pointer",
    type=Path,
    default=None,
  )
  parser.add_argument("--initialize-ratchet", action="store_true")
  parser.add_argument("--baseline", type=Path, default=None)
  parser.add_argument("--candidate", type=Path, default=None)
  parser.add_argument("--from-triage-probe", default=None)
  parser.add_argument("--triage-category", default=None)
  parser.add_argument("--allow-dirty", action="store_true")
  parser.add_argument("--gpu-tag", default="auto")
  parser.add_argument("--cutoff", type=float, default=None)
  parser.add_argument("--prolate-grid", default=None)
  parser.add_argument("--pair-chunk-mask", choices=("auto", "on", "off"), default="auto")
  parser.add_argument("--pme-order", type=int, choices=(3, 4), default=None)
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  t_start = time.perf_counter()
  parser = build_arg_parser()
  args = parser.parse_args(argv)
  if args.mode == "controls":
    payload, rc = _run_controls_mode(args, t_start)
  elif args.mode == "baseline":
    payload, rc = _run_baseline_mode(args, t_start)
  else:
    payload, rc = _run_compare_mode(args, t_start)
  _write_summary(args.out, payload)
  return rc


if __name__ == "__main__":
  raise SystemExit(main())
