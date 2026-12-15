"""Closed-loop kernel probe cycle and baseline ratchet helpers for Prolix."""

import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
from xtrax.cli.loader import load_fn
from xtrax.cli.profile_verb import _EXEMPT_DIFF_CONFIG_KEYS
from xtrax.profiling.compare import (
  DeltaVerdict,
  ParityContract,
  VerdictStatus,
  compare_probe_pair,
  update_baseline_pointer,
)
from xtrax.profiling.emitters import emit_probe_record
from xtrax.profiling.kernel_probe import probe_kernel_dual_pass
from xtrax.profiling.record import ProbeRecord
from xtrax.profiling.triage import BottleneckFinding, triage_probe_bundle
from xtrax.telemetry.profiling_events import (
  PROVISIONAL_TRIAGE_CATEGORIES,
  emit_compare_telemetry,
  emit_dual_pass_telemetry,
  emit_triage_shadow_label,
  emit_triage_shadow_verdicts,
  emit_triage_telemetry,
  make_triage_subject_key,
  profiling_telemetry_session,
  resolve_triage_subject_key,
)
from xtrax.testing.kernel_parity import ProbeParityPayload

from prolix.profiling.parity import (
  BaselineParityDeclaration,
  KernelParityEvaluation,
  evaluate_spec_parity,
  split_factory_output,
)
from prolix.profiling.specs import (
  KERNEL_PROBE_SPECS,
  SYSTEM_PRESETS,
  KernelProbeSpec,
  decode_scale,
)


@dataclasses.dataclass(frozen=True, slots=True)
class KernelCycleResult:
  """Outputs and telemetry produced by one :func:`run_kernel_probe_cycle` execution."""

  spec_name: str
  scale: int
  prod_record: ProbeRecord
  prod_record_path: Path
  diag_record: ProbeRecord | None
  diag_record_path: Path | None
  parity: KernelParityEvaluation
  findings: tuple[BottleneckFinding, ...]
  shadow_subject_key: str
  ptx_capture_status: str
  ptx_spill_source: str
  diag_skipped_reason: str | None = None


def _noop_isolated_fn(*_args: Any, **_kwargs: Any) -> None:
  """Placeholder target passed to ``probe_kernel_dual_pass`` when subprocess isolation is enabled."""


def _run_parity_subprocess(
  spec: KernelProbeSpec,
  *,
  scale: int,
  check_vjp: bool,
  check_export: bool,
  repo_root: Path | None,
) -> tuple[int, int | None, str, KernelParityEvaluation]:
  """Execute parity/export checks in a clean subprocess so the parent holds zero GPU state."""
  with tempfile.TemporaryDirectory(prefix="prolix_parity_") as tmp_dir:
    out_json = Path(tmp_dir) / "parity.json"
    cmd = [
      sys.executable,
      "-m",
      "prolix.profiling._parity_worker",
      "--spec",
      spec.name,
      "--scale",
      str(scale),
      "--out-json",
      str(out_json),
    ]
    if check_vjp:
      cmd.append("--check-vjp")
    if not check_export:
      cmd.append("--no-export")
    env = dict(os.environ)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if repo_root is not None:
      src_dir = str(repo_root / "src")
      existing = env.get("PYTHONPATH", "")
      env["PYTHONPATH"] = os.pathsep.join([src_dir, existing]).strip(os.pathsep)
    proc = subprocess.run(  # noqa: S603
      cmd,
      env=env,
      capture_output=True,
      text=True,
      check=False,
    )
    if proc.returncode != 0 or not out_json.is_file():
      raise RuntimeError(
        f"Parity worker failed for {spec.name} (exit {proc.returncode}): {proc.stderr.strip()}"
      )
    raw = json.loads(out_json.read_text(encoding="utf-8"))

  evaluation = KernelParityEvaluation(
    payload=ProbeParityPayload(
      metrics={str(k): float(v) for k, v in raw["metrics"].items()},
      config_statuses={str(k): str(v) for k, v in raw["config_statuses"].items()},
    ),
    work_metrics={str(k): float(v) for k, v in raw["work_metrics"].items()},
    export_metrics={str(k): float(v) for k, v in raw["export_metrics"].items()},
    margin_metrics={str(k): float(v) for k, v in raw.get("margin_metrics", {}).items()},
    export_status=str(raw["export_status"]),
  )
  return (
    int(raw["n_atoms"]),
    None if raw["bucket_capacity"] is None else int(raw["bucket_capacity"]),
    str(raw["default_backend"]),
    evaluation,
  )


def sanitize_probe_id(probe_id: str) -> str:
  """Normalize ``probe_id`` into a filesystem-safe filename stem."""
  return re.sub(r"[^A-Za-z0-9._-]+", "_", probe_id).strip("_") or "probe"


_sanitize_probe_id = sanitize_probe_id


def run_kernel_probe_cycle(  # noqa: PLR0913
  spec: KernelProbeSpec,
  *,
  scale: int,
  out_dir: str | Path,
  diag_dir: str | Path,
  stage: int | None = None,
  n_steady: int = 3,
  n_wall: int = 5,
  run_diag: bool = True,
  capture_ptx: bool = True,
  check_vjp: bool = False,
  check_export: bool = True,
  isolate_passes: bool = True,
  baseline_parity: BaselineParityDeclaration | None = None,
  extra_config: dict[str, str] | None = None,
  repo_root: Path | None = None,
  telemetry_log_dir: str | Path | None = None,
) -> KernelCycleResult:
  """Execute parity checks, dual-pass GPU/CPU probing, triage, and telemetry for one spec."""
  cfg = decode_scale(scale)
  if isolate_passes:
    n_atoms, bucket_capacity, default_backend, parity_eval = _run_parity_subprocess(
      spec,
      scale=scale,
      check_vjp=check_vjp,
      check_export=check_export,
      repo_root=repo_root,
    )
    fn: Any = _noop_isolated_fn
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = {}
  else:
    factory = load_fn(spec.inputs_spec)
    args, kwargs = split_factory_output(factory(scale))
    fn = load_fn(spec.fn_spec)
    n_atoms = int(spec.n_atoms_fn(args, kwargs))
    bucket_capacity = spec.bucket_capacity_fn(args, kwargs)
    default_backend = jax.default_backend()
    parity_eval = evaluate_spec_parity(
      spec,
      scale=scale,
      check_vjp=check_vjp,
      check_export=check_export,
    )

  eff_stage = stage if stage is not None else (2 if default_backend == "gpu" else 1)
  system_name = SYSTEM_PRESETS[cfg.system_idx]
  base_config = {
    "kernel": spec.name,
    "system": system_name,
    "precision": cfg.precision,
    "step_time_basis": "batch",
    "scale": str(scale),
    **(baseline_parity.to_config_dict() if baseline_parity is not None else {}),
    **(extra_config or {}),
  }
  probe_id = f"prolix.{spec.name}.{system_name}.B{cfg.num_replicas}.{cfg.precision}"

  dual_res = probe_kernel_dual_pass(
    fn,
    args,
    kwargs,
    probe_id=probe_id,
    n_atoms=n_atoms,
    stage=eff_stage,
    fn_spec=spec.fn_spec,
    inputs_spec=spec.inputs_spec,
    scale=scale,
    extent_axis=spec.extent_axis,
    n_steady=n_steady,
    n_wall=n_wall,
    known_labels=frozenset(spec.known_labels),
    prod_path=None,
    diag_dir=diag_dir,
    config=base_config,
    run_diag=run_diag,
    capture_ptx=capture_ptx,
    isolate_passes=isolate_passes,
    repo_root=repo_root,
  )

  safe_id = _sanitize_probe_id(dual_res.prod_record.probe_id)
  prod_record_path = Path(out_dir) / f"{safe_id}.prod.json"
  prod_record = emit_probe_record(
    path=prod_record_path,
    probe_id=dual_res.prod_record.probe_id,
    stage=eff_stage,
    n_atoms=n_atoms,
    platform=dual_res.prod_record.platform,
    metrics=dict(dual_res.prod_record.metrics) | parity_eval.merged_metrics(),
    config=dict(dual_res.prod_record.config) | parity_eval.merged_config(),
    repo_root=repo_root,
    num_replicas=cfg.num_replicas,
    bucket_capacity=bucket_capacity,
    git_sha=dual_res.prod_record.git_sha,
    x64_enabled=dual_res.prod_record.x64_enabled,
    device_kind=dual_res.prod_record.device_kind,
    jax_version=dual_res.prod_record.jax_version,
    jaxlib_version=dual_res.prod_record.jaxlib_version,
    xla_flags=dual_res.prod_record.xla_flags,
  )

  findings = tuple(triage_probe_bundle(prod_record, diag=dual_res.diag_record))
  subject_key = make_triage_subject_key(prod_record)

  with profiling_telemetry_session(log_dir=telemetry_log_dir):
    emit_dual_pass_telemetry(dual_res)
    emit_triage_telemetry(prod_record, list(findings), diag=dual_res.diag_record)
    emit_triage_shadow_verdicts(prod_record, list(findings))

  return KernelCycleResult(
    spec_name=spec.name,
    scale=scale,
    prod_record=prod_record,
    prod_record_path=prod_record_path,
    diag_record=dual_res.diag_record,
    diag_record_path=dual_res.diag_record_path,
    parity=parity_eval,
    findings=findings,
    shadow_subject_key=subject_key,
    ptx_capture_status=dual_res.ptx_capture_status,
    ptx_spill_source=dual_res.ptx_spill_source,
    diag_skipped_reason=dual_res.diag_skipped_reason,
  )


def _resolve_triage_target(
  from_triage_probe: str | Path | None,
  triage_category: str | None,
) -> tuple[str, str] | None:
  """Validate and resolve optional triage feedback target for ratchet compare."""
  if (from_triage_probe is None) != (triage_category is None):
    raise ValueError("from_triage_probe and triage_category must be provided together")
  if from_triage_probe is None or triage_category is None:
    return None
  norm_category = triage_category.strip().removeprefix("xtrax.triage.")
  if norm_category not in PROVISIONAL_TRIAGE_CATEGORIES:
    raise ValueError(
      f"Unknown triage_category {triage_category!r}; "
      f"expected one of {PROVISIONAL_TRIAGE_CATEGORIES}"
    )
  subject_key = resolve_triage_subject_key(from_triage_probe)
  return subject_key, norm_category


def _extract_rel_err_margin_burn(
  record: ProbeRecord,
  max_rel_err: float | None = None,
) -> float | None:
  """Return ``parity_rel_err / threshold`` burn ratio from ``record`` if derivable."""
  if "parity_rel_err_margin_burn" in record.metrics:
    burn = float(record.metrics["parity_rel_err_margin_burn"])
    return burn if math.isfinite(burn) else None
  eff_tol = max_rel_err
  if eff_tol is None and "parity_rel_err_threshold" in record.metrics:
    eff_tol = float(record.metrics["parity_rel_err_threshold"])
  if eff_tol is None or not math.isfinite(eff_tol) or eff_tol <= 0.0:
    return None
  if "parity_rel_err" not in record.metrics:
    return None
  obs = float(record.metrics["parity_rel_err"])
  if not math.isfinite(obs):
    return None
  return max(0.0, obs) / float(eff_tol)


def assess_margin_burn_delta(
  baseline: ProbeRecord,
  candidate: ProbeRecord,
  *,
  max_rel_err: float | None = None,
  warn_burn_increase: float = 0.15,
  warn_burn_level: float = 0.80,
) -> dict[str, Any]:
  """Measure how much parity error margin ``candidate`` burned vs. ``baseline``."""
  baseline_burn = _extract_rel_err_margin_burn(baseline, max_rel_err=max_rel_err)
  candidate_burn = _extract_rel_err_margin_burn(candidate, max_rel_err=max_rel_err)
  burn_delta: float | None = None
  if baseline_burn is not None and candidate_burn is not None:
    burn_delta = candidate_burn - baseline_burn

  reasons: list[str] = []
  if burn_delta is not None and burn_delta > warn_burn_increase:
    reasons.append(
      f"parity margin burn increased by {burn_delta:.3f} (> {warn_burn_increase:.3f}: "
      f"{baseline_burn:.3f} -> {candidate_burn:.3f})"
    )
  if candidate_burn is not None and candidate_burn >= warn_burn_level:
    reasons.append(
      f"candidate parity margin burn {candidate_burn:.3f} >= warn threshold {warn_burn_level:.3f}"
    )

  return {
    "baseline_burn": baseline_burn,
    "candidate_burn": candidate_burn,
    "burn_delta": burn_delta,
    "warning_triggered": bool(reasons),
    "reasons": tuple(reasons),
  }


def resolve_parity_contract(
  baseline: ProbeRecord,
  parity: ParityContract | None = None,
  *,
  candidate: ProbeRecord | None = None,
  max_margin_burn_increase: float | None = None,
  max_margin_burn_ratio: float | None = None,
) -> ParityContract | None:
  """Resolve precision-aware :class:`ParityContract` with optional margin-burn ratchets."""
  if max_margin_burn_increase is not None and (
    isinstance(max_margin_burn_increase, bool)
    or not math.isfinite(max_margin_burn_increase)
    or max_margin_burn_increase <= 0.0
  ):
    raise ValueError(
      f"max_margin_burn_increase must be finite and > 0.0, got {max_margin_burn_increase!r}"
    )
  if max_margin_burn_ratio is not None and (
    isinstance(max_margin_burn_ratio, bool)
    or not math.isfinite(max_margin_burn_ratio)
    or not (0.0 < max_margin_burn_ratio <= 1.0)
  ):
    raise ValueError(
      f"max_margin_burn_ratio must be finite in (0.0, 1.0], got {max_margin_burn_ratio!r}"
    )

  eff_parity = parity
  if eff_parity is None:
    kernel_name = baseline.config.get("kernel")
    raw_scale = baseline.config.get("scale")
    if not kernel_name or raw_scale is None or kernel_name not in KERNEL_PROBE_SPECS:
      return None
    try:
      scale = int(raw_scale)
    except (TypeError, ValueError):
      return None
    spec = KERNEL_PROBE_SPECS[kernel_name]
    eff_parity = ParityContract(max_rel_err=spec.max_rel_err_for_scale(scale))

  if max_margin_burn_increase is None and max_margin_burn_ratio is None:
    return eff_parity

  base_tol = eff_parity.max_rel_err
  allowed_burn = 1.0
  if max_margin_burn_ratio is not None:
    allowed_burn = min(allowed_burn, float(max_margin_burn_ratio))
  if max_margin_burn_increase is not None:
    baseline_burn = _extract_rel_err_margin_burn(baseline, max_rel_err=base_tol)
    if baseline_burn is not None and math.isfinite(baseline_burn):
      allowed_burn = min(allowed_burn, baseline_burn + float(max_margin_burn_increase))

  new_max_rel_err = min(base_tol, allowed_burn * base_tol) if base_tol is not None else None
  updated_ceilings = dict(eff_parity.metric_ceilings)
  has_burn_metric = ("parity_rel_err_margin_burn" in baseline.metrics) or (
    candidate is not None and "parity_rel_err_margin_burn" in candidate.metrics
  )
  if has_burn_metric:
    existing = updated_ceilings.get("parity_rel_err_margin_burn", allowed_burn)
    updated_ceilings["parity_rel_err_margin_burn"] = min(float(existing), allowed_burn)

  return dataclasses.replace(
    eff_parity,
    max_rel_err=new_max_rel_err,
    metric_ceilings=updated_ceilings,
  )


_resolve_parity_contract = resolve_parity_contract


def run_ratchet_compare(
  baseline_path: str | Path,
  candidate_path: str | Path,
  *,
  ratchet_pointer: str | Path | None = None,
  rejected_dir: str | Path | None = None,
  from_triage_probe: str | Path | None = None,
  triage_category: str | None = None,
  parity: ParityContract | None = None,
  primary_metric: str = "total_step_seconds",
  min_speedup: float = 1.03,
  allow_dirty: bool = False,
  hold_fixed_config: tuple[str, ...] | None = None,
  telemetry_log_dir: str | Path | None = None,
  initialize: bool = False,
  max_margin_burn_increase: float | None = None,
  max_margin_burn_ratio: float | None = None,
) -> DeltaVerdict:
  """Compare baseline and candidate ProbeRecords, update ratchet/sidecar, and emit telemetry."""
  feedback = _resolve_triage_target(from_triage_probe, triage_category)
  baseline = ProbeRecord.read(baseline_path)
  candidate = ProbeRecord.read(candidate_path)
  eff_parity = resolve_parity_contract(
    baseline,
    parity,
    candidate=candidate,
    max_margin_burn_increase=max_margin_burn_increase,
    max_margin_burn_ratio=max_margin_burn_ratio,
  )

  if hold_fixed_config is None:
    shared_keys = set(baseline.config) | set(candidate.config)
    eff_hold_fixed = tuple(sorted(shared_keys - _EXEMPT_DIFF_CONFIG_KEYS))
  else:
    eff_hold_fixed = hold_fixed_config

  verdict = compare_probe_pair(
    baseline,
    candidate,
    hold_fixed_config=eff_hold_fixed,
    primary_metric=primary_metric,
    parity=eff_parity,
    require_parity=True,
    min_speedup=min_speedup,
    allow_dirty=allow_dirty,
  )

  if verdict.promotable and ratchet_pointer is not None:
    update_baseline_pointer(
      ratchet_pointer,
      verdict,
      candidate_path,
      initialize=initialize,
      rejected_dir=rejected_dir,
    )
  elif not verdict.promotable and rejected_dir is not None:
    ptr = ratchet_pointer or (Path(rejected_dir) / "_unused.pointer.json")
    update_baseline_pointer(
      ptr,
      verdict,
      candidate_path,
      rejected_dir=rejected_dir,
    )

  with profiling_telemetry_session(log_dir=telemetry_log_dir):
    emit_compare_telemetry(
      verdict,
      bypass_parity=False,
      bypass_corruption=(eff_parity is not None and not eff_parity.require_corruption_control),
      bypass_hold_fixed=False,
      allow_dirty=allow_dirty,
    )
    if feedback is not None and verdict.status not in (
      VerdictStatus.REJECT_UNVERIFIABLE,
      VerdictStatus.ADVISORY_ONLY,
    ):
      subject_key, norm_category = feedback
      emit_triage_shadow_label(
        subject_key,
        norm_category,
        verdict.status is VerdictStatus.KEEP,
        label_source="at_work",
      )

  return verdict


__all__ = [
  "KernelCycleResult",
  "assess_margin_burn_delta",
  "resolve_parity_contract",
  "run_kernel_probe_cycle",
  "run_ratchet_compare",
  "sanitize_probe_id",
]
