"""Parity, StableHLO export guardrail, and work-metric bridge for ``xtrax.profiling``."""

from __future__ import annotations

import importlib
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
from xtrax.testing.kernel_parity import (
    ProbeParityPayload,
    evaluate_kernel_parity_for_probe,
)

from prolix.export import export_context

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from prolix.profiling.specs import KernelProbeSpec

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "triton",
    "mosaic",
    "pallas",
    "tpu_custom_call",
    "xla.gpu",
    "lapack",
    "cusolver",
    "cublas",
    "cudnn",
)

_CUSTOM_CALL_RE = re.compile(r"stablehlo\.custom_call\s+@([\w.$\-]+)")
_TARGET_NAME_RE = re.compile(r'call_target_name\s*=\s*"([^"]+)"')
_CUSTOM_CALL_OP_RE = re.compile(r"\bstablehlo\.custom_call\b")


@dataclass(frozen=True, slots=True)
class KernelParityEvaluation:
    """Combined numeric parity, work-retention, and StableHLO export verification."""

    payload: ProbeParityPayload
    work_metrics: dict[str, float]
    export_metrics: dict[str, float]
    export_status: str
    margin_metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate ``export_status`` against allowed outcome literals."""
        if self.export_status not in ("pass", "fail", "not_measured"):
            raise ValueError(
                f"export_status must be 'pass', 'fail', or 'not_measured', got {self.export_status!r}"
            )

    def merged_metrics(self) -> dict[str, float]:
        """Return merged finite metric dictionary ready for ``ProbeRecord.metrics``."""
        merged = dict(self.payload.metrics)
        merged.update(self.work_metrics)
        merged.update(self.export_metrics)
        merged.update(self.margin_metrics)
        return merged

    def merged_config(self) -> dict[str, str]:
        """Return merged status-tag dictionary ready for ``ProbeRecord.config``."""
        merged = dict(self.payload.config_statuses)
        merged["export_guardrail_status"] = self.export_status
        return merged


@dataclass(frozen=True, slots=True)
class BaselineParityDeclaration:
    """Explicit matched-protocol declaration for baseline vs. candidate comparisons."""

    reference_engine: str
    cutoff_a: float
    switch_distance_a: float | None = None
    pme_alpha_inv_a: float | None = None
    pme_grid: tuple[int, int, int] | None = None
    pme_order: int | None = None
    constraints: str = "HBonds"
    precision: str = "single"
    timestep_fs: float | None = None
    nl_update_every: int | None = None
    ensemble: str = "NVT"
    cmm_frequency: int | None = None
    dispersion_correction: bool | None = None
    hmr: bool | None = None
    extra: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Validate protocol fields for baseline parity comparability."""
        if not self.reference_engine or not self.reference_engine.strip():
            raise ValueError("reference_engine must be a non-empty string")
        if not math.isfinite(self.cutoff_a) or self.cutoff_a <= 0.0:
            raise ValueError(f"cutoff_a must be finite and > 0, got {self.cutoff_a!r}")
        if self.pme_order is not None and self.pme_order <= 0:
            raise ValueError(f"pme_order must be > 0, got {self.pme_order!r}")
        if self.timestep_fs is not None and (
            not math.isfinite(self.timestep_fs) or self.timestep_fs <= 0.0
        ):
            raise ValueError(f"timestep_fs must be finite and > 0, got {self.timestep_fs!r}")
        if self.nl_update_every is not None and self.nl_update_every < 1:
            raise ValueError(f"nl_update_every must be >= 1, got {self.nl_update_every!r}")
        if self.cmm_frequency is not None and self.cmm_frequency < 0:
            raise ValueError(f"cmm_frequency must be >= 0, got {self.cmm_frequency!r}")
        if self.pme_grid is not None:
            if len(self.pme_grid) != 3 or any(int(dim) <= 0 for dim in self.pme_grid):
                raise ValueError(f"pme_grid must be 3 positive ints, got {self.pme_grid!r}")

    def to_config_dict(self) -> dict[str, str]:
        """Serialize protocol fields into flat ``baseline_parity.*`` config strings."""
        def _fmt_opt_float(val: float | None) -> str:
            return "none" if val is None else f"{val:.8g}"

        def _fmt_opt_int(val: int | None) -> str:
            return "none" if val is None else str(val)

        def _fmt_opt_bool(val: bool | None) -> str:
            return "none" if val is None else ("true" if val else "false")

        grid_str = (
            "none"
            if self.pme_grid is None
            else f"{self.pme_grid[0]}x{self.pme_grid[1]}x{self.pme_grid[2]}"
        )
        out: dict[str, str] = {
            "baseline_parity.reference_engine": self.reference_engine,
            "baseline_parity.cutoff_a": f"{self.cutoff_a:.8g}",
            "baseline_parity.switch_distance_a": _fmt_opt_float(self.switch_distance_a),
            "baseline_parity.pme_alpha_inv_a": _fmt_opt_float(self.pme_alpha_inv_a),
            "baseline_parity.pme_grid": grid_str,
            "baseline_parity.pme_order": _fmt_opt_int(self.pme_order),
            "baseline_parity.constraints": self.constraints,
            "baseline_parity.precision": self.precision,
            "baseline_parity.timestep_fs": _fmt_opt_float(self.timestep_fs),
            "baseline_parity.nl_update_every": _fmt_opt_int(self.nl_update_every),
            "baseline_parity.ensemble": self.ensemble,
            "baseline_parity.cmm_frequency": _fmt_opt_int(self.cmm_frequency),
            "baseline_parity.dispersion_correction": _fmt_opt_bool(self.dispersion_correction),
            "baseline_parity.hmr": _fmt_opt_bool(self.hmr),
        }
        for key, val in self.extra:
            out[f"baseline_parity.extra.{key}"] = str(val)
        return out

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize protocol fields into a structured JSON-compatible dictionary."""
        return {
            "reference_engine": self.reference_engine,
            "cutoff_a": float(self.cutoff_a),
            "switch_distance_a": (
                None if self.switch_distance_a is None else float(self.switch_distance_a)
            ),
            "pme_alpha_inv_a": (
                None if self.pme_alpha_inv_a is None else float(self.pme_alpha_inv_a)
            ),
            "pme_grid": None if self.pme_grid is None else [int(x) for x in self.pme_grid],
            "pme_order": None if self.pme_order is None else int(self.pme_order),
            "constraints": self.constraints,
            "precision": self.precision,
            "timestep_fs": None if self.timestep_fs is None else float(self.timestep_fs),
            "nl_update_every": None if self.nl_update_every is None else int(self.nl_update_every),
            "ensemble": self.ensemble,
            "cmm_frequency": None if self.cmm_frequency is None else int(self.cmm_frequency),
            "dispersion_correction": (
                None if self.dispersion_correction is None else bool(self.dispersion_correction)
            ),
            "hmr": None if self.hmr is None else bool(self.hmr),
            "extra": {str(k): str(v) for k, v in self.extra},
        }


def diff_baseline_parity(
    a: BaselineParityDeclaration,
    b: BaselineParityDeclaration,
) -> dict[str, tuple[Any, Any]]:
    """Return fields where two :class:`BaselineParityDeclaration` instances disagree."""
    diffs: dict[str, tuple[Any, Any]] = {}
    core_fields = (
        "reference_engine",
        "cutoff_a",
        "switch_distance_a",
        "pme_alpha_inv_a",
        "pme_grid",
        "pme_order",
        "constraints",
        "precision",
        "timestep_fs",
        "nl_update_every",
        "ensemble",
        "cmm_frequency",
        "dispersion_correction",
        "hmr",
    )
    for name in core_fields:
        va = getattr(a, name)
        vb = getattr(b, name)
        if va != vb:
            diffs[name] = (va, vb)

    extra_a = dict(a.extra)
    extra_b = dict(b.extra)
    for key in sorted(set(extra_a) | set(extra_b)):
        va = extra_a.get(key)
        vb = extra_b.get(key)
        if va != vb:
            diffs[f"extra.{key}"] = (va, vb)
    return diffs


def compute_margin_burn_metrics(
    metrics: Mapping[str, float],
    *,
    max_rel_err: float | None = None,
    max_abs_err: float | None = None,
    max_vjp_rel_err: float | None = None,
) -> dict[str, float]:
    """Compute ``observed / threshold`` fractional margin-burn ratios for parity gates."""
    specs = (
        ("parity_rel_err", max_rel_err, "parity_rel_err_margin_burn", "parity_rel_err_threshold"),
        (
            "parity_max_abs_err",
            max_abs_err,
            "parity_max_abs_err_margin_burn",
            "parity_max_abs_err_threshold",
        ),
        (
            "parity_vjp_rel_err",
            max_vjp_rel_err,
            "parity_vjp_rel_err_margin_burn",
            "parity_vjp_rel_err_threshold",
        ),
    )
    out: dict[str, float] = {}
    burns: list[float] = []
    for metric_key, threshold, burn_key, thresh_key in specs:
        if threshold is None or not math.isfinite(threshold) or threshold <= 0.0:
            continue
        thresh_val = float(threshold)
        out[thresh_key] = thresh_val
        if metric_key not in metrics:
            continue
        obs = float(metrics[metric_key])
        if not math.isfinite(obs):
            continue
        burn = max(0.0, obs) / thresh_val
        out[burn_key] = burn
        burns.append(burn)
    if burns:
        out["parity_max_margin_burn"] = max(burns)
    return out


def _rms_and_max_force_errors(
    candidate: np.ndarray,
    reference: np.ndarray,
) -> tuple[float, float, float]:
    """Return ``(rms_err, rel_rms_err, max_abs_err)`` for non-empty matched force arrays."""
    if candidate.size == 0:
        return 0.0, 0.0, 0.0
    diff = candidate - reference
    rms_err = float(np.sqrt(np.mean(diff * diff)))
    ref_rms = float(np.sqrt(np.mean(reference * reference)))
    if ref_rms > 0.0:
        rel_rms_err = rms_err / ref_rms
    else:
        rel_rms_err = 0.0 if rms_err == 0.0 else float("inf")
    max_abs_err = float(np.max(np.abs(diff)))
    return rms_err, rel_rms_err, max_abs_err


def compute_subgroup_force_parity(
    candidate_forces: Any,
    reference_forces: Any,
    *,
    solute_mask: Any | None = None,
    term_forces: Mapping[str, tuple[Any, Any]] | None = None,
) -> dict[str, float]:
    """Compute anti-dilution (solute vs. solvent) and per-term force parity metrics."""
    cand = np.asarray(candidate_forces, dtype=np.float64)
    ref = np.asarray(reference_forces, dtype=np.float64)
    if cand.shape != ref.shape or cand.ndim < 2 or cand.shape[-1] != 3:
        raise ValueError(
            f"candidate_forces and reference_forces must have matching (..., 3) shape, "
            f"got {cand.shape} vs {ref.shape}"
        )

    all_rms, all_rel, all_max = _rms_and_max_force_errors(cand, ref)
    out: dict[str, float] = {
        "force_all_rms_err": all_rms,
        "force_all_rel_rms_err": all_rel,
        "force_all_max_abs_err": all_max,
    }

    if solute_mask is not None:
        raw_mask = np.asarray(solute_mask, dtype=bool)
        mask = np.broadcast_to(raw_mask, cand.shape[:-1])
        if np.any(mask):
            sol_rms, sol_rel, sol_max = _rms_and_max_force_errors(cand[mask], ref[mask])
            out["force_solute_rms_err"] = sol_rms
            out["force_solute_rel_rms_err"] = sol_rel
            out["force_solute_max_abs_err"] = sol_max
            out["force_solute_to_all_rms_ratio"] = sol_rms / max(all_rms, 1e-12)
        if np.any(~mask):
            solv_rms, solv_rel, solv_max = _rms_and_max_force_errors(cand[~mask], ref[~mask])
            out["force_solvent_rms_err"] = solv_rms
            out["force_solvent_rel_rms_err"] = solv_rel
            out["force_solvent_max_abs_err"] = solv_max

    if term_forces is not None:
        for raw_name, (tc_raw, tr_raw) in term_forces.items():
            name = re.sub(r"[^A-Za-z0-9_]+", "_", raw_name.strip().lower()).strip("_") or "term"
            tc = np.asarray(tc_raw, dtype=np.float64)
            tr = np.asarray(tr_raw, dtype=np.float64)
            if tc.shape != tr.shape:
                raise ValueError(
                    f"Term {raw_name!r} candidate and reference shapes must match, "
                    f"got {tc.shape} vs {tr.shape}"
                )
            t_rms, t_rel, t_max = _rms_and_max_force_errors(tc, tr)
            out[f"force_term_{name}_rms_err"] = t_rms
            out[f"force_term_{name}_rel_rms_err"] = t_rel
            out[f"force_term_{name}_max_abs_err"] = t_max

    return out


def split_factory_output(produced: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Normalize a spec inputs factory return value into ``(args, kwargs)``."""
    if (
        isinstance(produced, tuple)
        and len(produced) == 2
        and isinstance(produced[0], tuple)
        and isinstance(produced[1], dict)
    ):
        return produced[0], dict(produced[1])
    if isinstance(produced, tuple):
        return produced, {}
    return (produced,), {}


def _load_symbol(import_path: str) -> Any:
    """Resolve ``module.path:symbol`` dynamically."""
    if ":" not in import_path:
        raise ValueError(f"Expected 'module.path:symbol', got {import_path!r}")
    mod_name, attr_name = import_path.rsplit(":", 1)
    if not mod_name or not attr_name:
        raise ValueError(f"Malformed import path {import_path!r}")
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)


def check_stablehlo_export_guardrail(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
) -> tuple[str, dict[str, float]]:
    """Lower ``fn(*args)`` inside ``export_context()`` and audit StableHLO portability."""
    try:
        with export_context():
            lowered = jax.jit(fn).lower(*args)
        text = lowered.as_text()
    except Exception:
        return "fail", {
            "export_custom_call_count": 0.0,
            "export_artifact_bytes": 0.0,
        }

    artifact_bytes = float(len(text.encode("utf-8")))
    low = text.lower()
    leaked = [marker for marker in FORBIDDEN_SUBSTRINGS if marker in low]
    targets = set(_CUSTOM_CALL_RE.findall(text)) | set(_TARGET_NAME_RE.findall(text))
    cc_ops = len(_CUSTOM_CALL_OP_RE.findall(text))
    custom_call_count = float(max(cc_ops, len(targets)))
    if leaked and custom_call_count == 0.0:
        custom_call_count = float(len(leaked))

    ok = (not leaked) and (custom_call_count == 0.0) and (artifact_bytes > 0.0)
    status = "pass" if ok else "fail"
    return status, {
        "export_custom_call_count": custom_call_count,
        "export_artifact_bytes": artifact_bytes,
    }


def evaluate_spec_parity(
    spec: KernelProbeSpec,
    *,
    scale: int,
    check_vjp: bool = False,
    check_export: bool = True,
    rel: float | None = None,
) -> KernelParityEvaluation:
    """Run forward, negative-control corruption, work-metric, VJP, and export checks."""
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        fn = _load_symbol(spec.fn_spec)
        inputs_fn = _load_symbol(spec.inputs_spec)
        args, kwargs = inputs_fn(scale)

        def _call_with_kw(base_fn: Callable[..., Any]) -> Callable[..., Any]:
            if not kwargs:
                return base_fn
            return lambda *a: base_fn(*a, **kwargs)

        kernel_fn = _call_with_kw(fn)
        ref_fn = _call_with_kw(spec.reference_fn)

        captured_outputs: list[Any] = []

        def _capturing_kernel(*a: Any) -> Any:
            out = kernel_fn(*a)
            if not captured_outputs:
                captured_outputs.append(out)
            return out

        eff_rel = spec.max_rel_err_for_scale(scale) if rel is None else float(rel)
        vjp_kernel = None
        vjp_key = None
        if check_vjp and spec.vjp_kernel_builder is not None:
            vjp_kernel = spec.vjp_kernel_builder(args, kwargs)
            vjp_key = jax.random.PRNGKey(0)

        payload = evaluate_kernel_parity_for_probe(
            _capturing_kernel,
            ref_fn,
            args,
            spec.corrupt_fn,
            rel=eff_rel,
            vjp_kernel=vjp_kernel,
            vjp_key=vjp_key,
        )
        output = captured_outputs[0] if captured_outputs else kernel_fn(*args)
        work_metrics = dict(spec.work_metrics_fn(args, kwargs, output))
        margin_metrics = compute_margin_burn_metrics(
            payload.metrics,
            max_rel_err=eff_rel,
        )

        if check_export:
            if spec.export_check_fn is not None:
                exp_fn, exp_args = spec.export_check_fn(args, kwargs)
            elif kwargs:
                def _exp_with_kw(a: tuple[Any, ...], kw: dict[str, Any]) -> Any:
                    return fn(*a, **kw)

                exp_fn, exp_args = _exp_with_kw, (args, kwargs)
            else:
                exp_fn, exp_args = fn, args
            export_status, export_metrics = check_stablehlo_export_guardrail(exp_fn, exp_args)
        else:
            export_status = "not_measured"
            export_metrics = {}

        return KernelParityEvaluation(
            payload=payload,
            work_metrics=work_metrics,
            export_metrics=export_metrics,
            export_status=export_status,
            margin_metrics=margin_metrics,
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


__all__ = [
    "FORBIDDEN_SUBSTRINGS",
    "BaselineParityDeclaration",
    "KernelParityEvaluation",
    "check_stablehlo_export_guardrail",
    "compute_margin_burn_metrics",
    "compute_subgroup_force_parity",
    "diff_baseline_parity",
    "evaluate_spec_parity",
    "split_factory_output",
]
