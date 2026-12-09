"""Parity, StableHLO export guardrail, and work-metric bridge for ``xtrax.profiling``."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
from xtrax.testing.kernel_parity import (
    ProbeParityPayload,
    evaluate_kernel_parity_for_probe,
)

from prolix.export import export_context

if TYPE_CHECKING:
    from collections.abc import Callable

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
        return merged

    def merged_config(self) -> dict[str, str]:
        """Return merged status-tag dictionary ready for ``ProbeRecord.config``."""
        merged = dict(self.payload.config_statuses)
        merged["export_guardrail_status"] = self.export_status
        return merged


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
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


__all__ = [
    "FORBIDDEN_SUBSTRINGS",
    "KernelParityEvaluation",
    "check_stablehlo_export_guardrail",
    "evaluate_spec_parity",
    "split_factory_output",
]
