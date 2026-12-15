"""Isolated subprocess entrypoint for parity, work-metric, and export checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import jax
from xtrax.cli.loader import load_fn

from prolix.profiling.parity import evaluate_spec_parity, split_factory_output
from prolix.profiling.specs import decode_scale, get_kernel_probe_spec

if TYPE_CHECKING:
    from collections.abc import Sequence


def _parity_all_passed(config_statuses: dict[str, str], export_status: str) -> bool:
    return (
        config_statuses.get("non_degeneracy_status") == "pass"
        and config_statuses.get("corruption_control_status") == "pass"
        and config_statuses.get("vjp_parity_status") != "fail"
        and export_status != "fail"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run parity evaluation in a clean process and write JSON summary to ``--out-json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--scale", type=int, required=True)
    parser.add_argument("--check-vjp", action="store_true")
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    spec = get_kernel_probe_spec(args.spec)
    decode_scale(args.scale)
    factory = load_fn(spec.inputs_spec)
    spec_args, spec_kwargs = split_factory_output(factory(args.scale))
    n_atoms = int(spec.n_atoms_fn(spec_args, spec_kwargs))
    bucket_capacity = spec.bucket_capacity_fn(spec_args, spec_kwargs)

    evaluation = evaluate_spec_parity(
        spec,
        scale=args.scale,
        check_vjp=args.check_vjp,
        check_export=not args.no_export,
    )
    payload = {
        "n_atoms": n_atoms,
        "bucket_capacity": None if bucket_capacity is None else int(bucket_capacity),
        "default_backend": jax.default_backend(),
        "metrics": dict(evaluation.payload.metrics),
        "config_statuses": dict(evaluation.payload.config_statuses),
        "work_metrics": dict(evaluation.work_metrics),
        "export_metrics": dict(evaluation.export_metrics),
        "margin_metrics": dict(evaluation.margin_metrics),
        "export_status": evaluation.export_status,
        "passed": _parity_all_passed(
            evaluation.payload.config_statuses,
            evaluation.export_status,
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
