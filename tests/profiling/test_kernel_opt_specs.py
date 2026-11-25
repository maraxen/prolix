"""Hermetic CPU unit & parity tests for ``prolix.profiling.specs`` & ``parity``."""

from __future__ import annotations

import inspect
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from prolix.profiling.parity import (
    KernelParityEvaluation,
    check_stablehlo_export_guardrail,
    evaluate_spec_parity,
)
from prolix.profiling.specs import (
    KERNEL_PROBE_SPECS,
    SYSTEM_PRESETS,
    KernelProbeSpec,
    ScaleConfig,
    decode_scale,
    encode_scale,
    get_kernel_probe_spec,
    list_kernel_probe_specs,
)
from xtrax.testing.kernel_parity import compare_outputs

from prolix.profiling import specs as specs_mod

pytestmark = pytest.mark.fast

EXPECTED_SPEC_NAMES: tuple[str, ...] = (
    "morton_tile_pairs",
    "spme_spread_gather",
    "bonded_all_fused",
    "gbsa_tile",
    "ragged_tile_pairs",
    "baoab_interstep",
    "e2e_explicit_step",
)


def _eval_corrupt_output(
    corrupt_fn: Any,
    run_fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Invoke ``spec.corrupt_fn`` whether it wraps ``run_fn`` or accepts inputs directly."""
    sig = inspect.signature(corrupt_fn)
    params = list(sig.parameters.values())
    takes_fn_wrapper = (
        len(params) == 1
        and params[0].kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        and (
            params[0].name in ("fn", "kernel", "func", "f", "target")
            or len(args) != 1
            or bool(kwargs)
        )
    )
    if takes_fn_wrapper:
        wrapped = corrupt_fn(run_fn)
        return wrapped(*args, **kwargs)
    return corrupt_fn(*args, **kwargs)


def test_kernel_probe_specs_registry_has_all_seven_specs() -> None:
    assert set(KERNEL_PROBE_SPECS.keys()) == set(EXPECTED_SPEC_NAMES)
    assert len(KERNEL_PROBE_SPECS) == 7
    assert len(SYSTEM_PRESETS) >= 1

    listed = list_kernel_probe_specs()
    listed_names = [
        item.name if isinstance(item, KernelProbeSpec) else str(item) for item in listed
    ]
    assert set(listed_names) == set(EXPECTED_SPEC_NAMES)

    for name in EXPECTED_SPEC_NAMES:
        spec = get_kernel_probe_spec(name)
        assert isinstance(spec, KernelProbeSpec)
        assert spec == KERNEL_PROBE_SPECS[name]
        assert hasattr(specs_mod, f"run_{name}")
        assert hasattr(specs_mod, f"inputs_{name}")

    with pytest.raises((KeyError, ValueError)):
        get_kernel_probe_spec("nonexistent_kernel_spec")


def test_encode_decode_scale_roundtrip_and_bounds() -> None:
    for system_idx in range(len(SYSTEM_PRESETS)):
        for num_replicas in (1, 2, 4, 8):
            for precision in ("single", "mixed"):
                scale = encode_scale(
                    system_idx=system_idx,
                    num_replicas=num_replicas,
                    precision=precision,
                )
                assert isinstance(scale, int)
                decoded = decode_scale(scale)
                assert decoded == ScaleConfig(
                    system_idx=system_idx,
                    num_replicas=num_replicas,
                    precision=precision,
                )

    with pytest.raises(ValueError, match=r".+"):
        encode_scale(system_idx=-1, num_replicas=1, precision="single")
    with pytest.raises(ValueError, match=r".+"):
        encode_scale(system_idx=len(SYSTEM_PRESETS) + 100, num_replicas=1, precision="single")
    with pytest.raises(ValueError, match=r".+"):
        encode_scale(system_idx=0, num_replicas=0, precision="single")
    with pytest.raises(ValueError, match=r".+"):
        encode_scale(system_idx=0, num_replicas=-2, precision="single")
    with pytest.raises(ValueError, match=r".+"):
        encode_scale(system_idx=0, num_replicas=1, precision="invalid_precision")
    with pytest.raises(ValueError, match=r".+"):
        decode_scale(-1)


def test_check_stablehlo_export_guardrail_clean_fn() -> None:
    def clean_fn(x: jax.Array) -> jax.Array:
        return jnp.sum(x * x)

    status, metrics = check_stablehlo_export_guardrail(
        clean_fn,
        (jnp.ones((8,), dtype=jnp.float32),),
    )
    assert status == "pass"
    assert metrics["export_custom_call_count"] == 0.0
    assert metrics["export_artifact_bytes"] > 0.0


@pytest.mark.parametrize("spec_name", EXPECTED_SPEC_NAMES)
def test_spec_inputs_parity_export_and_corruption_control(spec_name: str) -> None:
    spec = get_kernel_probe_spec(spec_name)
    inputs_fn = getattr(specs_mod, f"inputs_{spec_name}")
    run_fn = getattr(specs_mod, f"run_{spec_name}")

    produced = inputs_fn(spec.default_scale)
    assert isinstance(produced, tuple)
    assert len(produced) == 2
    args, kwargs = produced
    assert isinstance(args, tuple)
    assert isinstance(kwargs, dict)

    evaluation = evaluate_spec_parity(spec, scale=spec.default_scale, check_export=True)
    assert isinstance(evaluation, KernelParityEvaluation)

    merged_config = evaluation.merged_config()
    merged_metrics = evaluation.merged_metrics()

    assert merged_config["non_degeneracy_status"] == "pass"
    assert merged_config["corruption_control_status"] == "pass"
    assert merged_metrics["output_l2_norm"] > 0.0
    assert merged_metrics["parity_rel_err"] <= spec.default_max_rel_err
    assert merged_metrics["work_active_count"] > 0.0
    assert 0.0 < merged_metrics["active_work_ratio"] <= 1.0
    assert evaluation.export_status == "pass"
    assert evaluation.export_metrics["export_custom_call_count"] == 0.0
    assert merged_metrics["export_custom_call_count"] == 0.0

    # Spec's corruption control must fail parity against the passing kernel output.
    ref_out = jax.block_until_ready(run_fn(*args, **kwargs))
    corrupt_out = jax.block_until_ready(
        _eval_corrupt_output(spec.corrupt_fn, run_fn, args, kwargs)
    )
    corr_res = compare_outputs(corrupt_out, ref_out, rel=spec.default_max_rel_err)
    assert not corr_res.ok, f"{spec_name}: corrupt_fn unexpectedly passed parity"
