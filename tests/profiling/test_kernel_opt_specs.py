"""Hermetic CPU unit & parity tests for ``prolix.profiling.specs`` & ``parity``."""

from __future__ import annotations

import inspect
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from xtrax.profiling.record import ProbeRecord
from xtrax.profiling.triage import triage_probe_bundle
from xtrax.testing.kernel_parity import compare_outputs

from prolix.profiling import specs as specs_mod
from prolix.profiling.loop import sanitize_probe_id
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

pytestmark = pytest.mark.fast

EXPECTED_SPEC_NAMES: tuple[str, ...] = (
    "morton_tile_pairs",
    "spme_spread_gather",
    "bonded_all_fused",
    "gbsa_tile",
    "ragged_tile_pairs",
    "baoab_interstep",
    "e2e_explicit_step",
    "prolate_tile_pairs",
    "e2e_prolate_step",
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
    assert len(KERNEL_PROBE_SPECS) == 9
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


@pytest.mark.slow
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
    tol = spec.max_rel_err_for_scale(spec.default_scale)
    assert merged_metrics["parity_rel_err"] <= tol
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
    corr_res = compare_outputs(corrupt_out, ref_out, rel=tol)
    assert not corr_res.ok, f"{spec_name}: corrupt_fn unexpectedly passed parity"


def test_check_stablehlo_export_guardrail_flags_custom_call() -> None:
    def leaked_fn(x: jax.Array) -> jax.Array:
        return jax.pure_callback(
            lambda v: v,
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            x,
        )

    status, metrics = check_stablehlo_export_guardrail(
        leaked_fn,
        (jnp.ones((4,), dtype=jnp.float32),),
    )
    assert status == "fail"
    assert metrics["export_custom_call_count"] >= 1.0


def test_corrupt_scalar_or_vec_rejects_large_dhfr_scale_energy() -> None:
    ref_large = jnp.array([396942.88], dtype=jnp.float32)

    def _large_fn(x: jax.Array) -> jax.Array:
        return x

    corrupt_large = specs_mod._corrupt_scalar_or_vec(_large_fn)(ref_large)
    res = compare_outputs(corrupt_large, ref_large, rel=1e-4)
    assert not res.ok, "Fixed +1.0 would have passed at 4e5; scale-relative corruption must fail"


@pytest.mark.slow
def test_bonded_all_fused_vjp_and_x64_restoration() -> None:
    spec = get_kernel_probe_spec("bonded_all_fused")
    jax.config.update("jax_enable_x64", False)

    eval_single = evaluate_spec_parity(spec, scale=spec.default_scale, check_vjp=True, check_export=True)
    assert eval_single.merged_config()["vjp_parity_status"] == "pass"
    assert eval_single.merged_config()["corruption_control_status"] == "pass"
    assert bool(jax.config.read("jax_enable_x64")) is False

    mixed_scale = encode_scale(system_idx=0, num_replicas=1, precision="mixed")
    eval_mixed = evaluate_spec_parity(spec, scale=mixed_scale, check_vjp=False, check_export=False)
    assert eval_mixed.merged_config()["non_degeneracy_status"] == "pass"
    assert bool(jax.config.read("jax_enable_x64")) is False


def test_ragged_tile_pairs_n_atoms_invariant_across_batch_sizes() -> None:
    spec = get_kernel_probe_spec("ragged_tile_pairs")
    s1 = encode_scale(system_idx=4, num_replicas=1, precision="single")
    s4 = encode_scale(system_idx=4, num_replicas=4, precision="single")
    a1, kw1 = specs_mod.inputs_ragged_tile_pairs(s1)
    a4, kw4 = specs_mod.inputs_ragged_tile_pairs(s4)

    n1 = int(spec.n_atoms_fn(a1, kw1))
    n4 = int(spec.n_atoms_fn(a4, kw4))
    assert n1 == n4 == 3000

    base = {
        "n_executions": 10.0,
        "n_compilations": 0.0,
        "output_l2_norm": 4.2,
        "parity_rel_err": 1e-6,
        "corruption_rel_err": 0.5,
        "work_active_count": 100.0,
        "active_work_ratio": 0.8,
    }
    cfg = {
        "kernel": "ragged_tile_pairs",
        "system": "triclinic_water",
        "precision": "single",
        "step_time_basis": "batch",
        "non_degeneracy_status": "pass",
        "corruption_control_status": "pass",
    }
    r1 = ProbeRecord(
        probe_id="prolix.ragged_tile_pairs.triclinic_water.B1.single",
        stage=2,
        n_atoms=n1,
        num_replicas=1,
        bucket_capacity=3072,
        platform="gpu",
        device_kind="NVIDIA L40S",
        x64_enabled=False,
        jax_version="0.10.2",
        jaxlib_version="0.10.2",
        xla_flags="",
        git_sha="a" * 40,
        metrics={**base, "total_step_seconds": 1.0},
        config=cfg,
    )
    r4 = ProbeRecord(
        probe_id="prolix.ragged_tile_pairs.triclinic_water.B4.single",
        stage=2,
        n_atoms=n4,
        num_replicas=4,
        bucket_capacity=3072,
        platform="gpu",
        device_kind="NVIDIA L40S",
        x64_enabled=False,
        jax_version="0.10.2",
        jaxlib_version="0.10.2",
        xla_flags="",
        git_sha="a" * 40,
        metrics={**base, "total_step_seconds": 10.0},
        config=cfg,
    )
    findings = triage_probe_bundle(r4, batch_scaling_pair=(r1, r4))
    assert any(f.category.value == "atomic_contention" for f in findings)
    assert sanitize_probe_id("prolix.a/b") == "prolix.a_b"


def test_max_rel_err_for_scale_is_precision_aware() -> None:
    baoab_spec = get_kernel_probe_spec("baoab_interstep")
    e2e_spec = get_kernel_probe_spec("e2e_explicit_step")
    bonded_spec = get_kernel_probe_spec("bonded_all_fused")

    assert baoab_spec.max_rel_err_for_scale(encode_scale(2, 1, "single")) == pytest.approx(1.5e-2)
    assert baoab_spec.max_rel_err_for_scale(encode_scale(2, 1, "mixed")) == pytest.approx(1e-5)
    assert e2e_spec.max_rel_err_for_scale(encode_scale(2, 1, "single")) == pytest.approx(3e-3)
    assert e2e_spec.max_rel_err_for_scale(encode_scale(2, 1, "mixed")) == pytest.approx(1e-4)
    assert bonded_spec.max_rel_err_for_scale(encode_scale(2, 1, "single")) == pytest.approx(1e-4)
    assert bonded_spec.max_rel_err_for_scale(encode_scale(2, 1, "mixed")) == pytest.approx(1e-4)


def test_corrupt_pos_mom_rejects_dhfr_scale_coordinates() -> None:
    pos_ref = jnp.full((1, 23558, 3), 31.0, dtype=jnp.float32)
    mom_ref = jnp.zeros((1, 23558, 3), dtype=jnp.float32)
    corrupted = specs_mod._corrupt_pos_mom(lambda: (pos_ref, mom_ref))()
    res = compare_outputs(corrupted, (pos_ref, mom_ref), rel=1.5e-2)
    assert not res.ok
    rel_err = float(
        jnp.linalg.norm(corrupted[0] - pos_ref) / jnp.linalg.norm(pos_ref)
    )
    assert rel_err >= 0.05


@pytest.mark.slow
def test_bonded_all_fused_vjp_parity_ignores_pbc_straddling_box_grad() -> None:
    from xtrax.testing.kernel_parity import vjp_parity

    from prolix.physics.pallas_bonded import make_bonded_all_fused_op

    base_args, _ = specs_mod.inputs_bonded_all_fused(encode_scale(0, 1, "single"))
    # Shift one atom across the box wall so the first bond wraps across PBC.
    box6 = base_args[22]
    b_idx = base_args[1]
    a0 = int(b_idx[0, 0])
    a1 = int(b_idx[0, 1])
    pos_pbc = base_args[0].at[:, a0, 0].set(0.5).at[:, a1, 0].set(float(box6[0, 0]) - 0.5)
    pbc_args = (pos_pbc, *base_args[1:])

    op = make_bonded_all_fused_op(
        has_box=True,
        dist_eps=1e-10,
        b0_is_ji=True,
        angle_regularization_mode="legacy_denom_eps",
        cmap_first_is_psi=False,
        compute_param_grads=True,
    )
    vp = vjp_parity(
        op.vjp_kernels["cpu"],
        specs_mod._reference_bonded_all_fused,
        pbc_args,
        key=jax.random.PRNGKey(0),
        rtol=1e-4,
        rel=1e-4,
    )
    assert vp.ok
    assert vp.rel_l2[22] == 0.0


def test_prolate_c1_grid_sizing_and_probe_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PROLATE_C1=10.75 grid sizing, 7 A / 9 A cutoff, pair_chunk_mask, and mixed parity."""
    from prolix.physics.prolate_splitting import compute_prolate_p1_grid_dims

    dhfr_box = jnp.array([62.23, 62.23, 62.23], dtype=jnp.float32)
    assert compute_prolate_p1_grid_dims(dhfr_box, 9.0, oversample=2.0) == (48, 48, 48)
    assert compute_prolate_p1_grid_dims(dhfr_box, 7.0, oversample=2.0) == (64, 64, 64)

    monkeypatch.setenv("PROLIX_PROBE_CUTOFF_A", "7.0")
    monkeypatch.setenv("PROLIX_PROBE_PROLATE_GRID", "prolate_c1")

    for cmask_flag, exp_len in (("off", 18), ("on", 19)):
        monkeypatch.setenv("PROLIX_PROBE_PAIR_CHUNK_MASK", cmask_flag)
        spec_tp = get_kernel_probe_spec("prolate_tile_pairs")
        assert spec_tp.supports_mixed is True
        scale_m = encode_scale(system_idx=0, num_replicas=1, precision="mixed")
        args_tp, _ = specs_mod.inputs_prolate_tile_pairs(scale_m)
        assert len(args_tp) == exp_len
        assert args_tp[0].dtype == jnp.float64
        eval_tp = evaluate_spec_parity(spec_tp, scale=scale_m, check_export=True)
        assert eval_tp.merged_config()["non_degeneracy_status"] == "pass"
        assert eval_tp.merged_config()["corruption_control_status"] == "pass"
        assert eval_tp.export_status == "pass"
        assert eval_tp.merged_metrics()["parity_rel_err"] <= spec_tp.max_rel_err_for_scale(scale_m)
        jax.config.update("jax_enable_x64", False)

    spec_e2e = get_kernel_probe_spec("e2e_prolate_step")
    scale_s = encode_scale(system_idx=0, num_replicas=1, precision="single")
    args_e2e, _ = specs_mod.inputs_e2e_prolate_step(scale_s)
    assert len(args_e2e) == 38
    assert args_e2e[36].shape[-3:] == compute_prolate_p1_grid_dims(args_e2e[9], 7.0, oversample=2.0)
    eval_e2e = evaluate_spec_parity(spec_e2e, scale=scale_s, check_export=True)
    assert eval_e2e.merged_config()["non_degeneracy_status"] == "pass"
    assert eval_e2e.export_status == "pass"
