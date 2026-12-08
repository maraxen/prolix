"""Unit, jaxpr, export, and parity tests for Lever 4 SoA / FFI SPME wiring."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.ffi.spme import can_use_ffi_spme
from prolix.physics.pallas_tile_pairs import (
    _pallas_bonded_and_tile_pairs_soa,
    pallas_build_morton_tile_pairs_gpu,
    precompute_dedup_excl_edges,
    prepare_fused_bonded_buffers,
)
from prolix.profiling import specs as specs_mod
from prolix.profiling.parity import check_stablehlo_export_guardrail, evaluate_spec_parity

pytestmark = pytest.mark.fast


def _make_small_periodic_box_system() -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    Any,
]:
    rng = np.random.default_rng(123)
    n_act = 32
    box = jnp.array([22.0, 22.0, 22.0], dtype=jnp.float32)
    pos = jnp.asarray(rng.uniform(1.0, 21.0, size=(1, n_act, 3)), dtype=jnp.float32)
    q_raw = rng.uniform(-0.5, 0.5, size=(n_act,))
    q_raw -= np.mean(q_raw)
    q = jnp.asarray(q_raw[None, :], dtype=jnp.float32)
    sig = jnp.asarray(rng.uniform(2.6, 3.6, size=(1, n_act)), dtype=jnp.float32)
    eps = jnp.asarray(rng.uniform(0.05, 0.25, size=(1, n_act)), dtype=jnp.float32)
    mask = jnp.ones((1, n_act), dtype=jnp.bool_)
    excl_idx = np.full((n_act, 2), -1, dtype=np.int32)
    excl_idx[0, 0] = 1
    excl_idx[1, 0] = 0
    excl_idx[2, 0] = 3
    excl_idx[3, 0] = 2
    excl_sv = np.zeros((n_act, 2), dtype=np.float32)
    excl_se = np.zeros((n_act, 2), dtype=np.float32)
    excl_sv[2, 0] = 0.5
    excl_sv[3, 0] = 0.5
    excl_se[2, 0] = 1.0 / 1.2
    excl_se[3, 0] = 1.0 / 1.2
    dedup = precompute_dedup_excl_edges(excl_idx, excl_sv, excl_se, n_act)
    return pos, q, sig, eps, mask, box, dedup


@pytest.mark.parametrize("comb_rule", ["lorentz_berthelot", "geometric"])
def test_sig_half_and_sq_eps_precompute_parity_and_pytree(comb_rule: str) -> None:
    """Verify MortonTilePairState precomputes sig_half_m/sq_eps_m and matches on-the-fly path."""
    pos, q, sig, eps, mask, box, dedup = _make_small_periodic_box_system()
    tp = pallas_build_morton_tile_pairs_gpu(
        pos,
        q,
        sig,
        eps,
        mask,
        box[None, :],
        dedup,
        n_act=32,
        max_pairs=16,
        cutoff=9.0,
        skin=1.5,
        interpret=True,
    )
    assert tp.sig_half_m is not None
    assert tp.sq_eps_m is not None
    assert tp.sig_half_m.dtype == jnp.float32
    assert tp.sq_eps_m.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(tp.sig_half_m), 0.5 * np.asarray(tp.sig_m), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(tp.sq_eps_m),
        np.sqrt(np.maximum(np.asarray(tp.eps_m), 0.0)),
        rtol=1e-6,
        atol=1e-6,
    )

    leaves, treedef = jax.tree_util.tree_flatten(tp)
    tp_rt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert tp_rt.sig_half_m is not None and tp_rt.sq_eps_m is not None
    np.testing.assert_array_equal(np.asarray(tp_rt.sig_half_m), np.asarray(tp.sig_half_m))
    np.testing.assert_array_equal(np.asarray(tp_rt.sq_eps_m), np.asarray(tp.sq_eps_m))

    pos_m = jnp.take_along_axis(pos, tp.perm[:, :, None], axis=1)
    n_act_pad = tp.n_act_blocks * 32
    bonded = prepare_fused_bonded_buffers(1)
    lam_flat = jnp.ones((1,), dtype=jnp.float32)
    box_flat = box.reshape(3)

    def _call(sig_pre: jax.Array | None, eps_pre: jax.Array | None):
        return _pallas_bonded_and_tile_pairs_soa(
            1,
            pos_m[:, :, 0].reshape(n_act_pad),
            pos_m[:, :, 1].reshape(n_act_pad),
            pos_m[:, :, 2].reshape(n_act_pad),
            tp.q_m.reshape(n_act_pad),
            tp.sig_m.reshape(n_act_pad),
            tp.eps_m.reshape(n_act_pad),
            tp.mask_m.reshape(n_act_pad),
            tp.inv_perm.reshape(n_act_pad),
            tp.pair_ti.reshape(tp.max_pairs),
            tp.pair_tj.reshape(tp.max_pairs),
            tp.excl_full_bits.reshape(tp.max_pairs * 32),
            tp.excl_14_bits.reshape(tp.max_pairs * 32),
            tp.n_valid_pairs.reshape(1),
            box_flat,
            lam_flat,
            bonded,
            n_act=tp.n_act,
            n_act_blocks=tp.n_act_blocks,
            max_pairs=tp.max_pairs,
            pme_alpha=0.0,
            cutoff=9.0,
            include_pme_excl_erf=True,
            lj_combining_rule=comb_rule,
            compute_energy=True,
            is_triclinic=False,
            is_unit_lam=True,
            interpret=True,
            pair_chunk_mask=(
                None if tp.pair_chunk_mask is None else tp.pair_chunk_mask.reshape(tp.max_pairs)
            ),
            electrostatic_splitting="prolate_p1",
            sig_eff_m_pre=sig_pre,
            sq_eps_m_pre=eps_pre,
        )

    e_ref, fx_ref, fy_ref, fz_ref = _call(None, None)
    e_pre, fx_pre, fy_pre, fz_pre = _call(
        tp.sig_half_m.reshape(n_act_pad), tp.sq_eps_m.reshape(n_act_pad)
    )
    np.testing.assert_allclose(np.asarray(e_pre), np.asarray(e_ref), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(fx_pre), np.asarray(fx_ref), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(fy_pre), np.asarray(fy_ref), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(fz_pre), np.asarray(fz_ref), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("pme_order", [4, 3])
@pytest.mark.parametrize("precision", ["single", "mixed"])
def test_e2e_prolate_step_soa_zero_argsort_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    pme_order: int,
    precision: str,
) -> None:
    """Verify run_e2e_prolate_step has 0 argsort ops, passes export, and matches reference."""
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    monkeypatch.setenv("PROLIX_PROBE_PME_ORDER", str(pme_order))
    try:
        scale = specs_mod.encode_scale(system_idx=0, num_replicas=1, precision=precision)
        args, kwargs = specs_mod.inputs_e2e_prolate_step(scale)
        assert len(args) == 37
        assert all(isinstance(v, jax.Array) for v in kwargs.values())

        jaxpr = jax.make_jaxpr(specs_mod.run_e2e_prolate_step)(*args, **kwargs)
        jaxpr_txt = str(jaxpr)
        assert "argsort" not in jaxpr_txt
        assert "sort[" not in jaxpr_txt

        got = specs_mod.run_e2e_prolate_step(*args, **kwargs)
        ref = specs_mod._reference_e2e_prolate_step(*args, **kwargs)
        tol = 1e-4 if precision == "mixed" else 3e-3
        for g_arr, r_arr in zip(got, ref, strict=True):
            assert g_arr.shape == r_arr.shape
            assert g_arr.dtype == r_arr.dtype
            rel_err = float(jnp.linalg.norm(g_arr - r_arr) / jnp.maximum(jnp.linalg.norm(r_arr), 1e-12))
            assert rel_err <= tol

        status, metrics = check_stablehlo_export_guardrail(
            lambda *a: specs_mod.run_e2e_prolate_step(*a, **kwargs),
            args,
        )
        assert status == "pass"
        assert metrics["export_custom_call_count"] == 0.0
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_can_use_ffi_spme_guards() -> None:
    """Verify FFI SPME gate rejects export/interpret/triclinic/f64 safely."""
    assert not can_use_ffi_spme(interpret=True, order=4)
    assert not can_use_ffi_spme(in_export=True, order=4)
    assert not can_use_ffi_spme(is_triclinic=True, order=4)
    assert not can_use_ffi_spme(dtype=jnp.float64, order=4)
    assert not can_use_ffi_spme(order=5)


def test_e2e_prolate_step_evaluate_spec_parity_export_compact() -> None:
    """Verify evaluate_spec_parity traces kwargs dynamically so export stays < 5 MiB."""
    spec = specs_mod.get_kernel_probe_spec("e2e_prolate_step")
    scale = specs_mod.encode_scale(system_idx=0, num_replicas=2, precision="single")
    ev = evaluate_spec_parity(spec, scale=scale, check_export=True)
    assert ev.export_status == "pass"
    assert ev.export_metrics["export_custom_call_count"] == 0.0
    assert ev.export_metrics["export_artifact_bytes"] < 5_000_000.0
