"""Track C5 parity, differentiation, StableHLO export, and CUDA Triton lowering tests
for modernized ``prolix.physics.pallas_ragged_queue`` kernels.
"""

from __future__ import annotations

import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.constants import COULOMB_CONSTANT, PROLATE_P1_BETAS
from prolix.export import export_context
from prolix.physics.pallas_ragged_queue import (
    _CHUNK_MASK_HAS_EXCL,
    RaggedMortonTilePairs,
    _pallas_nonbonded_tile_pairs_ragged_core,
    _pme_ragged_compiler_params,
    _wrap_grid_idx,
    build_ragged_morton_tile_pairs,
    build_ragged_tile_pair_queue,
    build_ragged_work_queue,
    gather_pallas_ragged,
    pallas_nonbonded_tile_pairs_ragged,
    spme_energy_and_forces_ragged_tiered,
    spme_energy_ragged_tiered,
    spme_forces_ragged_tiered,
    spread_charges_pallas_ragged,
)
from prolix.physics.pme import (
    _gather_reference,
    _spread_charges_reference,
    spme_reciprocal_energy,
    spme_self_energy,
)

_FORBIDDEN_EXPORT_TARGETS = (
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


def _assert_portable_stablehlo(hlo_text: str, label: str) -> None:
    # Check executable MLIR body (excluding #loc source-file/function-name debug metadata)
    body = "\n".join(
        line for line in hlo_text.splitlines() if not line.lstrip().startswith("#loc")
    ).lower()
    for tok in _FORBIDDEN_EXPORT_TARGETS:
        assert tok not in body, f"Forbidden token {tok!r} in StableHLO ({label})"


def _rhombic_dodecahedron_box(a: float) -> np.ndarray:
    return np.array(
        [
            [a, 0.0, 0.0],
            [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
            [0.5 * a, a / (2.0 * np.sqrt(3.0)), a * np.sqrt(2.0 / 3.0)],
        ],
        dtype=np.float64,
    )


def _truncated_octahedron_box(a: float) -> np.ndarray:
    return np.array(
        [
            [a, 0.0, 0.0],
            [a / 3.0, 2.0 * np.sqrt(2.0) * a / 3.0, 0.0],
            [-a / 3.0, np.sqrt(2.0) * a / 3.0, np.sqrt(2.0 / 3.0) * a],
        ],
        dtype=np.float64,
    )


def _make_heterogeneous_batch(
    *,
    seed: int = 123,
    triclinic: bool = False,
    n_reals: tuple[int, ...] = (20, 44, 72),
    n_pad: int = 96,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    B = len(n_reals)
    if triclinic:
        boxes_np = np.stack(
            [
                np.diag([26.0, 26.0, 26.0]),
                _rhombic_dodecahedron_box(32.0),
                _truncated_octahedron_box(36.0),
            ],
            axis=0,
        ).astype(np.float32)
    else:
        boxes_np = np.array(
            [
                [24.0, 26.0, 28.0],
                [30.0, 32.0, 29.0],
                [34.0, 31.0, 36.0],
            ],
            dtype=np.float32,
        )

    pos_np = np.zeros((B, n_pad, 3), dtype=np.float32)
    q_np = np.zeros((B, n_pad), dtype=np.float32)
    sig_np = np.ones((B, n_pad), dtype=np.float32)
    eps_np = np.zeros((B, n_pad), dtype=np.float32)
    mask_np = np.zeros((B, n_pad), dtype=bool)
    excl_idx = np.full((B, n_pad, 4), -1, dtype=np.int32)
    excl_sv = np.ones((B, n_pad, 4), dtype=np.float32)
    excl_se = np.ones((B, n_pad, 4), dtype=np.float32)

    for b, nr in enumerate(n_reals):
        # Generate well-separated points inside the box so LJ forces stay moderate
        pts: list[np.ndarray] = []
        h_mat = boxes_np[b] if triclinic else np.diag(boxes_np[b])
        while len(pts) < nr:
            cand_s = rng.uniform(0.02, 0.98, size=(3,))
            cand = cand_s @ h_mat
            if not pts or min(float(np.linalg.norm(cand - p)) for p in pts) >= 2.2:
                pts.append(cand)
        pos_np[b, :nr] = np.asarray(pts, dtype=np.float32)
        q_raw = rng.uniform(-0.6, 0.6, size=(nr,)).astype(np.float32)
        q_raw -= np.mean(q_raw)
        q_np[b, :nr] = q_raw
        sig_np[b, :nr] = rng.uniform(2.5, 3.8, size=(nr,)).astype(np.float32)
        # Mix zero-eps (like TIP3P hydrogens) and nonzero-eps atoms
        eps_vals = rng.uniform(0.05, 0.25, size=(nr,)).astype(np.float32)
        eps_vals[rng.random(nr) < 0.35] = 0.0
        eps_np[b, :nr] = eps_vals
        mask_np[b, :nr] = True

        # Add 1-2/1-3 full exclusions and 1-4 scaled exclusions on the first 4 atoms
        # (clustered near origin so Morton sorting groups them into tile 0, leaving
        # remaining tiles cleanly exclusion-free to exercise both has_excl branches!)
        for i in range(min(4, nr - 2)):
            excl_idx[b, i, 0] = i + 1
            excl_sv[b, i, 0] = 0.0
            excl_se[b, i, 0] = 0.0
            excl_idx[b, i, 1] = i + 2
            excl_sv[b, i, 1] = 0.5
            excl_se[b, i, 1] = float(1.0 / 1.2)

    return {
        "pos_np": pos_np,
        "q_np": q_np,
        "sig_np": sig_np,
        "eps_np": eps_np,
        "mask_np": mask_np,
        "boxes_np": boxes_np,
        "excl_idx": excl_idx,
        "excl_sv": excl_sv,
        "excl_se": excl_se,
        "n_reals": n_reals,
        "n_pad": n_pad,
        "triclinic": triclinic,
    }


def _dense_f64_reference(
    pos_np: np.ndarray,
    q_np: np.ndarray,
    sig_np: np.ndarray,
    eps_np: np.ndarray,
    mask_np: np.ndarray,
    boxes_np: np.ndarray,
    excl_idx: np.ndarray,
    excl_sv: np.ndarray,
    excl_se: np.ndarray,
    *,
    cutoff: float,
    pme_alpha: float = 0.0,
    electrostatic_splitting: str = "ewald",
    include_pme_excl_erf: bool = False,
    lj_combining_rule: str = "lorentz_berthelot",
    triclinic: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 dense pairwise reference via jax.value_and_grad."""
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        B, N, _ = pos_np.shape
        e_out = np.zeros((B,), dtype=np.float64)
        f_out = np.zeros((B, N, 3), dtype=np.float64)
        is_prolate = electrostatic_splitting == "prolate_p1"
        is_geom = lj_combining_rule == "geometric"

        def _eval_rep_f64(
            p_arr: jax.Array,
            q_b: jax.Array,
            s_b: jax.Array,
            e_b: jax.Array,
            m_b: jax.Array,
            wv_j: jax.Array,
            we_j: jax.Array,
            isf_j: jax.Array,
            h_mat: np.ndarray,
        ) -> tuple[float, np.ndarray]:
            ax, by, cz = float(h_mat[0, 0]), float(h_mat[1, 1]), float(h_mat[2, 2])
            bx_t, cx_t, cy_t = float(h_mat[1, 0]), float(h_mat[2, 0]), float(h_mat[2, 1])
            ut = jnp.triu(jnp.ones((N, N), dtype=jnp.bool_), k=1)

            def _e_fn(p_in):
                dx = p_in[:, None, 0] - p_in[None, :, 0]
                dy = p_in[:, None, 1] - p_in[None, :, 1]
                dz = p_in[:, None, 2] - p_in[None, :, 2]
                sz = jnp.floor(dz / cz + 0.5)
                dx = dx - sz * cx_t
                dy = dy - sz * cy_t
                dz = dz - sz * cz
                sy = jnp.floor(dy / by + 0.5)
                dx = dx - sy * bx_t
                dy = dy - sy * by
                sx = jnp.floor(dx / ax + 0.5)
                dx = dx - sx * ax
                r2_raw = dx * dx + dy * dy + dz * dz
                valid = ut & m_b[:, None] & m_b[None, :] & (r2_raw < cutoff * cutoff)
                if not include_pme_excl_erf:
                    valid = valid & (~isf_j)
                r2 = jnp.where(valid, r2_raw, 1.0)
                r = jnp.sqrt(r2)

                sig_ij = (
                    jnp.sqrt(jnp.maximum(s_b[:, None] * s_b[None, :], 0.0))
                    if is_geom
                    else 0.5 * (s_b[:, None] + s_b[None, :])
                )
                eps_ij = jnp.sqrt(jnp.maximum(e_b[:, None] * e_b[None, :], 0.0))
                has_lj = valid & (sig_ij > 0.0) & (eps_ij > 0.0)
                sr6 = (sig_ij / r) ** 6
                e_lj = jnp.where(has_lj, wv_j * 4.0 * eps_ij * (sr6 * sr6 - sr6), 0.0)

                qq = COULOMB_CONSTANT * q_b[:, None] * q_b[None, :]
                if is_prolate:
                    y = jnp.maximum(1.0 - r2_raw / (cutoff * cutoff), 0.0)
                    p_val = jnp.asarray(PROLATE_P1_BETAS[6], dtype=jnp.float64)
                    for bj in reversed(PROLATE_P1_BETAS[:-1]):
                        p_val = bj + y * p_val
                    if include_pme_excl_erf:
                        e_c = qq * (we_j / r - p_val / cutoff)
                    else:
                        e_c = qq * we_j * (1.0 / r - p_val / cutoff)
                elif pme_alpha > 0.0:
                    if include_pme_excl_erf:
                        e_c = qq * (we_j - jax.scipy.special.erf(pme_alpha * r)) / r
                    else:
                        e_c = qq * we_j * jax.scipy.special.erfc(pme_alpha * r) / r
                else:
                    e_c = qq * we_j / r
                return jnp.sum(jnp.where(valid, e_lj + e_c, 0.0))

            ev, gp = jax.value_and_grad(_e_fn)(p_arr)
            return float(ev), -np.asarray(gp, dtype=np.float64)

        for b in range(B):
            w_vdw = np.ones((N, N), dtype=np.float64)
            w_elec = np.ones((N, N), dtype=np.float64)
            is_full = np.zeros((N, N), dtype=bool)
            for i in range(N):
                for k in range(excl_idx.shape[-1]):
                    j = int(excl_idx[b, i, k])
                    if 0 <= j < N and j != i:
                        sv = float(excl_sv[b, i, k])
                        se = float(excl_se[b, i, k])
                        if sv < 1.0 - 1e-6 or se < 1.0 - 1e-6:
                            if sv <= 1e-6 and se <= 1e-6:
                                is_full[i, j] = is_full[j, i] = True
                                w_vdw[i, j] = w_vdw[j, i] = 0.0
                                w_elec[i, j] = w_elec[j, i] = 0.0
                            else:
                                w_vdw[i, j] = w_vdw[j, i] = sv
                                w_elec[i, j] = w_elec[j, i] = se

            h_mat = (
                boxes_np[b].astype(np.float64)
                if triclinic
                else np.diag(boxes_np[b].astype(np.float64))
            )
            e_out[b], f_out[b] = _eval_rep_f64(
                jnp.asarray(pos_np[b], dtype=jnp.float64),
                jnp.asarray(q_np[b], dtype=jnp.float64),
                jnp.asarray(sig_np[b], dtype=jnp.float64),
                jnp.asarray(eps_np[b], dtype=jnp.float64),
                jnp.asarray(mask_np[b], dtype=jnp.bool_),
                jnp.asarray(w_vdw, dtype=jnp.float64),
                jnp.asarray(w_elec, dtype=jnp.float64),
                jnp.asarray(is_full, dtype=jnp.bool_),
                h_mat,
            )
        return e_out, f_out
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_wrap_grid_idx_branchless_exact() -> None:
    """Verify branchless _wrap_grid_idx matches integer modulo for pow2 and non-pow2 K."""
    for K in (8, 16, 18, 24, 54, 60, 64):
        idx = jnp.arange(-K, 2 * K, dtype=jnp.int32)
        got = _wrap_grid_idx(idx, K)
        ref = jnp.mod(idx, jnp.int32(K))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("triclinic", [False, True])
@pytest.mark.parametrize("lj_rule", ["lorentz_berthelot", "geometric"])
@pytest.mark.parametrize("splitting", ["ewald", "prolate_p1"])
@pytest.mark.parametrize("include_excl", [False, True])
def test_tp_ragged_32x8_chunk_mask_prolate_and_caching_parity(
    triclinic: bool,
    lj_rule: str,
    splitting: str,
    include_excl: bool,
) -> None:
    """Verify 32x8 sub-chunking, i-tile caching, sq_eps, pair_chunk_mask (bit 4), ortho/tri MIC, and prolate_p1."""
    data = _make_heterogeneous_batch(seed=305 if triclinic else 205, triclinic=triclinic)
    cutoff = 8.5
    pme_alpha = 0.34 if splitting == "ewald" else 0.0

    rmp: RaggedMortonTilePairs = build_ragged_morton_tile_pairs(
        jnp.asarray(data["pos_np"]),
        jnp.asarray(data["mask_np"]),
        jnp.asarray(data["boxes_np"]),
        cutoff=cutoff,
        skin=1.5,
        excl_indices=data["excl_idx"],
        excl_scales_vdw=data["excl_sv"],
        excl_scales_elec=data["excl_se"],
        tp_group=4,
    )
    assert rmp.pair_chunk_mask is not None
    cm_np = np.asarray(rmp.pair_chunk_mask)
    ef_np = np.asarray(rmp.excl_full_mask)
    e14_np = np.asarray(rmp.excl_14_mask)
    # Verify bit 4 (_CHUNK_MASK_HAS_EXCL) matches actual exclusion presence on every valid pair!
    any_with_excl = False
    any_without_excl = False
    for b in range(len(data["n_reals"])):
        nv = int(rmp.num_valid_pairs[b])
        expected_has_excl = np.any((ef_np[b, :nv] | e14_np[b, :nv]) != 0, axis=-1)
        got_has_excl = (cm_np[b, :nv] & _CHUNK_MASK_HAS_EXCL) != 0
        np.testing.assert_array_equal(got_has_excl, expected_has_excl)
        any_with_excl = any_with_excl or bool(np.any(expected_has_excl))
        any_without_excl = any_without_excl or bool(np.any(~expected_has_excl))
    # Ensure the batch exercises both exclusion-bearing and exclusion-free fast paths
    assert any_with_excl
    assert any_without_excl

    e_ref, f_ref = _dense_f64_reference(
        data["pos_np"],
        data["q_np"],
        data["sig_np"],
        data["eps_np"],
        data["mask_np"],
        data["boxes_np"],
        data["excl_idx"],
        data["excl_sv"],
        data["excl_se"],
        cutoff=cutoff,
        pme_alpha=pme_alpha,
        electrostatic_splitting=splitting,
        include_pme_excl_erf=include_excl,
        lj_combining_rule=lj_rule,
        triclinic=triclinic,
    )

    q_s = rmp.reorder_atom_array(jnp.asarray(data["q_np"]))
    sig_s = rmp.reorder_atom_array(jnp.asarray(data["sig_np"]), pad_value=1.0)
    eps_s = rmp.reorder_atom_array(jnp.asarray(data["eps_np"]))
    boxes_j = jnp.asarray(data["boxes_np"])

    # Compare without chunk mask (tp_group=1) vs with chunk mask + i-tile caching (tp_group=1 and 4)
    e_no_cm, f_no_cm_s = pallas_nonbonded_tile_pairs_ragged(
        rmp.positions_sorted,
        q_s,
        sig_s,
        eps_s,
        rmp.atom_mask_sorted,
        rmp.tile_pairs,
        rmp.excl_full_mask,
        rmp.excl_14_mask,
        num_valid_pairs=rmp.num_valid_pairs,
        box=boxes_j,
        cutoff=cutoff,
        pme_alpha=pme_alpha,
        lj_combining_rule=lj_rule,
        scale_14_vdw=rmp.scale_14_vdw,
        scale_14_elec=rmp.scale_14_elec,
        include_pme_excl_erf=include_excl,
        electrostatic_splitting=splitting,
        tp_group=1,
        deterministic_forces=True,
        return_forces=True,
        interpret=True,
    )
    _, f_cm_tpg1_s = pallas_nonbonded_tile_pairs_ragged(
        rmp.positions_sorted,
        q_s,
        sig_s,
        eps_s,
        rmp.atom_mask_sorted,
        rmp.tile_pairs,
        rmp.excl_full_mask,
        rmp.excl_14_mask,
        num_valid_pairs=rmp.num_valid_pairs,
        pair_chunk_mask=rmp.pair_chunk_mask,
        box=boxes_j,
        cutoff=cutoff,
        pme_alpha=pme_alpha,
        lj_combining_rule=lj_rule,
        scale_14_vdw=rmp.scale_14_vdw,
        scale_14_elec=rmp.scale_14_elec,
        include_pme_excl_erf=include_excl,
        electrostatic_splitting=splitting,
        tp_group=1,
        deterministic_forces=True,
        return_forces=True,
        interpret=True,
    )
    e_cm, f_cm_s = pallas_nonbonded_tile_pairs_ragged(
        rmp.positions_sorted,
        q_s,
        sig_s,
        eps_s,
        rmp.atom_mask_sorted,
        rmp.tile_pairs,
        rmp.excl_full_mask,
        rmp.excl_14_mask,
        pair_queue=rmp.pair_queue,
        pair_chunk_mask=rmp.pair_chunk_mask,
        box=boxes_j,
        cutoff=cutoff,
        pme_alpha=pme_alpha,
        lj_combining_rule=lj_rule,
        scale_14_vdw=rmp.scale_14_vdw,
        scale_14_elec=rmp.scale_14_elec,
        include_pme_excl_erf=include_excl,
        electrostatic_splitting=splitting,
        deterministic_forces=True,
        return_forces=True,
        interpret=True,
    )
    f_cm = rmp.unsort_atom_array(f_cm_s, n_orig=data["n_pad"])
    np.testing.assert_allclose(np.asarray(e_cm), e_ref, rtol=3e-5, atol=3e-4)
    np.testing.assert_allclose(np.asarray(f_cm), f_ref, rtol=4e-5, atol=4e-4)
    # Bitwise identical forces across tp_group=1 vs tp_group=4 (i-tile caching)!
    np.testing.assert_array_equal(
        np.asarray(f_cm_s).view(np.uint32),
        np.asarray(f_cm_tpg1_s).view(np.uint32),
    )
    # Tight (<= 2 ticks of 2^-20) parity between pair_chunk_mask and pair_chunk_mask=None
    np.testing.assert_allclose(
        np.asarray(f_cm_s),
        np.asarray(f_no_cm_s),
        rtol=1e-6,
        atol=2.0 / (1 << 20),
    )
    np.testing.assert_allclose(np.asarray(e_cm), np.asarray(e_no_cm), rtol=1e-6, atol=1e-5)

    # Also test compute_energy=False elision (both non-det and det_f)
    e_elided, f_elided_s = pallas_nonbonded_tile_pairs_ragged(
        rmp.positions_sorted,
        q_s,
        sig_s,
        eps_s,
        rmp.atom_mask_sorted,
        rmp.tile_pairs,
        rmp.excl_full_mask,
        rmp.excl_14_mask,
        pair_queue=rmp.pair_queue,
        pair_chunk_mask=rmp.pair_chunk_mask,
        box=boxes_j,
        cutoff=cutoff,
        pme_alpha=pme_alpha,
        lj_combining_rule=lj_rule,
        scale_14_vdw=rmp.scale_14_vdw,
        scale_14_elec=rmp.scale_14_elec,
        include_pme_excl_erf=include_excl,
        electrostatic_splitting=splitting,
        deterministic_forces=True,
        return_forces=True,
        compute_energy=False,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(e_elided), np.zeros((3,), dtype=np.float32))
    np.testing.assert_array_equal(
        np.asarray(f_elided_s).view(np.uint32),
        np.asarray(f_cm_s).view(np.uint32),
    )


def test_has_excl_bit_skips_exclusion_mask_on_clean_pairs() -> None:
    """Confirm that when bit 4 (has_excl) is 0, ef_bits/e14_bits are genuinely skipped."""
    data = _make_heterogeneous_batch(seed=404, triclinic=False, n_reals=(16, 32, 48), n_pad=64)
    rmp = build_ragged_morton_tile_pairs(
        jnp.asarray(data["pos_np"]),
        jnp.asarray(data["mask_np"]),
        jnp.asarray(data["boxes_np"]),
        cutoff=8.5,
        skin=1.0,
        tp_group=4,
    )
    q_s = rmp.reorder_atom_array(jnp.asarray(data["q_np"]))
    sig_s = rmp.reorder_atom_array(jnp.asarray(data["sig_np"]), pad_value=1.0)
    eps_s = rmp.reorder_atom_array(jnp.asarray(data["eps_np"]))
    assert rmp.pair_chunk_mask is not None
    # Zero exclusions were passed, so bit 4 must be 0 everywhere
    assert np.all((np.asarray(rmp.pair_chunk_mask) & _CHUNK_MASK_HAS_EXCL) == 0)

    e_clean, f_clean = pallas_nonbonded_tile_pairs_ragged(
        rmp.positions_sorted,
        q_s,
        sig_s,
        eps_s,
        rmp.atom_mask_sorted,
        rmp.tile_pairs,
        rmp.excl_full_mask,
        rmp.excl_14_mask,
        pair_queue=rmp.pair_queue,
        pair_chunk_mask=rmp.pair_chunk_mask,
        box=jnp.asarray(data["boxes_np"]),
        cutoff=8.5,
        pme_alpha=0.34,
        return_forces=True,
        interpret=True,
    )
    # Pass all-ones poison exclusion masks while bit 4 remains 0:
    # if the exclusion-free fast path is taken, poison bits are never loaded!
    poison_ef = jnp.full_like(rmp.excl_full_mask, jnp.int32(-1))
    e_poison, f_poison = pallas_nonbonded_tile_pairs_ragged(
        rmp.positions_sorted,
        q_s,
        sig_s,
        eps_s,
        rmp.atom_mask_sorted,
        rmp.tile_pairs,
        poison_ef,
        poison_ef,
        pair_queue=rmp.pair_queue,
        pair_chunk_mask=rmp.pair_chunk_mask,
        box=jnp.asarray(data["boxes_np"]),
        cutoff=8.5,
        pme_alpha=0.34,
        return_forces=True,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(e_poison), np.asarray(e_clean))
    np.testing.assert_array_equal(np.asarray(f_poison), np.asarray(f_clean))


@pytest.mark.parametrize("splitting", ["ewald", "prolate_p1"])
def test_tp_ragged_custom_vjp_all_params_with_chunk_mask(splitting: str) -> None:
    """Verify @jax.custom_vjp gradients wrt (pos, q, sig, eps) match pure-JAX export reference."""
    data = _make_heterogeneous_batch(seed=509, triclinic=False, n_reals=(16, 36, 52), n_pad=64)
    cutoff = 8.5
    pme_alpha = 0.34 if splitting == "ewald" else 0.0
    rmp = build_ragged_morton_tile_pairs(
        jnp.asarray(data["pos_np"]),
        jnp.asarray(data["mask_np"]),
        jnp.asarray(data["boxes_np"]),
        cutoff=cutoff,
        skin=1.0,
        excl_indices=data["excl_idx"],
        excl_scales_vdw=data["excl_sv"],
        excl_scales_elec=data["excl_se"],
        tp_group=4,
    )
    q_s = rmp.reorder_atom_array(jnp.asarray(data["q_np"]))
    sig_s = rmp.reorder_atom_array(jnp.asarray(data["sig_np"]), pad_value=1.0)
    eps_s = rmp.reorder_atom_array(jnp.asarray(data["eps_np"]))
    boxes_j = jnp.asarray(data["boxes_np"])
    weights = jnp.array([1.0, 0.6, 1.4], dtype=jnp.float32)

    def _loss_pallas(p_in, q_in, s_in, e_in):
        ev = pallas_nonbonded_tile_pairs_ragged(
            p_in,
            q_in,
            s_in,
            e_in,
            rmp.atom_mask_sorted,
            rmp.tile_pairs,
            rmp.excl_full_mask,
            rmp.excl_14_mask,
            pair_queue=rmp.pair_queue,
            pair_chunk_mask=rmp.pair_chunk_mask,
            box=boxes_j,
            cutoff=cutoff,
            pme_alpha=pme_alpha,
            scale_14_vdw=rmp.scale_14_vdw,
            scale_14_elec=rmp.scale_14_elec,
            include_pme_excl_erf=True,
            electrostatic_splitting=splitting,
            interpret=True,
        )
        return jnp.sum(weights * ev)

    grads_pal = jax.grad(_loss_pallas, argnums=(0, 1, 2, 3))(
        rmp.positions_sorted, q_s, sig_s, eps_s
    )
    with export_context():
        grads_ref = jax.grad(_loss_pallas, argnums=(0, 1, 2, 3))(
            rmp.positions_sorted, q_s, sig_s, eps_s
        )
    for idx, (gp, gr) in enumerate(zip(grads_pal, grads_ref, strict=True)):
        assert jnp.all(jnp.isfinite(gp)), f"Non-finite grad[{idx}]"
        np.testing.assert_allclose(np.asarray(gp), np.asarray(gr), rtol=5e-5, atol=5e-4)


@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("triclinic", [False, True])
@pytest.mark.parametrize("grid_dims", [(16, 16, 16), (18, 20, 24)])
def test_spread_gather_ragged_order3_and_order4_parity(
    order: int,
    triclinic: bool,
    grid_dims: tuple[int, int, int],
) -> None:
    """Verify order=3 C2OSpline<3> & order=4 spread/gather parity on pow2 & non-pow2 grids + unwrapped coords."""
    data = _make_heterogeneous_batch(seed=611 + order, triclinic=triclinic, n_reals=(14, 38, 60), n_pad=64)
    # Shift coordinates by negative and multiple-box offsets to stress branchless _wrap_grid_idx!
    pos_shifted = data["pos_np"].copy()
    pos_shifted[0, :14] -= 31.5
    pos_shifted[1, :38] += 67.25
    pos_j = jnp.asarray(pos_shifted, dtype=jnp.float32)
    q_j = jnp.asarray(data["q_np"], dtype=jnp.float32)
    m_j = jnp.asarray(data["mask_np"], dtype=jnp.int32)
    box_j = jnp.asarray(data["boxes_np"], dtype=jnp.float32)
    rq = build_ragged_work_queue(data["n_reals"], tile_size=32, padded_size=data["n_pad"])

    q_rag = spread_charges_pallas_ragged(
        pos_j, q_j, m_j, box_j, grid_dims, queue=rq, order=order, interpret=True
    )
    q_ref = _spread_charges_reference(pos_j, q_j, m_j, box_j, grid_dims=grid_dims, order=order)
    np.testing.assert_allclose(np.asarray(q_rag), np.asarray(q_ref), rtol=1e-5, atol=1e-5)

    rng = np.random.default_rng(909 + order)
    theta = jnp.asarray(rng.standard_normal((3, *grid_dims)), dtype=jnp.float32)
    f_rag, dq_rag = gather_pallas_ragged(
        pos_j,
        q_j,
        m_j,
        box_j,
        theta,
        grid_dims,
        queue=rq,
        order=order,
        compute_dq=True,
        force_scale=-float(COULOMB_CONSTANT),
        pot_scale=float(COULOMB_CONSTANT),
        interpret=True,
    )
    f_ref, dq_ref = _gather_reference(
        pos_j,
        q_j,
        m_j,
        box_j,
        theta,
        grid_dims=grid_dims,
        order=order,
        force_scale=-float(COULOMB_CONSTANT),
        pot_scale=float(COULOMB_CONSTANT),
    )
    np.testing.assert_allclose(np.asarray(f_rag), np.asarray(f_ref), rtol=1e-4, atol=3e-3)
    np.testing.assert_allclose(np.asarray(dq_rag), np.asarray(dq_ref), rtol=1e-4, atol=3e-3)

    f_nodq, dq_zero = gather_pallas_ragged(
        pos_j,
        q_j,
        m_j,
        box_j,
        theta,
        grid_dims,
        queue=rq,
        order=order,
        compute_dq=False,
        force_scale=-float(COULOMB_CONSTANT),
        interpret=True,
    )
    np.testing.assert_allclose(np.asarray(f_nodq), np.asarray(f_rag), rtol=1e-6, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(dq_zero), np.zeros_like(np.asarray(dq_zero)))


@pytest.mark.parametrize("order", [3, 4])
def test_spread_ragged_brick_coalescing_parity(order: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MK-70 8x8x8 register-brick coalescing matches pure-JAX reference for order=3 and order=4."""
    monkeypatch.setenv("PROLIX_PME_FORCE_BRICK", "1")
    rng = np.random.default_rng(717 + order)
    # Replica 0: tightly clustered atoms (span <= 3 grid cells -> triggers brick!)
    # Replica 1: widely scattered atoms (span > 5 -> triggers scatter fallback!)
    B, n_pad = 2, 64
    n_reals = (28, 40)
    pos_np = np.zeros((B, n_pad, 3), dtype=np.float32)
    pos_np[0, :28] = 10.0 + rng.uniform(0.0, 2.0, size=(28, 3)).astype(np.float32)
    pos_np[1, :40] = rng.uniform(0.0, 24.0, size=(40, 3)).astype(np.float32)
    q_np = np.zeros((B, n_pad), dtype=np.float32)
    q_np[0, :28] = rng.uniform(-0.5, 0.5, size=(28,)).astype(np.float32)
    q_np[1, :40] = rng.uniform(-0.5, 0.5, size=(40,)).astype(np.float32)
    m_np = np.zeros((B, n_pad), dtype=np.int32)
    m_np[0, :28] = 1
    m_np[1, :40] = 1
    box_np = np.array([[24.0, 24.0, 24.0], [24.0, 24.0, 24.0]], dtype=np.float32)
    grid_dims = (24, 24, 24)  # non-power-of-2!

    q_brick = spread_charges_pallas_ragged(
        jnp.asarray(pos_np),
        jnp.asarray(q_np),
        jnp.asarray(m_np),
        jnp.asarray(box_np),
        grid_dims,
        n_real_per_replica=n_reals,
        order=order,
        interpret=True,
    )
    q_ref = _spread_charges_reference(
        jnp.asarray(pos_np),
        jnp.asarray(q_np),
        jnp.asarray(m_np),
        jnp.asarray(box_np),
        grid_dims=grid_dims,
        order=order,
    )
    np.testing.assert_allclose(np.asarray(q_brick), np.asarray(q_ref), rtol=1e-5, atol=1e-5)


def test_tiered_spme_order3_energy_forces_and_grads() -> None:
    """Verify multi-tier ragged SPME energy, forces, and custom_vjp grads with order=3."""
    data = _make_heterogeneous_batch(seed=823, triclinic=False, n_reals=(18, 40, 62), n_pad=64)
    pos_j = jnp.asarray(data["pos_np"], dtype=jnp.float32)
    q_j = jnp.asarray(data["q_np"], dtype=jnp.float32)
    m_j = jnp.asarray(data["mask_np"], dtype=jnp.int32)
    box_j = jnp.asarray(data["boxes_np"], dtype=jnp.float32)
    gdims = [(18, 18, 18), (24, 24, 24), (24, 24, 24)]
    alpha = 0.34

    e_t, f_t = spme_energy_and_forces_ragged_tiered(
        pos_j,
        q_j,
        m_j,
        box_j,
        alpha=alpha,
        order=3,
        pme_tier_mode="grouped",
        n_real_per_replica=data["n_reals"],
        grid_dims_per_replica=gdims,
        use_pallas_pme=True,
        interpret=True,
    )
    f_direct = spme_forces_ragged_tiered(
        pos_j,
        q_j,
        m_j,
        box_j,
        alpha=alpha,
        order=3,
        pme_tier_mode="grouped",
        n_real_per_replica=data["n_reals"],
        grid_dims_per_replica=gdims,
        use_pallas_pme=True,
        interpret=True,
    )
    np.testing.assert_allclose(np.asarray(f_direct), np.asarray(f_t), rtol=1e-5, atol=1e-4)

    for b in range(3):
        e_ref_b = spme_reciprocal_energy(
            pos_j[b], q_j[b], m_j[b], box_j[b], gdims[b], alpha, 3, False
        ) + spme_self_energy(q_j[b], m_j[b], alpha)
        np.testing.assert_allclose(float(e_t[b]), float(e_ref_b), rtol=2e-5, atol=2e-4)

    # Gradients wrt positions, charges, box_size
    gp, gq, gb = jax.grad(
        lambda p_in, q_in, b_in: jnp.sum(
            spme_energy_ragged_tiered(
                p_in,
                q_in,
                m_j,
                b_in,
                alpha=alpha,
                order=3,
                pme_tier_mode="grouped",
                n_real_per_replica=data["n_reals"],
                grid_dims_per_replica=gdims,
                use_pallas_pme=True,
                interpret=True,
            )
        ),
        argnums=(0, 1, 2),
    )(pos_j, q_j, box_j)
    assert jnp.all(jnp.isfinite(gp))
    assert jnp.all(jnp.isfinite(gq))
    assert jnp.all(jnp.isfinite(gb))
    np.testing.assert_allclose(np.asarray(gp), -np.asarray(f_t), rtol=1e-5, atol=1e-4)


def test_validation_guards_and_compiler_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check invalid order / splitting / cutoff guards and sm_120-safe compiler params."""
    monkeypatch.delenv("PROLIX_PALLAS_NUM_WARPS", raising=False)
    monkeypatch.delenv("PROLIX_PALLAS_NUM_STAGES", raising=False)
    cp = _pme_ragged_compiler_params(128)
    assert cp.num_warps == 4
    assert cp.num_stages == 1

    z_p = jnp.zeros((1, 32, 3), dtype=jnp.float32)
    z_q = jnp.zeros((1, 32), dtype=jnp.float32)
    z_m = jnp.ones((1, 32), dtype=jnp.int32)
    z_b = jnp.array([[20.0, 20.0, 20.0]], dtype=jnp.float32)
    with pytest.raises(NotImplementedError):
        spread_charges_pallas_ragged(z_p, z_q, z_m, z_b, (16, 16, 16), order=5, interpret=True)
    with pytest.raises(NotImplementedError):
        gather_pallas_ragged(
            z_p, z_q, z_m, z_b, jnp.zeros((1, 16, 16, 16), dtype=jnp.float32), (16, 16, 16), order=5, interpret=True
        )
    with pytest.raises(ValueError, match="prolate_p1"):
        pallas_nonbonded_tile_pairs_ragged(
            z_p,
            z_q,
            jnp.ones_like(z_q),
            z_q,
            z_m,
            jnp.zeros((1, 1, 2), dtype=jnp.int32),
            jnp.zeros((1, 1, 32), dtype=jnp.int32),
            jnp.zeros((1, 1, 32), dtype=jnp.int32),
            cutoff=0.0,
            electrostatic_splitting="prolate_p1",
            interpret=True,
        )


def test_stablehlo_export_and_cuda_triton_lowering_guardrails() -> None:
    """Verify portable StableHLO export AND real CUDA Triton lowering for C5 kernels."""
    data = _make_heterogeneous_batch(seed=937, triclinic=False, n_reals=(16, 36, 52), n_pad=64)
    pos_j = jnp.asarray(data["pos_np"], dtype=jnp.float32)
    q_j = jnp.asarray(data["q_np"], dtype=jnp.float32)
    sig_j = jnp.asarray(data["sig_np"], dtype=jnp.float32)
    eps_j = jnp.asarray(data["eps_np"], dtype=jnp.float32)
    m_j = jnp.asarray(data["mask_np"], dtype=jnp.int32)
    box_j = jnp.asarray(data["boxes_np"], dtype=jnp.float32)

    rmp = build_ragged_morton_tile_pairs(
        pos_j,
        m_j,
        box_j,
        cutoff=8.5,
        skin=1.0,
        excl_indices=data["excl_idx"],
        excl_scales_vdw=data["excl_sv"],
        excl_scales_elec=data["excl_se"],
        tp_group=4,
    )
    q_s = rmp.reorder_atom_array(q_j)
    sig_s = rmp.reorder_atom_array(sig_j, pad_value=1.0)
    eps_s = rmp.reorder_atom_array(eps_j)

    # 1. StableHLO export portability (zero triton/pallas/xla.gpu custom_calls)
    with export_context():
        exp_nb_prolate = jax.export.export(
            jax.jit(
                lambda p_, q_: pallas_nonbonded_tile_pairs_ragged(
                    p_,
                    q_,
                    sig_s,
                    eps_s,
                    rmp.atom_mask_sorted,
                    rmp.tile_pairs,
                    rmp.excl_full_mask,
                    rmp.excl_14_mask,
                    pair_queue=rmp.pair_queue,
                    pair_chunk_mask=rmp.pair_chunk_mask,
                    box=box_j,
                    cutoff=8.5,
                    include_pme_excl_erf=True,
                    electrostatic_splitting="prolate_p1",
                    return_forces=True,
                    compute_energy=False,
                )
            )
        )(rmp.positions_sorted, q_s)
        _assert_portable_stablehlo(exp_nb_prolate.mlir_module(), "ragged_prolate_noe_export")

        exp_spme_ord3 = jax.export.export(
            jax.jit(
                lambda p_, q_: jax.value_and_grad(
                    lambda pp: jnp.sum(
                        spme_energy_ragged_tiered(
                            pp,
                            q_,
                            m_j,
                            box_j,
                            alpha=0.34,
                            order=3,
                            pme_tier_mode="grouped",
                            n_real_per_replica=data["n_reals"],
                            grid_dims_per_replica=[(18, 18, 18), (24, 24, 24), (24, 24, 24)],
                            use_pallas_pme=True,
                        )
                    )
                )(p_)
            )
        )(pos_j, q_j)
        _assert_portable_stablehlo(exp_spme_ord3.mlir_module(), "ragged_spme_ord3_export")

    # 2. Real CUDA Triton lowering (interpret=False, lowering_platforms=("cuda",))
    #    catches any Triton compilation/type bugs (like unary - on jnp.asarray or non-pow2 shapes)
    box6_ortho = jnp.concatenate([box_j, jnp.zeros_like(box_j)], axis=-1)
    pq = build_ragged_tile_pair_queue(rmp.num_valid_pairs, padded_pairs=rmp.max_pairs, tp_group=4)
    cuda_nb_prolate = (
        jax.jit(
            lambda p_, q_, s_, e_: _pallas_nonbonded_tile_pairs_ragged_core(
                p_,
                q_,
                s_,
                e_,
                rmp.atom_mask_sorted,
                rmp.tile_pairs,
                rmp.excl_full_mask,
                rmp.excl_14_mask,
                box6_ortho,
                jnp.ones((1,), dtype=jnp.float32),
                rmp.scale_14_vdw,
                rmp.scale_14_elec,
                pq,
                has_box=True,
                cutoff=8.5,
                pme_alpha=0.0,
                coulomb_constant=COULOMB_CONSTANT,
                lj_switch_width=0.0,
                softcore_alpha=0.5,
                softcore_exponent=2,
                include_pme_excl_erf=True,
                compute_grad_q=False,
                interpret=False,
                deterministic_forces=False,
                is_triclinic=False,
                pair_chunk_mask=rmp.pair_chunk_mask,
                compute_energy=False,
                electrostatic_splitting="prolate_p1",
            )
        )
        .trace(rmp.positions_sorted, q_s, sig_s, eps_s)
        .lower(lowering_platforms=("cuda",))
        .as_text()
    )
    assert "__gpu$xla.gpu.triton" in cuda_nb_prolate
    assert "pallas_nonbonded_tile_pairs_ragged_1d_nogq_noe" in cuda_nb_prolate

    cuda_nb_tri = (
        jax.jit(
            lambda p_, q_, s_, e_: _pallas_nonbonded_tile_pairs_ragged_core(
                p_,
                q_,
                s_,
                e_,
                rmp.atom_mask_sorted,
                rmp.tile_pairs,
                rmp.excl_full_mask,
                rmp.excl_14_mask,
                box6_ortho,
                jnp.ones((1,), dtype=jnp.float32),
                rmp.scale_14_vdw,
                rmp.scale_14_elec,
                pq,
                has_box=True,
                cutoff=8.5,
                pme_alpha=0.34,
                coulomb_constant=COULOMB_CONSTANT,
                lj_switch_width=0.0,
                softcore_alpha=0.5,
                softcore_exponent=2,
                include_pme_excl_erf=True,
                compute_grad_q=True,
                interpret=False,
                deterministic_forces=True,
                is_triclinic=True,
                pair_chunk_mask=rmp.pair_chunk_mask,
                compute_energy=True,
                electrostatic_splitting="ewald",
            )
        )
        .trace(rmp.positions_sorted, q_s, sig_s, eps_s)
        .lower(lowering_platforms=("cuda",))
        .as_text()
    )
    assert "__gpu$xla.gpu.triton" in cuda_nb_tri
    assert "pallas_nonbonded_tile_pairs_ragged_1d_det" in cuda_nb_tri

    rq = build_ragged_work_queue(data["n_reals"], tile_size=32, padded_size=data["n_pad"])
    theta_3d = jnp.zeros((3, 18, 20, 24), dtype=jnp.float32)
    for ord_v, sp_name, ga_name in (
        (3, "pme_charge_spread_ragged_1d_3pt", "pme_bwd_gather_ragged_1d_3pt"),
        (4, "pme_charge_spread_ragged_1d", "pme_bwd_gather_ragged_1d"),
    ):
        # Ensure brick env is default (enabled on GPU)
        prev_dis = os.environ.pop("PROLIX_PME_DISABLE_BRICK", None)
        try:
            cuda_sp = (
                jax.jit(
                    lambda p_, q_, o=ord_v: spread_charges_pallas_ragged(
                        p_, q_, m_j, box_j, (18, 20, 24), queue=rq, order=o, interpret=False
                    )
                )
                .trace(pos_j, q_j)
                .lower(lowering_platforms=("cuda",))
                .as_text()
            )
            assert "__gpu$xla.gpu.triton" in cuda_sp
            assert sp_name in cuda_sp

            cuda_ga = (
                jax.jit(
                    lambda p_, q_, th_, o=ord_v: gather_pallas_ragged(
                        p_, q_, m_j, box_j, th_, (18, 20, 24), queue=rq, order=o, interpret=False
                    )
                )
                .trace(pos_j, q_j, theta_3d)
                .lower(lowering_platforms=("cuda",))
                .as_text()
            )
            assert "__gpu$xla.gpu.triton" in cuda_ga
            assert ga_name in cuda_ga
        finally:
            if prev_dis is not None:
                os.environ["PROLIX_PME_DISABLE_BRICK"] = prev_dis
