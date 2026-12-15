"""Unit tests for R3 Morton tile-pair optimizations:
(a) Fixed-quarter 4-bit ``pair_chunk_mask`` matches explicit ``0xF`` mask to exact 0 diff
    across displaced atoms up to ``0.5 * skin`` (orthorhombic & triclinic, PME & direct,
    Lorentz-Berthelot & geometric, unit-lambda & softcore).
(b) ``jax.grad`` wrt ``(pos, q, sig, eps)`` matches float64 finite differences to ``< 1e-5``.
(c) ``prolix.export.export_context()`` lowers with zero forbidden ``custom_call`` targets.
"""

from __future__ import annotations

import math
import re

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.constants import COULOMB_CONSTANT
from prolix.export import export_context
from prolix.physics.pallas_tile_pairs import (
    MortonTilePairState,
    _compute_fixed_quarter_aabbs,
    _pallas_bonded_and_tile_pairs_soa,
    pallas_build_morton_tile_pairs_gpu,
    pallas_morton_tile_pairs_energy,
    pallas_morton_tile_pairs_forces,
    precompute_dedup_excl_edges,
    prepare_fused_bonded_buffers,
)

pytestmark = pytest.mark.fast

FORBIDDEN_STABLEHLO_SUBSTRINGS = (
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


def _make_nonbonded_system(
    *,
    n_atoms: int = 90,
    box_len: float = 34.0,
    triclinic: bool = False,
    seed: int = 3103,
):
    """Build a multi-tile well-separated atomic system with 1-2/1-3 exclusions and 1-4 pairs."""
    rng = np.random.default_rng(seed)
    # Place atoms on a jittered 3D grid so pairwise distances are >= 2.6 A
    n_grid = math.ceil(n_atoms ** (1.0 / 3.0))
    spacing = (box_len * 0.72) / max(n_grid, 1)
    pts = []
    for ix in range(n_grid):
        for iy in range(n_grid):
            for iz in range(n_grid):
                if len(pts) < n_atoms:
                    pts.append(
                        [
                            2.0 + ix * spacing + rng.uniform(-0.25, 0.25),
                            2.0 + iy * spacing + rng.uniform(-0.25, 0.25),
                            2.0 + iz * spacing + rng.uniform(-0.25, 0.25),
                        ]
                    )
    pos = np.asarray(pts, dtype=np.float64)

    if triclinic:
        box = np.array(
            [
                [box_len, 0.0, 0.0],
                [5.5, box_len * 0.96, 0.0],
                [-4.2, 4.8, box_len * 0.92],
            ],
            dtype=np.float64,
        )
    else:
        box = np.array([box_len, box_len, box_len], dtype=np.float64)

    # Net-neutral charges, positive sigmas & epsilons (with a few zero-eps atoms)
    q = rng.uniform(-0.5, 0.5, size=n_atoms)
    q = q - np.mean(q)
    sig = rng.uniform(2.6, 3.6, size=n_atoms)
    eps = rng.uniform(0.05, 0.25, size=n_atoms)
    eps[::11] = 0.0
    mask = np.ones(n_atoms, dtype=bool)

    # Synthetic exclusions (1-2/1-3 full, 1-4 scaled)
    excl_idx = np.full((n_atoms, 4), -1, dtype=np.int32)
    excl_vdw = np.zeros((n_atoms, 4), dtype=np.float32)
    excl_elec = np.zeros((n_atoms, 4), dtype=np.float32)
    for i in range(0, n_atoms - 3, 4):
        # 0-1, 1-2 full; 0-3 1-4
        excl_idx[i, 0] = i + 1
        excl_idx[i + 1, 0] = i
        excl_idx[i + 1, 1] = i + 2
        excl_idx[i + 2, 0] = i + 1
        excl_idx[i, 1] = i + 3
        excl_vdw[i, 1] = 0.5
        excl_elec[i, 1] = 1.0 / 1.2
        excl_idx[i + 3, 0] = i
        excl_vdw[i + 3, 0] = 0.5
        excl_elec[i + 3, 0] = 1.0 / 1.2

    dedup = precompute_dedup_excl_edges(excl_idx, excl_vdw, excl_elec, n_atoms)
    return pos, q, sig, eps, mask, box, dedup


def _displace_within_half_skin(
    pos: np.ndarray, skin: float, *, seed: int = 99
) -> np.ndarray:
    """Displace every atom by a random vector of norm <= 0.49 * skin."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=pos.shape)
    norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs = dirs / np.maximum(norms, 1e-12)
    radii = rng.uniform(0.0, 0.49 * skin, size=(pos.shape[0], 1))
    return pos + dirs * radii


def test_fixed_quarter_aabbs_shapes_and_bounds():
    """Verify _compute_fixed_quarter_aabbs produces exact (B, nb, 4, 3) / (B, nb, 4) shapes."""
    pos, q, sig, eps, mask, box, dedup = _make_nonbonded_system(n_atoms=70, box_len=32.0)
    n_act = pos.shape[0]
    n_act_blocks = (n_act + 31) // 32  # 3 blocks -> 96 padded
    tp = pallas_build_morton_tile_pairs_gpu(
        jnp.asarray(pos, dtype=jnp.float32),
        jnp.asarray(q, dtype=jnp.float32),
        jnp.asarray(sig, dtype=jnp.float32),
        jnp.asarray(eps, dtype=jnp.float32),
        jnp.asarray(mask, dtype=jnp.bool_),
        jnp.asarray(box, dtype=jnp.float32),
        dedup,
        n_act=n_act,
        max_pairs=64,
        cutoff=8.0,
        skin=2.0,
    )
    pos_pad = np.pad(pos, ((0, n_act_blocks * 32 - n_act), (0, 0)))
    pos_m = jnp.take_along_axis(
        jnp.asarray(pos_pad[None, ...], dtype=jnp.float32),
        tp.perm[:, :, None],
        axis=1,
    )
    qc, qh, qhas = _compute_fixed_quarter_aabbs(
        pos_m, tp.mask_m, jnp.asarray(box[None, :], dtype=jnp.float32), n_act_blocks
    )
    assert qc.shape == (1, n_act_blocks, 4, 3)
    assert qh.shape == (1, n_act_blocks, 4, 3)
    assert qhas.shape == (1, n_act_blocks, 4)
    # 70 active atoms in 96 padded slots -> last quarter (slots 88..95) is completely empty
    assert int(qhas[0, n_act_blocks - 1, 3]) == 0
    assert tp.pair_chunk_mask is not None
    assert tp.pair_chunk_mask.shape == (1, 64)
    assert tp.pair_chunk_mask.dtype == jnp.int32


@pytest.mark.slow
@pytest.mark.parametrize("triclinic", [False, True])
@pytest.mark.parametrize(
    "pme_alpha,include_excl,comb_rule,soft_core_lambda",
    [
        (0.35, True, "lorentz_berthelot", 1.0),
        (0.0, False, "lorentz_berthelot", 1.0),
        (0.35, True, "geometric", 1.0),
        (0.35, True, "lorentz_berthelot", 0.7),
    ],
)
def test_pair_chunk_mask_exact_zero_diff_under_displacement(
    triclinic: bool,
    pme_alpha: float,
    include_excl: bool,
    comb_rule: str,
    soft_core_lambda: float,
):
    """(a) pair_chunk_mask matches explicit 0xF mask to exact 0 diff up to 0.5*skin."""
    cutoff = 7.0
    skin = 2.0
    pos, q, sig, eps, mask, box, dedup = _make_nonbonded_system(
        n_atoms=80, box_len=40.0, triclinic=triclinic, seed=2026
    )
    n_act = pos.shape[0]
    max_pairs = 32

    tp = pallas_build_morton_tile_pairs_gpu(
        jnp.asarray(pos, dtype=jnp.float32),
        jnp.asarray(q, dtype=jnp.float32),
        jnp.asarray(sig, dtype=jnp.float32),
        jnp.asarray(eps, dtype=jnp.float32),
        jnp.asarray(mask, dtype=jnp.bool_),
        jnp.asarray(box, dtype=jnp.float32),
        dedup,
        n_act=n_act,
        max_pairs=max_pairs,
        cutoff=cutoff,
        skin=skin,
        is_triclinic=triclinic,
    )
    assert tp.pair_chunk_mask is not None
    nv = int(tp.n_valid_pairs[0])
    assert nv > 0
    cm_valid = np.asarray(tp.pair_chunk_mask[0, :nv]) & 0xF
    # Verify chunk mask actually prunes at least one quarter chunk on this 3-tile system
    assert np.any(cm_valid < 0xF), f"Expected some chunks to be pruned, got {cm_valid}"
    # Verify some non-zero chunks also have partial bits (1..14), not just empty last-tile quarters
    assert np.any((cm_valid > 0) & (cm_valid < 0xF)), f"Expected partial chunk bits, got {cm_valid}"

    tp_all_f = MortonTilePairState(
        tp.perm,
        tp.inv_perm,
        tp.q_m,
        tp.sig_m,
        tp.eps_m,
        tp.mask_m,
        tp.pair_ti,
        tp.pair_tj,
        tp.excl_full_bits,
        tp.excl_14_bits,
        tp.n_valid_pairs,
        tp.ref_positions,
        n_act=tp.n_act,
        n_act_blocks=tp.n_act_blocks,
        max_pairs=tp.max_pairs,
        pair_chunk_mask=jnp.full_like(tp.pair_chunk_mask, 0x1F),
    )
    tp_none = MortonTilePairState(
        tp.perm,
        tp.inv_perm,
        tp.q_m,
        tp.sig_m,
        tp.eps_m,
        tp.mask_m,
        tp.pair_ti,
        tp.pair_tj,
        tp.excl_full_bits,
        tp.excl_14_bits,
        tp.n_valid_pairs,
        tp.ref_positions,
        n_act=tp.n_act,
        n_act_blocks=tp.n_act_blocks,
        max_pairs=tp.max_pairs,
        pair_chunk_mask=None,
    )

    pos_disp = _displace_within_half_skin(pos, skin, seed=777)
    pos_j = jnp.asarray(pos_disp, dtype=jnp.float32)
    q_j = jnp.asarray(q, dtype=jnp.float32)
    sig_j = jnp.asarray(sig, dtype=jnp.float32)
    eps_j = jnp.asarray(eps, dtype=jnp.float32)
    box_j = jnp.asarray(box, dtype=jnp.float32)
    mask_j = jnp.asarray(mask, dtype=jnp.bool_)

    kw = dict(
        atom_mask=mask_j,
        dedup_excl=dedup,
        n_act=n_act,
        pme_alpha=pme_alpha,
        cutoff=cutoff,
        skin=skin,
        soft_core_lambda=soft_core_lambda,
        include_pme_excl_erf=include_excl,
        lj_combining_rule=comb_rule,
        is_triclinic=triclinic,
        return_energy=True,
    )
    e_masked, f_masked = pallas_morton_tile_pairs_forces(
        pos_j, q_j, sig_j, eps_j, box_j, tile_state=tp, **kw
    )
    e_all_f, f_all_f = pallas_morton_tile_pairs_forces(
        pos_j, q_j, sig_j, eps_j, box_j, tile_state=tp_all_f, **kw
    )
    e_none, f_none = pallas_morton_tile_pairs_forces(
        pos_j, q_j, sig_j, eps_j, box_j, tile_state=tp_none, **kw
    )

    assert np.array_equal(np.asarray(e_masked), np.asarray(e_all_f))
    assert np.array_equal(np.asarray(f_masked), np.asarray(f_all_f))
    assert np.array_equal(np.asarray(e_masked), np.asarray(e_none))
    assert np.array_equal(np.asarray(f_masked), np.asarray(f_none))


def test_soa_direct_precompute_and_hoisted_masks_match_separate_and_fused():
    """Verify sep_b=True and sep_b=False match exactly with chunk mask and hoisted loads."""
    pos, q, sig, eps, mask, box, dedup = _make_nonbonded_system(n_atoms=64, box_len=30.0, seed=55)
    n_act = pos.shape[0]
    tp = pallas_build_morton_tile_pairs_gpu(
        jnp.asarray(pos, dtype=jnp.float32),
        jnp.asarray(q, dtype=jnp.float32),
        jnp.asarray(sig, dtype=jnp.float32),
        jnp.asarray(eps, dtype=jnp.float32),
        jnp.asarray(mask, dtype=jnp.bool_),
        jnp.asarray(box, dtype=jnp.float32),
        dedup,
        n_act=n_act,
        max_pairs=16,
        cutoff=8.0,
        skin=2.0,
    )
    n_act_pad = tp.n_act_blocks * 32
    pos_m = jnp.take_along_axis(jnp.asarray(pos[None, ...], dtype=jnp.float32), tp.perm[:, :, None], axis=1)
    bonded = prepare_fused_bonded_buffers(1)
    args = (
        1,
        pos_m[0, :, 0],
        pos_m[0, :, 1],
        pos_m[0, :, 2],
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
        jnp.asarray(box, dtype=jnp.float32),
        jnp.ones((1,), dtype=jnp.float32),
        bonded,
    )
    common_kw = dict(
        n_act=n_act,
        n_act_blocks=tp.n_act_blocks,
        max_pairs=tp.max_pairs,
        pme_alpha=0.35,
        cutoff=8.0,
        include_pme_excl_erf=True,
        compute_energy=True,
        is_unit_lam=True,
    )
    e_sep, fx_sep, fy_sep, fz_sep = _pallas_bonded_and_tile_pairs_soa(
        *args, separate_bonded_kernel=True, pair_chunk_mask=tp.pair_chunk_mask, **common_kw
    )
    e_fus, fx_fus, fy_fus, fz_fus = _pallas_bonded_and_tile_pairs_soa(
        *args, separate_bonded_kernel=False, pair_chunk_mask=tp.pair_chunk_mask, **common_kw
    )
    e_0xf, fx_0xf, fy_0xf, fz_0xf = _pallas_bonded_and_tile_pairs_soa(
        *args, separate_bonded_kernel=True, pair_chunk_mask=None, **common_kw
    )
    assert np.array_equal(np.asarray(e_sep), np.asarray(e_fus))
    assert np.array_equal(np.asarray(fx_sep), np.asarray(fx_fus))
    assert np.array_equal(np.asarray(fy_sep), np.asarray(fy_fus))
    assert np.array_equal(np.asarray(fz_sep), np.asarray(fz_fus))
    np.testing.assert_allclose(np.asarray(e_sep), np.asarray(e_0xf), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(fx_sep), np.asarray(fx_0xf), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(fy_sep), np.asarray(fy_0xf), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(fz_sep), np.asarray(fz_0xf), rtol=1e-6, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("triclinic", [False, True])
@pytest.mark.parametrize("comb_rule", ["lorentz_berthelot", "geometric"])
def test_grad_wrt_pos_q_sig_eps_matches_finite_difference(
    triclinic: bool, comb_rule: str
):
    """(b) jax.grad wrt (pos, q, sig, eps) matches float64 finite differences to < 1e-5."""
    with jax.enable_x64(True):
        _run_grad_fd_check(triclinic=triclinic, comb_rule=comb_rule)


def _run_grad_fd_check(*, triclinic: bool, comb_rule: str):
    pos, q, sig, eps, mask, box, dedup = _make_nonbonded_system(
        n_atoms=40, box_len=28.0, triclinic=triclinic, seed=4242
    )
    eps = np.where(eps > 0.0, eps, 0.1)  # ensure smooth nonzero eps for FD test
    cutoff = 8.0
    skin = 2.0

    tp = pallas_build_morton_tile_pairs_gpu(
        jnp.asarray(pos, dtype=jnp.float32),
        jnp.asarray(q, dtype=jnp.float32),
        jnp.asarray(sig, dtype=jnp.float32),
        jnp.asarray(eps, dtype=jnp.float32),
        jnp.asarray(mask, dtype=jnp.bool_),
        jnp.asarray(box, dtype=jnp.float32),
        dedup,
        n_act=40,
        max_pairs=16,
        cutoff=cutoff,
        skin=skin,
        is_triclinic=triclinic,
    )

    pos_f64 = jnp.asarray(pos, dtype=jnp.float64)
    q_f64 = jnp.asarray(q, dtype=jnp.float64)
    sig_f64 = jnp.asarray(sig, dtype=jnp.float64)
    eps_f64 = jnp.asarray(eps, dtype=jnp.float64)
    box_f64 = jnp.asarray(box, dtype=jnp.float64)
    mask_j = jnp.asarray(mask, dtype=jnp.bool_)

    def _energy_fn(p_in, q_in, s_in, e_in):
        return pallas_morton_tile_pairs_energy(
            p_in,
            q_in,
            s_in,
            e_in,
            box_f64,
            atom_mask=mask_j,
            tile_state=tp,
            dedup_excl=dedup,
            n_act=40,
            pme_alpha=0.35,
            cutoff=cutoff,
            skin=skin,
            coulomb_constant=COULOMB_CONSTANT,
            soft_core_lambda=0.85,
            include_pme_excl_erf=True,
            lj_combining_rule=comb_rule,
            is_triclinic=triclinic,
        )

    g_pos, g_q, g_sig, g_eps = jax.grad(_energy_fn, argnums=(0, 1, 2, 3))(
        pos_f64, q_f64, sig_f64, eps_f64
    )

    # Central finite differences in float64 on a subset of atoms across both tiles
    h = 1e-6
    atom_ids = (0, 15, 35)

    for a in atom_ids:
        for d in range(3):
            dp = np.zeros_like(pos)
            dp[a, d] = h
            ep = float(_energy_fn(jnp.asarray(pos + dp), q_f64, sig_f64, eps_f64))
            em = float(_energy_fn(jnp.asarray(pos - dp), q_f64, sig_f64, eps_f64))
            fd = (ep - em) / (2.0 * h)
            assert abs(float(g_pos[a, d]) - fd) < 1e-5

        dq = np.zeros_like(q)
        dq[a] = h
        fd_q = (
            float(_energy_fn(pos_f64, jnp.asarray(q + dq), sig_f64, eps_f64))
            - float(_energy_fn(pos_f64, jnp.asarray(q - dq), sig_f64, eps_f64))
        ) / (2.0 * h)
        assert abs(float(g_q[a]) - fd_q) < 1e-5

        ds = np.zeros_like(sig)
        ds[a] = h
        fd_s = (
            float(_energy_fn(pos_f64, q_f64, jnp.asarray(sig + ds), eps_f64))
            - float(_energy_fn(pos_f64, q_f64, jnp.asarray(sig - ds), eps_f64))
        ) / (2.0 * h)
        assert abs(float(g_sig[a]) - fd_s) < 1e-5

        de = np.zeros_like(eps)
        de[a] = h
        fd_e = (
            float(_energy_fn(pos_f64, q_f64, sig_f64, jnp.asarray(eps + de)))
            - float(_energy_fn(pos_f64, q_f64, sig_f64, jnp.asarray(eps - de)))
        ) / (2.0 * h)
        assert abs(float(g_eps[a]) - fd_e) < 1e-5


def test_export_context_zero_forbidden_custom_calls():
    """(c) prolix.export.export_context() lowers R3 path with zero forbidden custom_calls."""
    pos, q, sig, eps, mask, box, dedup = _make_nonbonded_system(n_atoms=48, box_len=30.0, seed=108)
    pos_j = jnp.asarray(pos, dtype=jnp.float32)
    q_j = jnp.asarray(q, dtype=jnp.float32)
    sig_j = jnp.asarray(sig, dtype=jnp.float32)
    eps_j = jnp.asarray(eps, dtype=jnp.float32)
    mask_j = jnp.asarray(mask, dtype=jnp.bool_)
    box_j = jnp.asarray(box, dtype=jnp.float32)

    def _export_fn(p_in, q_in, s_in, e_in, b_in):
        tp = pallas_build_morton_tile_pairs_gpu(
            jax.lax.stop_gradient(p_in),
            jax.lax.stop_gradient(q_in),
            jax.lax.stop_gradient(s_in),
            jax.lax.stop_gradient(e_in),
            mask_j,
            jax.lax.stop_gradient(b_in),
            dedup,
            n_act=48,
            max_pairs=16,
            cutoff=8.0,
            skin=2.0,
        )

        def _e_only(p_, q_, s_, e_):
            return pallas_morton_tile_pairs_energy(
                p_,
                q_,
                s_,
                e_,
                b_in,
                atom_mask=mask_j,
                tile_state=tp,
                dedup_excl=dedup,
                n_act=48,
                pme_alpha=0.35,
                cutoff=8.0,
                skin=2.0,
                include_pme_excl_erf=True,
            )

        val, grads = jax.value_and_grad(_e_only, argnums=(0, 1, 2, 3))(p_in, q_in, s_in, e_in)
        forces = pallas_morton_tile_pairs_forces(
            p_in,
            q_in,
            s_in,
            e_in,
            b_in,
            atom_mask=mask_j,
            tile_state=tp,
            dedup_excl=dedup,
            n_act=48,
            pme_alpha=0.35,
            cutoff=8.0,
            skin=2.0,
            include_pme_excl_erf=True,
        )
        return val, grads[0], grads[1], grads[2], grads[3], forces

    with export_context():
        exp = jax.export.export(jax.jit(_export_fn))(pos_j, q_j, sig_j, eps_j, box_j)
        mlir_text = str(exp.mlir_module())

    targets = _CUSTOM_CALL_RE.findall(mlir_text) + _TARGET_NAME_RE.findall(mlir_text)
    forbidden_hits = [
        t for t in targets if any(sub in t.lower() for sub in FORBIDDEN_STABLEHLO_SUBSTRINGS)
    ]
    assert not forbidden_hits, f"Forbidden StableHLO custom_call targets found: {forbidden_hits}"
