"""Focused unit tests for Track C2 (Pallas direct nonbonded) and Track C4 (GPU rebuild/stamping)."""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.constants import COULOMB_CONSTANT
from prolix.export import export_context
from prolix.ffi.nonbonded import CHUNK_MASK_HAS_EXCL, CHUNK_MASK_HAS_LJ, CHUNK_MASK_QUARTER_BITS
from prolix.physics.pallas_tile_pairs import (
    _compute_fixed_quarter_aabbs,
    _compute_tile_aabbs,
    _discover_pairs_gpu,
    _pallas_bonded_and_tile_pairs_soa,
    _stamp_excl_bitmasks_gpu,
    _stamp_excl_bitmasks_jax,
    pallas_bonded_and_tile_pairs_fused,
    pallas_build_morton_tile_pairs_gpu,
    precompute_dedup_excl_edges,
    prepare_fused_bonded_buffers,
)

pytestmark = pytest.mark.fast

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CUSTOM_CALL_RE = re.compile(r"stablehlo\.custom_call\s+@([\w.$\-]+)")
_TARGET_NAME_RE = re.compile(r'call_target_name\s*=\s*"([^"]+)"')
_FORBIDDEN_SUBSTRINGS = (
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


def _make_system(
    *,
    n_atoms: int = 96,
    box_len: float = 34.0,
    triclinic: bool = False,
    seed: int = 4242,
    zero_lj_frac: bool = True,
    add_unwrapped: bool = False,
    excl_mode: str = "both",
):
    rng = np.random.default_rng(seed)
    n_grid = math.ceil(n_atoms ** (1.0 / 3.0))
    spacing = (box_len * 0.78) / max(n_grid, 1)
    pts = []
    for ix in range(n_grid):
        for iy in range(n_grid):
            for iz in range(n_grid):
                if len(pts) < n_atoms:
                    pts.append(
                        [
                            0.5 + ix * spacing + rng.uniform(-0.2, 0.2),
                            0.5 + iy * spacing + rng.uniform(-0.2, 0.2),
                            0.5 + iz * spacing + rng.uniform(-0.2, 0.2),
                        ]
                    )
    pos = np.asarray(pts, dtype=np.float32)
    if add_unwrapped and not triclinic:
        pos[::5, 0] += box_len
        pos[::7, 1] -= 2.0 * box_len

    if triclinic:
        box = np.array(
            [
                [box_len, 0.0, 0.0],
                [4.2, box_len * 0.96, 0.0],
                [-3.5, 3.8, box_len * 0.93],
            ],
            dtype=np.float32,
        )
    else:
        box = np.array([box_len, box_len * 1.04, box_len * 0.96], dtype=np.float32)

    q = rng.uniform(-0.6, 0.6, size=n_atoms).astype(np.float32)
    q -= np.mean(q)
    sig = rng.uniform(2.6, 3.5, size=n_atoms).astype(np.float32)
    eps = rng.uniform(0.05, 0.22, size=n_atoms).astype(np.float32)
    if zero_lj_frac:
        # 2/3 zero-eps water-H-like atoms to exercise C2 has_lj skip.
        eps[1::3] = 0.0
        eps[2::3] = 0.0
    mask = np.ones((n_atoms,), dtype=np.bool_)

    excl_idx = np.full((n_atoms, 4), -1, dtype=np.int32)
    excl_vdw = np.zeros((n_atoms, 4), dtype=np.float32)
    excl_elec = np.zeros((n_atoms, 4), dtype=np.float32)
    # Put exclusions only on the first 1/3 of atoms so we have BOTH excl-bearing and excl-free pairs.
    limit = n_atoms // 3
    for i in range(0, limit - 3, 4):
        if excl_mode in ("both", "full_only"):
            excl_idx[i, 0] = i + 1
            excl_idx[i + 1, 0] = i
            excl_idx[i + 1, 1] = i + 2
            excl_idx[i + 2, 0] = i + 1
        if excl_mode in ("both", "e14_only"):
            excl_idx[i, 1] = i + 3
            excl_vdw[i, 1] = 0.5
            excl_elec[i, 1] = 1.0 / 1.2
            excl_idx[i + 3, 0] = i
            excl_vdw[i + 3, 0] = 0.5
            excl_elec[i + 3, 0] = 1.0 / 1.2

    dedup = precompute_dedup_excl_edges(excl_idx, excl_vdw, excl_elec, n_atoms)
    return (
        jnp.asarray(pos),
        jnp.asarray(q),
        jnp.asarray(sig),
        jnp.asarray(eps),
        jnp.asarray(mask),
        jnp.asarray(box),
        dedup,
    )


@pytest.mark.parametrize("triclinic", [False, True])
@pytest.mark.parametrize("excl_mode", ["both", "full_only", "e14_only", "none"])
def test_c4_fused_discover_cmask_and_bsearch_stamp_exact_parity(
    triclinic: bool, excl_mode: str
):
    """C4: fused discover cmask + single-launch binary-search stamp matches pure-JAX bit-for-bit."""
    n_atoms = 84
    pos, q, sig, eps, mask, box, dedup = _make_system(
        n_atoms=n_atoms, box_len=32.0, triclinic=triclinic, seed=901, excl_mode=excl_mode
    )
    nb = (n_atoms + 31) // 32
    max_pairs = nb * nb + 4
    r_eff = 9.0

    # Reference pure-JAX path (n_act_blocks < 64, interpret=True).
    tp_ref = pallas_build_morton_tile_pairs_gpu(
        pos, q, sig, eps, mask, box, dedup,
        n_act=n_atoms, max_pairs=max_pairs, cutoff=7.0, skin=2.0,
        is_triclinic=triclinic, interpret=True,
    )
    assert tp_ref.pair_chunk_mask is not None

    n_pad = nb * 32
    pos_pad = jnp.pad(pos[None, ...], ((0, 0), (0, n_pad - n_atoms), (0, 0)))
    pos_m = jnp.take_along_axis(pos_pad, tp_ref.perm[:, :, None], axis=1)
    safe_box = box[None, ...]
    center, half_ext, has_tile, sub_c, sub_h, sub_has = _compute_tile_aabbs(
        pos_m, tp_ref.mask_m, safe_box, nb, is_triclinic=triclinic
    )
    qc, qh, qhas = _compute_fixed_quarter_aabbs(
        pos_m, tp_ref.mask_m, safe_box, nb, is_triclinic=triclinic
    )

    # Backward-compatible 5-tuple when q_center is omitted.
    disc5 = _discover_pairs_gpu(
        1, nb, max_pairs, center, half_ext, has_tile, sub_c, sub_h, sub_has,
        safe_box, r_eff, 30.0, is_triclinic=triclinic, interpret=True,
    )
    assert len(disc5) == 5

    # Fused 6-tuple with quarter-tile cmask (bits 0..3).
    disc6 = _discover_pairs_gpu(
        1, nb, max_pairs, center, half_ext, has_tile, sub_c, sub_h, sub_has,
        safe_box, r_eff, 30.0, is_triclinic=triclinic, interpret=True,
        q_center=qc, q_half_ext=qh, q_has=qhas,
    )
    assert len(disc6) == 6
    pti, ptj, rs, rl, nval, cm_q = cast(
        "tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]", disc6
    )

    # Verify per-row sorted pair_tj invariant.
    rs_np = np.asarray(rs[0])
    rl_np = np.asarray(rl[0])
    ptj_np = np.asarray(ptj[0])
    for ti in range(nb):
        if rl_np[ti] > 1:
            row = ptj_np[rs_np[ti] : min(rs_np[ti] + rl_np[ti], max_pairs)]
            assert np.all(row[:-1] < row[1:]), f"Unsorted row {ti}: {row}"

    # Single-launch fused binary-search exclusion stamper + atomic bit-4 cmask OR.
    stamp_res = _stamp_excl_bitmasks_gpu(
        1, nb, max_pairs, n_pad, tp_ref.inv_perm, rs, rl, ptj, dedup,
        pair_chunk_mask=cm_q, interpret=True,
    )
    assert len(stamp_res) == 3
    ef_gpu, e14_gpu, cm_gpu = cast("tuple[jax.Array, jax.Array, jax.Array]", stamp_res)

    ef_jax, e14_jax = _stamp_excl_bitmasks_jax(
        nb, max_pairs, tp_ref.inv_perm, pti, ptj, nval, dedup
    )
    np.testing.assert_array_equal(np.asarray(pti), np.asarray(tp_ref.pair_ti))
    np.testing.assert_array_equal(np.asarray(ptj), np.asarray(tp_ref.pair_tj))
    np.testing.assert_array_equal(np.asarray(nval), np.asarray(tp_ref.n_valid_pairs))
    np.testing.assert_array_equal(np.asarray(ef_gpu), np.asarray(ef_jax))
    np.testing.assert_array_equal(np.asarray(e14_gpu), np.asarray(e14_jax))
    np.testing.assert_array_equal(np.asarray(cm_gpu), np.asarray(tp_ref.pair_chunk_mask))


def test_c4_cell_grid_sorted_rows_and_bsearch_exact():
    """C4: use_cell_grid=True (nb=64) sorts each row's pair_tj so binary-search stamping is exact."""
    nb = 64
    n_atoms = 2020  # 63 full tiles + partial tile (nb=64 -> triggers cell grid)
    rng = np.random.default_rng(2027)
    box_len = 52.0
    pos = jnp.asarray(rng.uniform(0.0, box_len, size=(n_atoms, 3)).astype(np.float32))
    q = jnp.zeros((n_atoms,), dtype=jnp.float32)
    sig = jnp.full((n_atoms,), 3.0, dtype=jnp.float32)
    eps = jnp.full((n_atoms,), 0.1, dtype=jnp.float32)
    mask = jnp.ones((n_atoms,), dtype=jnp.bool_)
    box = jnp.asarray([box_len, box_len, box_len], dtype=jnp.float32)

    # Sparse exclusions spanning multiple tiles.
    excl_idx = np.full((n_atoms, 2), -1, dtype=np.int32)
    excl_vdw = np.zeros((n_atoms, 2), dtype=np.float32)
    excl_elec = np.zeros((n_atoms, 2), dtype=np.float32)
    for i in range(0, 600, 6):
        excl_idx[i, 0] = i + 1
        excl_idx[i + 1, 0] = i
        excl_idx[i, 1] = i + 2
        excl_vdw[i, 1] = 0.5
        excl_elec[i, 1] = 1.0 / 1.2
        excl_idx[i + 2, 0] = i
        excl_vdw[i + 2, 0] = 0.5
        excl_elec[i + 2, 0] = 1.0 / 1.2
    dedup = precompute_dedup_excl_edges(excl_idx, excl_vdw, excl_elec, n_atoms)

    max_pairs = 2500
    tp = pallas_build_morton_tile_pairs_gpu(
        pos, q, sig, eps, mask, box, dedup,
        n_act=n_atoms, max_pairs=max_pairs, cutoff=7.0, skin=1.5,
        host_min_box=box_len, interpret=True,
    )
    assert tp.n_act_blocks == nb
    assert tp.pair_chunk_mask is not None

    n_pad = nb * 32
    pos_pad = jnp.pad(pos[None, ...], ((0, 0), (0, n_pad - n_atoms), (0, 0)))
    pos_m = jnp.take_along_axis(pos_pad, tp.perm[:, :, None], axis=1)
    center, half_ext, has_tile, sub_c, sub_h, sub_has = _compute_tile_aabbs(
        pos_m, tp.mask_m, box[None, :], nb, is_triclinic=False
    )
    qc, qh, qhas = _compute_fixed_quarter_aabbs(
        pos_m, tp.mask_m, box[None, :], nb, is_triclinic=False
    )
    disc6 = _discover_pairs_gpu(
        1, nb, max_pairs, center, half_ext, has_tile, sub_c, sub_h, sub_has,
        box[None, :], 8.5, box_len, is_triclinic=False, interpret=True,
        q_center=qc, q_half_ext=qh, q_has=qhas,
    )
    assert len(disc6) == 6
    pti, ptj, rs, rl, nval, cm_q = cast(
        "tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]", disc6
    )

    # Every row in cell-grid output MUST be strictly ascending in pair_tj.
    rs_np = np.asarray(rs[0])
    rl_np = np.asarray(rl[0])
    ptj_np = np.asarray(ptj[0])
    for ti in range(nb):
        if rl_np[ti] > 1:
            end = min(int(rs_np[ti] + rl_np[ti]), max_pairs)
            row = ptj_np[int(rs_np[ti]) : end]
            assert np.all(row[:-1] < row[1:]), f"Cell-grid row {ti} not sorted: {row}"

    stamp_bsearch = _stamp_excl_bitmasks_gpu(
        1, nb, max_pairs, n_pad, tp.inv_perm, rs, rl, ptj, dedup,
        pair_chunk_mask=cm_q, interpret=True,
    )
    assert len(stamp_bsearch) == 3
    ef_bsearch, e14_bsearch, cm_bsearch = cast(
        "tuple[jax.Array, jax.Array, jax.Array]", stamp_bsearch
    )
    ef_jax, e14_jax = _stamp_excl_bitmasks_jax(
        nb, max_pairs, tp.inv_perm, pti, ptj, nval, dedup
    )
    np.testing.assert_array_equal(np.asarray(ef_bsearch), np.asarray(ef_jax))
    np.testing.assert_array_equal(np.asarray(e14_bsearch), np.asarray(e14_jax))
    np.testing.assert_array_equal(np.asarray(cm_bsearch), np.asarray(tp.pair_chunk_mask))


@pytest.mark.parametrize(
    ("splitting", "pme_alpha", "rf_dielectric", "comb_rule", "small_box"),
    [
        ("ewald", 0.34, None, "lorentz_berthelot", False),
        ("prolate_p1", 0.0, None, "lorentz_berthelot", False),
        ("ewald", 0.34, None, "geometric", True),
        ("ewald", 0.0, 78.3, "lorentz_berthelot", False),
        ("ewald", 0.0, None, "lorentz_berthelot", True),
    ],
)
def test_c2_excl_skip_lj_skip_mic_preshift_and_fused_j_atomics_parity(
    splitting: str,
    pme_alpha: float,
    rf_dielectric: float | None,
    comb_rule: str,
    small_box: bool,
):
    """C2: bit-4 excl skip, has_lj skip, MIC pre-shift/fallback, and 1x j-atomics match reference."""
    box_len = 15.0 if small_box else 34.0
    cutoff = 6.5 if small_box else 9.0
    n_atoms = 90
    pos, q, sig, eps, mask, box, dedup = _make_system(
        n_atoms=n_atoms,
        box_len=box_len,
        triclinic=False,
        seed=515 if small_box else 516,
        zero_lj_frac=True,
        add_unwrapped=True,
    )
    tp = pallas_build_morton_tile_pairs_gpu(
        pos, q, sig, eps, mask, box, dedup,
        n_act=n_atoms, max_pairs=24, cutoff=cutoff, skin=1.5, interpret=True,
    )
    assert tp.pair_chunk_mask is not None
    cm_np = np.asarray(tp.pair_chunk_mask[0, : int(tp.n_valid_pairs[0])])
    # Confirm mixed exclusion-bearing and exclusion-free valid pairs exist.
    assert np.any((cm_np & CHUNK_MASK_HAS_EXCL) != 0)
    assert np.any((cm_np & CHUNK_MASK_HAS_EXCL) == 0)

    n_pad = tp.n_act_blocks * 32
    pos_pad = jnp.pad(pos[None, ...], ((0, 0), (0, n_pad - n_atoms), (0, 0)))
    pos_m = jnp.take_along_axis(pos_pad, tp.perm[:, :, None], axis=1)
    bonded = prepare_fused_bonded_buffers(1)

    common: dict[str, Any] = {
        "n_act": tp.n_act,
        "pme_alpha": pme_alpha,
        "cutoff": cutoff,
        "coulomb_constant": COULOMB_CONSTANT,
        "rf_dielectric": rf_dielectric,
        "include_pme_excl_erf": (splitting == "prolate_p1" or pme_alpha > 0.0),
        "lj_combining_rule": comb_rule,
        "electrostatic_splitting": splitting,
        "return_forces": True,
        "interpret": True,
    }
    e_c2, f_c2 = pallas_bonded_and_tile_pairs_fused(
        pos_m, tp.q_m, tp.sig_m, tp.eps_m, tp.mask_m, tp.inv_perm,
        tp.pair_ti, tp.pair_tj, tp.excl_full_bits, tp.excl_14_bits,
        tp.n_valid_pairs, box, bonded,
        pair_chunk_mask=tp.pair_chunk_mask, deterministic_forces=False, **common,
    )
    # Compare against pair_chunk_mask=None + deterministic_forces=True (always loads excl, per-chunk det atomics).
    e_ref, f_ref = pallas_bonded_and_tile_pairs_fused(
        pos_m, tp.q_m, tp.sig_m, tp.eps_m, tp.mask_m, tp.inv_perm,
        tp.pair_ti, tp.pair_tj, tp.excl_full_bits, tp.excl_14_bits,
        tp.n_valid_pairs, box, bonded,
        pair_chunk_mask=None, deterministic_forces=True, **common,
    )
    np.testing.assert_allclose(np.asarray(e_c2), np.asarray(e_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_c2), np.asarray(f_ref), rtol=1e-5, atol=1e-4)

    # Verify compute_energy=False (force-only path) matches compute_energy=True forces.
    _e_no, fx_no, fy_no, fz_no = _pallas_bonded_and_tile_pairs_soa(
        1,
        pos_m[0, :, 0], pos_m[0, :, 1], pos_m[0, :, 2],
        tp.q_m.reshape(-1), tp.sig_m.reshape(-1), tp.eps_m.reshape(-1),
        tp.mask_m.reshape(-1), tp.inv_perm.reshape(-1),
        tp.pair_ti.reshape(-1), tp.pair_tj.reshape(-1),
        tp.excl_full_bits.reshape(-1), tp.excl_14_bits.reshape(-1),
        tp.n_valid_pairs.reshape(-1), box, jnp.ones((1,), dtype=jnp.float32),
        bonded,
        n_act=tp.n_act, n_act_blocks=tp.n_act_blocks, max_pairs=tp.max_pairs,
        pme_alpha=pme_alpha, cutoff=cutoff, coulomb_constant=COULOMB_CONSTANT,
        rf_dielectric=rf_dielectric,
        include_pme_excl_erf=(splitting == "prolate_p1" or pme_alpha > 0.0),
        lj_combining_rule=comb_rule, electrostatic_splitting=splitting,
        compute_energy=False, pair_chunk_mask=tp.pair_chunk_mask.reshape(-1),
        interpret=True,
    )
    f_no = jnp.stack([fx_no, fy_no, fz_no], axis=-1).reshape(1, n_pad, 3)
    np.testing.assert_allclose(np.asarray(f_no), np.asarray(f_c2), rtol=1e-6, atol=1e-6)


def test_c2_c4_stablehlo_export_and_triton_guardrails():
    """Verify StableHLO export has 0 custom_calls with C2/C4 and zero unary -jnp.asarray traps."""
    n_atoms = 48
    pos, q, sig, eps, mask, box, dedup = _make_system(
        n_atoms=n_atoms, box_len=30.0, seed=818, zero_lj_frac=True
    )
    tp = pallas_build_morton_tile_pairs_gpu(
        pos, q, sig, eps, mask, box, dedup,
        n_act=n_atoms, max_pairs=16, cutoff=9.0, skin=1.5, interpret=True,
    )
    assert tp.pair_chunk_mask is not None
    assert np.all(
        (np.asarray(tp.pair_chunk_mask) & ~(CHUNK_MASK_QUARTER_BITS | CHUNK_MASK_HAS_EXCL | CHUNK_MASK_HAS_LJ)) == 0
    )
    n_pad = tp.n_act_blocks * 32
    pos_pad = jnp.pad(pos[None, ...], ((0, 0), (0, n_pad - n_atoms), (0, 0)))
    pos_m = jnp.take_along_axis(pos_pad, tp.perm[:, :, None], axis=1)
    bonded = prepare_fused_bonded_buffers(1)

    for splitting, alpha in (("ewald", 0.34), ("prolate_p1", 0.0)):

        def _fn(p, _s=splitting, _a=alpha):
            return pallas_bonded_and_tile_pairs_fused(
                p, tp.q_m, tp.sig_m, tp.eps_m, tp.mask_m, tp.inv_perm,
                tp.pair_ti, tp.pair_tj, tp.excl_full_bits, tp.excl_14_bits,
                tp.n_valid_pairs, box, bonded,
                n_act=tp.n_act, pme_alpha=_a, cutoff=9.0, coulomb_constant=COULOMB_CONSTANT,
                include_pme_excl_erf=True, electrostatic_splitting=_s,
                pair_chunk_mask=tp.pair_chunk_mask, return_forces=True,
            )

        with export_context():
            hlo = jax.jit(_fn).lower(pos_m).as_text()
        targets = set(_CUSTOM_CALL_RE.findall(hlo)) | set(_TARGET_NAME_RE.findall(hlo))
        assert targets == set(), f"{splitting} leaked custom_call: {targets}"
        low = hlo.lower()
        leaked = [s for s in _FORBIDDEN_SUBSTRINGS if s in low]
        assert not leaked, f"{splitting} leaked forbidden backend markers: {leaked}"

    # AST guardrail: verify zero unary `-jnp.asarray(...)` in pallas_tile_pairs.py.
    src_path = _REPO_ROOT / "src" / "prolix" / "physics" / "pallas_tile_pairs.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    bad_unary = []
    for node in ast.walk(tree):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            op = node.operand
            if (
                isinstance(op, ast.Call)
                and isinstance(op.func, ast.Attribute)
                and op.func.attr == "asarray"
            ):
                bad_unary.append(node.lineno)
    assert bad_unary == [], f"Found unary -jnp.asarray(...) at lines {bad_unary}"
