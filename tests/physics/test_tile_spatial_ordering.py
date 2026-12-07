"""Tests for 3D Hilbert and continuous serpentine 2D tile spatial sorting."""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix import export
from prolix.physics.pallas_tile_pairs import (
    _compute_spatial_sort_keys,
    _hilbert3d_encode_jax,
    _serpentine_grid2d_encode_jax,
    build_tile_pair_neighbor_list,
    pallas_morton_tile_pairs_energy,
    pallas_morton_tile_pairs_forces,
    precompute_dedup_excl_edges,
    prepare_fused_bonded_buffers,
    update_tile_pair_neighbor_list_if_needed,
)
from prolix.profiling.specs import _build_offline_system, decode_scale, encode_scale

pytestmark = pytest.mark.fast

_FORBIDDEN_EXPORT_MARKERS = (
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


def _assert_portable_stablehlo(text: str, label: str) -> None:
    low = text.lower()
    leaked = [m for m in _FORBIDDEN_EXPORT_MARKERS if m in low]
    assert not leaked, f"{label}: non-portable StableHLO markers: {leaked}"
    targets = set(_CUSTOM_CALL_RE.findall(text)) | set(_TARGET_NAME_RE.findall(text))
    assert not targets, f"{label}: unexpected custom_call targets: {sorted(targets)}"


def _make_dense_cluster(
    seed: int,
    *,
    batch_size: int = 1,
    n_atoms: int = 96,
    box_vec: tuple[float, float, float] = (32.0, 32.0, 32.0),
    triclinic: bool = False,
):
    rng = np.random.default_rng(seed)
    if triclinic:
        box_a = np.array(
            [
                [30.0, 0.0, 0.0],
                [15.0, 25.980762, 0.0],
                [15.0, 8.660254, 24.494897],
            ],
            dtype=np.float32,
        )
        frac = rng.uniform(0.0, 1.0, size=(batch_size, n_atoms, 3)).astype(np.float32)
        pos_np = frac @ box_a
        box_np = np.broadcast_to(box_a[None, :, :], (batch_size, 3, 3)).copy()
    else:
        lx, ly, lz = box_vec
        pos_np = np.stack(
            [
                rng.uniform(0.0, lx, size=(batch_size, n_atoms)),
                rng.uniform(0.0, ly, size=(batch_size, n_atoms)),
                rng.uniform(0.0, lz, size=(batch_size, n_atoms)),
            ],
            axis=-1,
        ).astype(np.float32)
        box_np = np.broadcast_to(np.array([[lx, ly, lz]], dtype=np.float32), (batch_size, 3)).copy()

    # Keep minimum distance >= 2.6 A so float32 nonbonded forces stay at physical MD magnitudes
    for b in range(batch_size):
        for i in range(n_atoms):
            for _ in range(50):
                if i == 0:
                    break
                dr = pos_np[b, :i] - pos_np[b, i : i + 1]
                if not triclinic:
                    bvec = box_np[b][None, :]
                    dr = dr - bvec * np.round(dr / bvec)
                if np.min(np.sum(dr * dr, axis=-1)) >= 2.6 * 2.6:
                    break
                if triclinic:
                    pos_np[b, i] = (rng.uniform(0.0, 1.0, size=(3,)) @ box_np[b]).astype(np.float32)
                else:
                    pos_np[b, i] = np.array(
                        [rng.uniform(0.0, box_vec[0]), rng.uniform(0.0, box_vec[1]), rng.uniform(0.0, box_vec[2])],
                        dtype=np.float32,
                    )

    q_np = rng.uniform(-0.4, 0.4, size=(batch_size, n_atoms)).astype(np.float32)
    q_np -= np.mean(q_np, axis=-1, keepdims=True)
    sig_np = rng.uniform(2.8, 3.4, size=(batch_size, n_atoms)).astype(np.float32)
    eps_np = rng.uniform(0.05, 0.18, size=(batch_size, n_atoms)).astype(np.float32)
    mask_np = np.ones((batch_size, n_atoms), dtype=bool)
    mask_np[:, -3:] = False

    excl_idx = np.full((n_atoms, 2), -1, dtype=np.int32)
    excl_sv = np.zeros((n_atoms, 2), dtype=np.float32)
    excl_se = np.zeros((n_atoms, 2), dtype=np.float32)
    for u in range(0, n_atoms - 6, 4):
        excl_idx[u] = [u + 1, u + 3]
        excl_sv[u] = [0.0, 0.5]
        excl_se[u] = [0.0, 1.0 / 1.2]
        excl_idx[u + 1, 0] = u
        excl_idx[u + 3, 0] = u
        excl_sv[u + 3, 0] = 0.5
        excl_se[u + 3, 0] = 1.0 / 1.2
    dedup = precompute_dedup_excl_edges(excl_idx, excl_sv, excl_se, n_atoms)
    bonded = prepare_fused_bonded_buffers(batch_size)
    return (
        jnp.asarray(pos_np),
        jnp.asarray(q_np),
        jnp.asarray(sig_np),
        jnp.asarray(eps_np),
        jnp.asarray(mask_np),
        jnp.asarray(box_np),
        dedup,
        bonded,
    )


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_hilbert3d_bijection_and_l1_continuity(bits: int) -> None:
    """Verify iterative 3D Hilbert encoder is a bijection with exact L1=1 neighbor continuity."""
    n_side = 1 << bits
    grid = np.stack(
        np.meshgrid(np.arange(n_side), np.arange(n_side), np.arange(n_side), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    h = np.asarray(
        _hilbert3d_encode_jax(
            jnp.asarray(grid[:, 0], dtype=jnp.int32),
            jnp.asarray(grid[:, 1], dtype=jnp.int32),
            jnp.asarray(grid[:, 2], dtype=jnp.int32),
            bits=bits,
        )
    )
    n_pts = n_side**3
    assert h.shape == (n_pts,)
    assert int(h.min()) == 0
    assert int(h.max()) == n_pts - 1
    assert np.unique(h).size == n_pts

    ordered = grid[np.argsort(h)]
    l1_steps = np.sum(np.abs(np.diff(ordered, axis=0)), axis=-1)
    assert np.all(l1_steps == 1), f"Non-unit L1 steps for bits={bits}: {np.unique(l1_steps)}"


def test_hilbert3d_10bit_range_and_bounds() -> None:
    """Verify 10-bit Hilbert keys fit in non-negative 30-bit int32 (< 0x7FFFFFFF)."""
    pts = jnp.asarray([[0, 0, 0], [1023, 0, 0], [0, 1023, 0], [1023, 1023, 1023], [512, 511, 256]], dtype=jnp.int32)
    keys = _hilbert3d_encode_jax(pts[:, 0], pts[:, 1], pts[:, 2])
    keys_np = np.asarray(keys)
    assert np.all(keys_np >= 0)
    assert np.all(keys_np < (1 << 30))
    assert np.unique(keys_np).size == 5


def test_serpentine_grid2d_packing_wrap_parity_and_clamp() -> None:
    """Verify Serpentine 2D XxY+Z packing, [0, box) wrap, odd-(ix+iy) Z reversal, and 4096 clamp."""
    lx = ly = lz = 62.23  # round(62.23 / 5.8) == 11 -> 121 columns
    # Check [0, box) wrap invariance
    x = jnp.asarray([-0.5, 62.23 - 0.5, 62.23 + 1.25, 1.25], dtype=jnp.float32)
    y = jnp.asarray([10.0, 10.0, -2.0, 62.23 - 2.0], dtype=jnp.float32)
    z = jnp.asarray([0.1, 0.1, 62.23 + 5.0, 5.0], dtype=jnp.float32)
    keys = np.asarray(_serpentine_grid2d_encode_jax(x, y, z, lx, ly, lz))
    assert keys[0] == keys[1]
    assert keys[2] == keys[3]

    # Check column parity & Z ordering along even vs odd (ix + iy) columns
    w = lx / 11.0
    z_samples = jnp.linspace(1.0, lz - 1.0, 20, dtype=jnp.float32)
    # Column (ix=0, iy=0) -> even (0+0) -> Z ascending
    k_even = np.asarray(_serpentine_grid2d_encode_jax(jnp.full_like(z_samples, 0.5 * w), jnp.full_like(z_samples, 0.5 * w), z_samples, lx, ly, lz))
    assert np.all((k_even >> 19) == 0)
    assert np.all(np.diff(k_even & 0x7FFFF) > 0)
    # Column (ix=1, iy=0) -> odd (1+0) -> Z descending
    k_odd = np.asarray(_serpentine_grid2d_encode_jax(jnp.full_like(z_samples, 1.5 * w), jnp.full_like(z_samples, 0.5 * w), z_samples, lx, ly, lz))
    assert np.all((k_odd >> 19) == 1)
    assert np.all(np.diff(k_odd & 0x7FFFF) < 0)
    # Serpentine row turn: (ix=10, iy=0) -> col 10, (ix=10, iy=1) -> col 11
    k_end_row0 = int(_serpentine_grid2d_encode_jax(jnp.asarray(10.5 * w), jnp.asarray(0.5 * w), jnp.asarray(1.0), lx, ly, lz))
    k_start_row1 = int(_serpentine_grid2d_encode_jax(jnp.asarray(10.5 * w), jnp.asarray(1.5 * w), jnp.asarray(1.0), lx, ly, lz))
    assert (k_end_row0 >> 19) == 10
    assert (k_start_row1 >> 19) == 11

    # Huge box must clamp nx * ny <= 4096 (col_id < 4096) and stay valid int32
    huge_x = jnp.asarray([0.1, 499.9], dtype=jnp.float32)
    huge_y = jnp.asarray([0.1, 499.9], dtype=jnp.float32)
    huge_z = jnp.asarray([0.1, 99.9], dtype=jnp.float32)
    k_huge = np.asarray(_serpentine_grid2d_encode_jax(huge_x, huge_y, huge_z, 500.0, 500.0, 100.0))
    assert np.all(k_huge >= 0)
    assert np.all((k_huge >> 19) < 4096)

    # Traced box inside jax.jit must lower cleanly without TracerIntegerConversionError
    jit_fn = jax.jit(lambda x_, y_, z_, bx_: _serpentine_grid2d_encode_jax(x_, y_, z_, bx_[0], bx_[1], bx_[2]))
    k_jit = np.asarray(jit_fn(x, y, z, jnp.asarray([lx, ly, lz], dtype=jnp.float32)))
    assert np.array_equal(k_jit, keys)


def test_auto_routing_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify auto routing (orthorhombic>=12 vs small/triclinic/non-periodic) & PROLIX_TILE_SORT_ORDER."""
    rng = np.random.default_rng(7)
    pos = jnp.asarray(rng.uniform(0.0, 30.0, size=(2, 64, 3)), dtype=jnp.float32)
    mask = jnp.ones((2, 64), dtype=jnp.bool_)
    mask = mask.at[:, -2:].set(False)

    # 1. Orthorhombic L_x >= 12, L_y >= 12 -> serpentine_grid2d
    box_ortho = jnp.asarray([[40.0, 35.0, 30.0], [40.0, 35.0, 30.0]], dtype=jnp.float32)
    k_auto = np.asarray(_compute_spatial_sort_keys(pos, box_ortho, mask, spatial_order="auto"))
    k_serp = np.asarray(_compute_spatial_sort_keys(pos, box_ortho, mask, spatial_order="serpentine_grid2d"))
    assert np.array_equal(k_auto, k_serp)

    # 2. Small orthorhombic (L_x < 12 or L_y < 12) -> hilbert3d
    for small_box in ([11.5, 30.0, 30.0], [30.0, 10.0, 30.0]):
        b_small = jnp.asarray(small_box, dtype=jnp.float32)
        k_s_auto = np.asarray(_compute_spatial_sort_keys(pos, b_small, mask, spatial_order="auto"))
        k_s_hilb = np.asarray(_compute_spatial_sort_keys(pos, b_small, mask, spatial_order="hilbert3d"))
        assert np.array_equal(k_s_auto, k_s_hilb)

    # 3. Triclinic -> hilbert3d
    box_tri = jnp.asarray([[30.0, 0.0, 0.0], [10.0, 28.0, 0.0], [5.0, 5.0, 28.0]], dtype=jnp.float32)
    k_t_auto = np.asarray(_compute_spatial_sort_keys(pos, box_tri, mask, is_triclinic=True, spatial_order="auto"))
    k_t_hilb = np.asarray(_compute_spatial_sort_keys(pos, box_tri, mask, is_triclinic=True, spatial_order="hilbert3d"))
    assert np.array_equal(k_t_auto, k_t_hilb)

    # 4. Non-periodic (box=None) -> hilbert3d
    k_np_auto = np.asarray(_compute_spatial_sort_keys(pos, None, mask, spatial_order="auto"))
    k_np_hilb = np.asarray(_compute_spatial_sort_keys(pos, None, mask, spatial_order="hilbert3d"))
    assert np.array_equal(k_np_auto, k_np_hilb)

    # 5. PROLIX_TILE_SORT_ORDER override
    k_mort = np.asarray(_compute_spatial_sort_keys(pos, box_ortho, mask, spatial_order="morton3d"))
    k_hilb = np.asarray(_compute_spatial_sort_keys(pos, box_ortho, mask, spatial_order="hilbert3d"))
    monkeypatch.setenv("PROLIX_TILE_SORT_ORDER", "morton3d")
    assert np.array_equal(np.asarray(_compute_spatial_sort_keys(pos, box_ortho, mask)), k_mort)
    monkeypatch.setenv("PROLIX_TILE_SORT_ORDER", "hilbert3d")
    assert np.array_equal(np.asarray(_compute_spatial_sort_keys(pos, box_ortho, mask)), k_hilb)
    monkeypatch.setenv("PROLIX_TILE_SORT_ORDER", "serpentine_grid2d")
    assert np.array_equal(np.asarray(_compute_spatial_sort_keys(pos, box_ortho, mask)), k_serp)
    monkeypatch.delenv("PROLIX_TILE_SORT_ORDER", raising=False)

    with pytest.raises(ValueError, match="Unsupported spatial_order"):
        _compute_spatial_sort_keys(pos, box_ortho, mask, spatial_order="invalid_order")


def test_update_tile_pair_neighbor_list_if_needed() -> None:
    """Verify skin-threshold conditional rebuild preserves static shapes and honors spatial_order."""
    pos, q, sig, eps, mask, box, dedup, _ = _make_dense_cluster(17, batch_size=1, n_atoms=64)
    tp0 = build_tile_pair_neighbor_list(
        pos, box, charges=q, sigmas=sig, epsilons=eps, atom_mask=mask, dedup_excl=dedup,
        cutoff=8.5, skin=2.0, interpret=True, spatial_order="hilbert3d",
    )
    tp_same, rebuilt_false = update_tile_pair_neighbor_list_if_needed(
        pos + 0.1, box, tp0, charges=q, sigmas=sig, epsilons=eps, atom_mask=mask,
        dedup_excl=dedup, cutoff=8.5, skin=2.0, interpret=True, spatial_order="hilbert3d",
    )
    assert not bool(rebuilt_false)
    assert np.array_equal(np.asarray(tp_same.perm), np.asarray(tp0.perm))

    tp_new, rebuilt_true = update_tile_pair_neighbor_list_if_needed(
        pos.at[:, 0, 0].add(1.2), box, tp0, charges=q, sigmas=sig, epsilons=eps, atom_mask=mask,
        dedup_excl=dedup, cutoff=8.5, skin=2.0, interpret=True, spatial_order="hilbert3d",
    )
    assert bool(rebuilt_true)
    assert tp_new.n_act_blocks == tp0.n_act_blocks
    assert tp_new.max_pairs == tp0.max_pairs


@pytest.mark.parametrize(
    ("case_name", "batch_size", "triclinic", "splitting", "pme_alpha"),
    [
        ("ortho_b1_ewald", 1, False, "ewald", 0.34),
        ("ortho_b4_ewald", 4, False, "ewald", 0.34),
        ("triclinic_b1_ewald", 1, True, "ewald", 0.34),
        ("ortho_b1_prolate_p1", 1, False, "prolate_p1", 0.0),
    ],
)
def test_energy_and_forces_parity_across_spatial_orders(
    case_name: str,
    batch_size: int,
    triclinic: bool,
    splitting: str,
    pme_alpha: float,
) -> None:
    """Verify <1e-5 energy & force parity across morton3d, hilbert3d, serpentine_grid2d, and auto."""
    pos, q, sig, eps, mask, box, dedup, bonded = _make_dense_cluster(
        42 if batch_size == 1 else 43,
        batch_size=batch_size,
        n_atoms=96,
        triclinic=triclinic,
    )
    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for order in ("morton3d", "hilbert3d", "serpentine_grid2d", "auto"):
        e_val, f_val = pallas_morton_tile_pairs_forces(
            pos,
            q,
            sig,
            eps,
            box,
            atom_mask=mask,
            dedup_excl=dedup,
            bonded=bonded,
            n_act=96,
            pme_alpha=pme_alpha,
            cutoff=8.5,
            skin=1.5,
            include_pme_excl_erf=True,
            scale_14_vdw=0.5,
            scale_14_elec=1.0 / 1.2,
            is_triclinic=triclinic,
            return_energy=True,
            interpret=True,
            electrostatic_splitting=splitting,
            spatial_order=order,
        )
        results[order] = (np.asarray(e_val, dtype=np.float64), np.asarray(f_val, dtype=np.float64))

    e_ref, f_ref = results["morton3d"]
    for order in ("hilbert3d", "serpentine_grid2d", "auto"):
        e_got, f_got = results[order]
        e_diff = float(np.max(np.abs(e_got - e_ref)))
        f_diff = float(np.max(np.abs(f_got - f_ref)))
        e_rel = e_diff / max(1.0, float(np.max(np.abs(e_ref))))
        f_rel = f_diff / max(1.0, float(np.max(np.abs(f_ref))))
        assert e_rel < 1e-5 and e_diff < 1e-4, f"{case_name} ({order}): e_diff={e_diff}, e_rel={e_rel}"
        assert f_rel < 1e-5 and f_diff < 1e-5, f"{case_name} ({order}): max force diff={f_diff}, f_rel={f_rel}"


def _verify_zero_missed_pairs_cell_list(
    pos_np: np.ndarray,
    mask_np: np.ndarray,
    box_np: np.ndarray,
    inv_perm_np: np.ndarray,
    pair_ti_np: np.ndarray,
    pair_tj_np: np.ndarray,
    n_valid: int,
    r_check: float,
) -> None:
    """Fast O(N) cell-list check verifying zero real atom pairs < r_check are missed by tile pairs."""
    emitted = {(int(pair_ti_np[k]), int(pair_tj_np[k])) for k in range(n_valid)}
    active_idx = np.flatnonzero(mask_np)
    pos_w = np.mod(pos_np[active_idx], box_np[None, :])
    n_cells = np.maximum(1, np.floor(box_np / r_check).astype(np.int32))
    cell_coords = np.floor((pos_w / box_np[None, :]) * n_cells[None, :]).astype(np.int32)
    cell_coords = np.clip(cell_coords, 0, n_cells[None, :] - 1)
    cell_id = (cell_coords[:, 0] * n_cells[1] + cell_coords[:, 1]) * n_cells[2] + cell_coords[:, 2]

    buckets: dict[int, np.ndarray] = {}
    order = np.argsort(cell_id, kind="mergesort")
    sorted_cid = cell_id[order]
    split_pts = np.flatnonzero(np.diff(sorted_cid)) + 1
    groups = np.split(order, split_pts)
    uniq_cids = np.concatenate([[sorted_cid[0]], sorted_cid[split_pts]])
    for cid, grp in zip(uniq_cids, groups, strict=True):
        buckets[int(cid)] = grp

    nx, ny, nz = int(n_cells[0]), int(n_cells[1]), int(n_cells[2])
    r2_lim = r_check * r_check
    inv_act = inv_perm_np[active_idx]
    for c0, idx_a in buckets.items():
        ix0 = c0 // (ny * nz)
        iy0 = (c0 // nz) % ny
        iz0 = c0 % nz
        pa = pos_w[idx_a]
        ta = inv_act[idx_a] // 32
        for dx in (-1, 0, 1):
            cx = (ix0 + dx) % nx
            for dy in (-1, 0, 1):
                cy = (iy0 + dy) % ny
                for dz in (-1, 0, 1):
                    cz = (iz0 + dz) % nz
                    c1 = (cx * ny + cy) * nz + cz
                    if c1 < c0 or c1 not in buckets:
                        continue
                    idx_b = buckets[c1]
                    pb = pos_w[idx_b]
                    tb = inv_act[idx_b] // 32
                    d = pa[:, None, :] - pb[None, :, :]
                    d = d - box_np[None, None, :] * np.round(d / box_np[None, None, :])
                    d2 = np.sum(d * d, axis=-1)
                    if c1 == c0:
                        iu, ju = np.triu_indices(idx_a.size, k=1)
                        hit = d2[iu, ju] < r2_lim
                        ti_h = ta[iu[hit]]
                        tj_h = tb[ju[hit]]
                    else:
                        ii, jj = np.nonzero(d2 < r2_lim)
                        ti_h = ta[ii]
                        tj_h = tb[jj]
                    lo_t = np.minimum(ti_h, tj_h)
                    hi_t = np.maximum(ti_h, tj_h)
                    for ti_v, tj_v in zip(lo_t.tolist(), hi_t.tolist(), strict=True):
                        assert (ti_v, tj_v) in emitted, f"Missed tile pair ({ti_v}, {tj_v}) at r < {r_check} A"


def test_dhfr24k_tile_pair_reduction_and_zero_missed_pairs() -> None:
    """Verify DHFR_24k tile-pair reduction (>=12% Hilbert, >=18% Serpentine vs Morton) & 0 missed pairs."""
    cfg = decode_scale(encode_scale(2, 1, "single"))
    sys_d = _build_offline_system(cfg)
    pos = jnp.asarray(sys_d["pos"], dtype=jnp.float32)
    q = jnp.asarray(sys_d["q"], dtype=jnp.float32)
    sig = jnp.asarray(sys_d["sig"], dtype=jnp.float32)
    eps = jnp.asarray(sys_d["eps"], dtype=jnp.float32)
    mask = jnp.asarray(sys_d["mask"], dtype=jnp.bool_)
    box = jnp.asarray(sys_d["box"], dtype=jnp.float32)
    n_act = int(sys_d["n_bucket"])
    dedup = precompute_dedup_excl_edges(sys_d["excl_idx"], sys_d["excl_sv"], sys_d["excl_se"], n_act)

    states = {}
    counts = {}
    for order in ("morton3d", "hilbert3d", "serpentine_grid2d", "auto"):
        tp = build_tile_pair_neighbor_list(
            pos,
            box,
            charges=q,
            sigmas=sig,
            epsilons=eps,
            atom_mask=mask,
            dedup_excl=dedup,
            n_act=n_act,
            cutoff=9.0,
            skin=1.5,
            is_triclinic=False,
            interpret=True,
            spatial_order=order,
        )
        states[order] = tp
        counts[order] = int(np.asarray(tp.n_valid_pairs[0]))

    # Static shape preservation across all orderings
    assert len({tp.n_act_blocks for tp in states.values()}) == 1
    assert counts["auto"] == counts["serpentine_grid2d"]
    assert np.array_equal(np.asarray(states["auto"].perm), np.asarray(states["serpentine_grid2d"].perm))

    hilbert_red = (counts["morton3d"] - counts["hilbert3d"]) / counts["morton3d"]
    serp_red = (counts["morton3d"] - counts["serpentine_grid2d"]) / counts["morton3d"]
    assert hilbert_red >= 0.12, f"Expected >=12% Hilbert reduction, got {hilbert_red:.2%}"
    assert serp_red >= 0.18, f"Expected >=18% Serpentine reduction, got {serp_red:.2%}"

    pos_np = np.asarray(pos[0], dtype=np.float64)
    mask_np = np.asarray(mask[0], dtype=bool)
    box_np = np.asarray(box[0], dtype=np.float64)
    for order in ("hilbert3d", "serpentine_grid2d"):
        tp = states[order]
        _verify_zero_missed_pairs_cell_list(
            pos_np,
            mask_np,
            box_np,
            np.asarray(tp.inv_perm[0]),
            np.asarray(tp.pair_ti[0]),
            np.asarray(tp.pair_tj[0]),
            counts[order],
            r_check=9.0 + 1.5,
        )


def test_tile_spatial_ordering_stablehlo_export_guardrail() -> None:
    """Verify Hilbert, Serpentine, builder, updater, and energy lower to StableHLO with 0 custom_calls."""
    pos, q, sig, eps, mask, box, dedup, bonded = _make_dense_cluster(99, batch_size=1, n_atoms=64)
    with export.export_context():
        h_text = jax.jit(lambda x, y, z: _hilbert3d_encode_jax(x, y, z)).lower(
            jnp.arange(64, dtype=jnp.int32),
            jnp.arange(64, dtype=jnp.int32),
            jnp.arange(64, dtype=jnp.int32),
        ).as_text()
        _assert_portable_stablehlo(h_text, "_hilbert3d_encode_jax")

        s_text = jax.jit(
            lambda p_, b_: _serpentine_grid2d_encode_jax(p_[..., 0], p_[..., 1], p_[..., 2], b_[0, 0], b_[0, 1], b_[0, 2])
        ).lower(pos, box).as_text()
        _assert_portable_stablehlo(s_text, "_serpentine_grid2d_encode_jax")

        for order in ("auto", "hilbert3d", "serpentine_grid2d"):
            k_text = jax.jit(
                lambda p_, b_, m_, o=order: _compute_spatial_sort_keys(p_, b_, m_, spatial_order=o)
            ).lower(pos, box, mask).as_text()
            _assert_portable_stablehlo(k_text, f"_compute_spatial_sort_keys({order})")

        tp0 = build_tile_pair_neighbor_list(
            pos, box, charges=q, sigmas=sig, epsilons=eps, atom_mask=mask, dedup_excl=dedup,
            cutoff=8.5, skin=1.5, spatial_order="auto",
        )
        b_text = jax.jit(
            lambda p_, b_: build_tile_pair_neighbor_list(
                p_, b_, charges=q, sigmas=sig, epsilons=eps, atom_mask=mask, dedup_excl=dedup,
                cutoff=8.5, skin=1.5, spatial_order="auto",
            )
        ).lower(pos, box).as_text()
        _assert_portable_stablehlo(b_text, "build_tile_pair_neighbor_list(auto)")

        u_text = jax.jit(
            lambda p_, b_, tp_: update_tile_pair_neighbor_list_if_needed(
                p_, b_, tp_, charges=q, sigmas=sig, epsilons=eps, atom_mask=mask, dedup_excl=dedup,
                cutoff=8.5, skin=1.5, spatial_order="auto",
            )
        ).lower(pos, box, tp0).as_text()
        _assert_portable_stablehlo(u_text, "update_tile_pair_neighbor_list_if_needed(auto)")

        e_exp = pallas_morton_tile_pairs_energy(
            pos, q, sig, eps, box, atom_mask=mask, dedup_excl=dedup, bonded=bonded,
            n_act=64, pme_alpha=0.34, cutoff=8.5, skin=1.5,
            include_pme_excl_erf=True, spatial_order="auto",
        )
        assert bool(jnp.all(jnp.isfinite(e_exp)))

        f_text = jax.jit(
            lambda p_, b_: pallas_morton_tile_pairs_forces(
                p_, q, sig, eps, b_, atom_mask=mask, dedup_excl=dedup, bonded=bonded,
                n_act=64, pme_alpha=0.34, cutoff=8.5, skin=1.5,
                include_pme_excl_erf=True, return_energy=True, spatial_order="auto",
            )
        ).lower(pos, box).as_text()
        _assert_portable_stablehlo(f_text, "pallas_morton_tile_pairs_forces(auto)")
