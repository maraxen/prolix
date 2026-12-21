"""Fast unit tests for debt #4018: decoupled rc_elec, Coulomb-only water-H tiles, 3-class skin."""

from __future__ import annotations

import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.constants import COULOMB_CONSTANT
from prolix.export import export_context
from prolix.ffi.nonbonded import CHUNK_MASK_HAS_LJ
from prolix.physics.nonbonded_config import NeighborListConfig
from prolix.physics.pallas_tile_pairs import (
    _compute_spatial_sort_keys,
    _serpentine_grid2d_encode_jax,
    pallas_build_morton_tile_pairs_gpu,
    pallas_morton_tile_pairs_energy,
    pallas_morton_tile_pairs_forces,
    precompute_dedup_excl_edges,
)
from prolix.physics.settle import build_baoab_soa_static_plan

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


def _assert_portable(text: str, what: str) -> None:
    low = text.lower()
    leaked = [s for s in FORBIDDEN_STABLEHLO_SUBSTRINGS if s in low]
    assert not leaked, f"{what}: non-portable backend markers in StableHLO: {leaked}"
    targets = set(_CUSTOM_CALL_RE.findall(text)) | set(_TARGET_NAME_RE.findall(text))
    assert not targets, f"{what}: custom_call target(s) in StableHLO: {sorted(targets)}"


def _make_waterish_system(*, n_lj: int = 32, n_h: int = 32, box_len: float = 28.0, seed: int = 4018):
    """Two 32-atom tiles: LJ-active solute/O and Coulomb-only water H (eps == 0)."""
    rng = np.random.default_rng(seed)
    n_atoms = n_lj + n_h
    pos = np.zeros((n_atoms, 3), dtype=np.float64)
    # Space atoms on a jittered 3D lattice so LJ overlaps never swamp float32 Coulomb differences.
    grid = np.array([(i, j, k) for i in range(4) for j in range(4) for k in range(4)], dtype=np.float64)
    pos[:n_lj] = 2.0 + 3.2 * grid[:n_lj] + rng.uniform(-0.15, 0.15, size=(n_lj, 3))
    pos[n_lj:] = 2.0 + 3.2 * grid[n_lj : n_lj + n_h] + rng.uniform(-0.15, 0.15, size=(n_h, 3))
    q = rng.uniform(-0.4, 0.4, size=n_atoms)
    q = q - np.mean(q)
    sig = np.full(n_atoms, 3.1, dtype=np.float64)
    eps = np.full(n_atoms, 0.15, dtype=np.float64)
    eps[n_lj:] = 0.0
    mask = np.ones(n_atoms, dtype=bool)
    box = np.array([box_len, box_len, box_len], dtype=np.float64)
    excl_idx = np.full((n_atoms, 2), -1, dtype=np.int32)
    excl_vdw = np.zeros((n_atoms, 2), dtype=np.float32)
    excl_elec = np.zeros((n_atoms, 2), dtype=np.float32)
    dedup = precompute_dedup_excl_edges(excl_idx, excl_vdw, excl_elec, n_atoms)
    return pos, q, sig, eps, mask, box, dedup


def test_neighbor_list_config_cutoff_elec_validation():
    """NeighborListConfig.cutoff_elec must be positive and <= cutoff."""
    NeighborListConfig(cutoff=9.0, cutoff_elec=6.0)
    with pytest.raises(ValueError, match="cutoff_elec"):
        NeighborListConfig(cutoff=9.0, cutoff_elec=9.5)
    with pytest.raises(ValueError, match="cutoff_elec"):
        NeighborListConfig(cutoff=9.0, cutoff_elec=0.0)


def test_serpentine_keys_fit_30_bits_and_coulomb_bucket():
    """Serpentine codes stay in 30 bits and bit 30 marks Coulomb-only atoms."""
    rng = np.random.default_rng(7)
    n = 48
    pos = rng.uniform(0.0, 40.0, size=(1, n, 3)).astype(np.float32)
    mask = np.ones((1, n), dtype=bool)
    codes = np.asarray(
        _serpentine_grid2d_encode_jax(
            pos[0, :, 0], pos[0, :, 1], pos[0, :, 2], 40.0, 40.0, 40.0
        )
    )
    assert np.all(codes >= 0)
    assert np.all(codes <= 0x3FFFFFFF)

    # Large box forces nx*ny clamp at 2048.
    codes_big = np.asarray(
        _serpentine_grid2d_encode_jax(
            pos[0, :, 0], pos[0, :, 1], pos[0, :, 2], 400.0, 400.0, 40.0
        )
    )
    assert np.all(codes_big <= 0x3FFFFFFF)

    eps = np.ones((1, n), dtype=np.float32)
    eps[0, ::2] = 0.0
    keys = np.asarray(
        _compute_spatial_sort_keys(
            jnp.asarray(pos),
            jnp.asarray([40.0, 40.0, 40.0], dtype=jnp.float32),
            jnp.asarray(mask),
            spatial_order="serpentine_grid2d",
            eps_mask=jnp.asarray(eps),
            split_coulomb_only=True,
        )
    )
    assert np.all((keys[0, ::2] & 0x40000000) != 0)
    assert np.all((keys[0, 1::2] & 0x40000000) == 0)
    assert np.all((keys[0] & 0x3FFFFFFF) <= 0x3FFFFFFF)


def test_chunk_mask_has_lj_water_h_tile_partition():
    """CHUNK_MASK_HAS_LJ is set iff both tiles contain an epsilon>0 atom."""
    pos, q, sig, eps, mask, box, dedup = _make_waterish_system()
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
        max_pairs=64,
        cutoff=9.0,
        cutoff_elec=6.0,
        skin=2.0,
        split_coulomb_only_tiles=True,
        interpret=True,
    )
    nv = int(tp.n_valid_pairs[0])
    assert nv > 0
    assert tp.pair_chunk_mask is not None
    cm = np.asarray(tp.pair_chunk_mask[0, :nv], dtype=np.int32)
    perm = np.asarray(tp.perm[0], dtype=np.int32)
    eps_m = np.asarray(eps, dtype=np.float32)[np.clip(perm, 0, n_act - 1)]
    n_blocks = tp.n_act_blocks
    tile_has_lj = []
    for t in range(n_blocks):
        sl = slice(t * 32, min((t + 1) * 32, n_act))
        tile_has_lj.append(bool(np.any(eps_m[sl] > 0.0)))
    ti = np.asarray(tp.pair_ti[0, :nv], dtype=np.int32)
    tj = np.asarray(tp.pair_tj[0, :nv], dtype=np.int32)
    expect_lj = np.array(
        [tile_has_lj[int(i)] and tile_has_lj[int(j)] for i, j in zip(ti, tj, strict=True)],
        dtype=bool,
    )
    got_lj = (cm & CHUNK_MASK_HAS_LJ) != 0
    np.testing.assert_array_equal(got_lj, expect_lj)
    assert np.any(~got_lj), "Expected at least one Coulomb-only tile pair"
    assert np.any(got_lj), "Expected at least one LJ tile pair"


def test_decoupled_cutoff_elec_changes_direct_energy_and_matches_coupled_when_equal():
    """cutoff_elec == cutoff matches the coupled kernel; cutoff_elec < cutoff changes direct energy."""
    pos, q, sig, eps, mask, box, dedup = _make_waterish_system(seed=19)
    n_act = pos.shape[0]
    pos_j = jnp.asarray(pos, dtype=jnp.float32)
    q_j = jnp.asarray(q, dtype=jnp.float32)
    sig_j = jnp.asarray(sig, dtype=jnp.float32)
    eps_j = jnp.asarray(eps, dtype=jnp.float32)
    mask_j = jnp.asarray(mask, dtype=jnp.bool_)
    box_j = jnp.asarray(box, dtype=jnp.float32)
    common = dict(
        atom_mask=mask_j,
        dedup_excl=dedup,
        n_act=n_act,
        max_pairs=64,
        pme_alpha=0.34,
        cutoff=9.0,
        skin=2.0,
        include_pme_excl_erf=True,
        interpret=True,
        coulomb_constant=COULOMB_CONSTANT,
    )
    e_coupled = pallas_morton_tile_pairs_energy(
        pos_j, q_j, sig_j, eps_j, box_j, cutoff_elec=9.0, split_coulomb_only_tiles=False, **common
    )
    e_equal = pallas_morton_tile_pairs_energy(
        pos_j, q_j, sig_j, eps_j, box_j, cutoff_elec=9.0, split_coulomb_only_tiles=True, **common
    )
    e_split = pallas_morton_tile_pairs_energy(
        pos_j, q_j, sig_j, eps_j, box_j, cutoff_elec=6.0, split_coulomb_only_tiles=True, **common
    )
    np.testing.assert_allclose(np.asarray(e_coupled), np.asarray(e_equal), rtol=1e-5, atol=1e-5)
    assert np.isfinite(float(np.asarray(e_split)))
    # Direct Coulomb sphere shrinks, so the decoupled direct energy must differ.
    assert abs(float(np.asarray(e_split)) - float(np.asarray(e_coupled))) > 1e-6


def test_custom_vjp_coordinate_and_parameter_gradients_finite():
    """Decoupled custom_vjp yields finite coordinate and parameter gradients."""
    pos, q, sig, eps, mask, box, dedup = _make_waterish_system(seed=23)
    n_act = pos.shape[0]
    pos_j = jnp.asarray(pos, dtype=jnp.float32)
    q_j = jnp.asarray(q, dtype=jnp.float32)
    sig_j = jnp.asarray(sig, dtype=jnp.float32)
    eps_j = jnp.asarray(eps, dtype=jnp.float32)
    mask_j = jnp.asarray(mask, dtype=jnp.bool_)
    box_j = jnp.asarray(box, dtype=jnp.float32)

    def energy(p, qq, ss, ee):
        """Direct tile-pair energy under decoupled cutoffs."""
        return pallas_morton_tile_pairs_energy(
            p,
            qq,
            ss,
            ee,
            box_j,
            atom_mask=mask_j,
            dedup_excl=dedup,
            n_act=n_act,
            max_pairs=64,
            pme_alpha=0.34,
            cutoff=9.0,
            cutoff_elec=6.0,
            skin=2.0,
            include_pme_excl_erf=True,
            interpret=True,
            split_coulomb_only_tiles=True,
        )

    g_pos, g_q, g_sig, g_eps = jax.grad(energy, argnums=(0, 1, 2, 3))(pos_j, q_j, sig_j, eps_j)
    for name, g in (("pos", g_pos), ("q", g_q), ("sig", g_sig), ("eps", g_eps)):
        assert np.all(np.isfinite(np.asarray(g))), f"non-finite {name} gradient"

    e_f, f = pallas_morton_tile_pairs_forces(
        pos_j,
        q_j,
        sig_j,
        eps_j,
        box_j,
        atom_mask=mask_j,
        dedup_excl=dedup,
        n_act=n_act,
        max_pairs=64,
        pme_alpha=0.34,
        cutoff=9.0,
        cutoff_elec=6.0,
        skin=2.0,
        include_pme_excl_erf=True,
        interpret=True,
        split_coulomb_only_tiles=True,
        return_energy=True,
    )
    np.testing.assert_allclose(np.asarray(f), -np.asarray(g_pos), rtol=2e-4, atol=2e-4)
    assert np.isfinite(float(np.asarray(e_f)))


def test_atom_skin_class_water_h_rattle_and_solute():
    """SETTLE water H is class 2, remaining constrained H is class 1, rest class 0."""
    B, N = 1, 8
    mass = jnp.asarray([[12.0, 1.008, 1.008, 16.0, 1.008, 1.008, 12.0, 1.008]], dtype=jnp.float32)
    wi = jnp.asarray([[[0, 1, 2], [3, 4, 5]]], dtype=jnp.int32)
    wm = jnp.asarray([[1, 1]], dtype=jnp.int32)
    am = jnp.ones((B, N), dtype=jnp.int32)
    cp = jnp.asarray([[[6, 7]]], dtype=jnp.int32)
    cl = jnp.asarray([[1.09]], dtype=jnp.float32)
    cm = jnp.asarray([[1]], dtype=jnp.int32)
    plan = build_baoab_soa_static_plan(
        B,
        N,
        jnp.float32,
        mass,
        wi,
        wm,
        atom_mask_b=am,
        constraint_pairs_b=cp,
        constraint_lengths_b=cl,
        constraint_mask_b=cm,
        n_active_atoms=N,
        n_active_waters=2,
    )
    cls = np.asarray(plan["atom_skin_class"][0], dtype=np.int32)
    assert cls[1] == 2 and cls[2] == 2 and cls[4] == 2 and cls[5] == 2
    assert cls[7] == 1
    assert cls[0] == 0 and cls[3] == 0 and cls[6] == 0


def test_export_context_decoupled_tile_pairs_portable():
    """export_context() lowers decoupled tile-pair energy and grad with zero forbidden custom_calls."""
    pos, q, sig, eps, mask, box, dedup = _make_waterish_system(n_lj=16, n_h=16, box_len=24.0, seed=31)
    n_act = pos.shape[0]
    pos_j = jnp.asarray(pos, dtype=jnp.float32)
    q_j = jnp.asarray(q, dtype=jnp.float32)
    sig_j = jnp.asarray(sig, dtype=jnp.float32)
    eps_j = jnp.asarray(eps, dtype=jnp.float32)
    mask_j = jnp.asarray(mask, dtype=jnp.bool_)
    box_j = jnp.asarray(box, dtype=jnp.float32)

    def energy(p):
        """Direct tile-pair energy used for StableHLO lowering."""
        return pallas_morton_tile_pairs_energy(
            p,
            q_j,
            sig_j,
            eps_j,
            box_j,
            atom_mask=mask_j,
            dedup_excl=dedup,
            n_act=n_act,
            max_pairs=32,
            pme_alpha=0.34,
            cutoff=9.0,
            cutoff_elec=6.0,
            skin=2.0,
            include_pme_excl_erf=True,
            interpret=True,
            split_coulomb_only_tiles=True,
        )

    with export_context():
        e_text = jax.jit(energy).lower(pos_j).as_text()
        g_text = jax.jit(jax.grad(energy)).lower(pos_j).as_text()
    _assert_portable(e_text, "decoupled tile-pair energy")
    _assert_portable(g_text, "decoupled tile-pair energy grad")
    with export_context():
        e_exp = float(np.asarray(jax.jit(energy)(pos_j)))
    e_ref = float(np.asarray(energy(pos_j)))
    assert math.isfinite(e_exp)
    np.testing.assert_allclose(e_exp, e_ref, rtol=1e-5, atol=1e-5)
