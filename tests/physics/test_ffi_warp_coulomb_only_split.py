"""GPU FFI vs Pallas parity for the Coulomb-only split tiles (PR 67, cutoff_elec < cutoff).

Exercises WarpCoulombOnlyTilePairsKernel in src/prolix/ffi/warp_nonbonded.cu: the kernel runs
only when a pair chunk mask is present and a tile pair omits CHUNK_MASK_HAS_LJ. Tiles are split
by epsilon>0 (split_coulomb_only_tiles=True), and cutoff_elec=6.0 < cutoff=9.0 keeps the
electrostatic range distinct from the LJ range.

Fixture and tolerance conventions follow test_gpu_ffi_chunk_mask_parity in
tests/physics/test_ffi_warp_nonbonded.py (its _make_tile_pair_fixture, the pallas_bonded_and_tile_pairs_fused
call with pair_chunk_mask, and rtol/atol 1e-5). Skips cleanly off GPU or without the built FFI .so.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.constants import COULOMB_CONSTANT
from prolix.ffi import ffi_available, ffi_enabled
from prolix.ffi.nonbonded import CHUNK_MASK_HAS_LJ
from prolix.physics.pallas_tile_pairs import (
    pallas_bonded_and_tile_pairs_fused,
    pallas_build_morton_tile_pairs_gpu,
    precompute_dedup_excl_edges,
    prepare_fused_bonded_buffers,
)


def _make_split_fixture(n_atoms: int = 128, box_len: float = 32.0, seed: int = 67):
    """128 atoms, every other atom epsilon=0 (water-H-like) so tile pairs mix LJ and Coulomb-only."""
    rng = np.random.default_rng(seed)
    n_grid = math.ceil(n_atoms ** (1.0 / 3.0))
    spacing = (box_len * 0.72) / max(n_grid, 1)
    pts = []
    for ix in range(n_grid):
        for iy in range(n_grid):
            for iz in range(n_grid):
                if len(pts) < n_atoms:
                    pts.append(
                        [
                            2.0 + ix * spacing + rng.uniform(-0.2, 0.2),
                            2.0 + iy * spacing + rng.uniform(-0.2, 0.2),
                            2.0 + iz * spacing + rng.uniform(-0.2, 0.2),
                        ]
                    )
    pos = jnp.asarray(np.asarray(pts, dtype=np.float32))
    q_np = rng.uniform(-0.5, 0.5, size=n_atoms).astype(np.float32)
    q_np -= np.mean(q_np)
    q = jnp.asarray(q_np)
    sig = jnp.asarray(rng.uniform(2.6, 3.5, size=n_atoms).astype(np.float32))
    eps_np = rng.uniform(0.05, 0.22, size=n_atoms).astype(np.float32)
    eps_np[::2] = 0.0
    eps = jnp.asarray(eps_np)
    mask = jnp.ones((n_atoms,), dtype=jnp.bool_)
    box = jnp.asarray([box_len, box_len, box_len], dtype=jnp.float32)

    excl_idx = np.full((n_atoms, 4), -1, dtype=np.int32)
    excl_vdw = np.zeros((n_atoms, 4), dtype=np.float32)
    excl_elec = np.zeros((n_atoms, 4), dtype=np.float32)
    dedup = precompute_dedup_excl_edges(excl_idx, excl_vdw, excl_elec, n_atoms)
    return pos, q, sig, eps, mask, box, dedup


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
def test_gpu_ffi_coulomb_only_split_matches_pallas(monkeypatch):
    """FFI Coulomb-only split tiles (cutoff_elec=6 < cutoff=9) match Pallas to < 1e-5.

    Args:
        monkeypatch: pytest fixture used to toggle PROLIX_FFI_NONBONDED between the two runs.

    Returns:
        None. Asserts that Coulomb-only and LJ tile pairs both exist, then asserts energy and
        force parity between the Pallas and FFI paths.
    """
    n_atoms = 128
    pos, q, sig, eps, mask, box, dedup = _make_split_fixture(n_atoms=n_atoms)
    n_act_blocks = max(1, (n_atoms + 31) // 32)
    tp = pallas_build_morton_tile_pairs_gpu(
        pos,
        q,
        sig,
        eps,
        mask,
        box,
        dedup,
        n_act=n_atoms,
        max_pairs=2 * n_act_blocks * n_act_blocks,
        cutoff=9.0,
        cutoff_elec=6.0,
        skin=2.0,
        split_coulomb_only_tiles=True,
        interpret=False,
    )
    assert tp.pair_chunk_mask is not None
    nv = int(tp.n_valid_pairs[0])
    cm_valid = np.asarray(tp.pair_chunk_mask[0, :nv], dtype=np.int32)
    n_coulomb_only = int(np.sum((cm_valid & CHUNK_MASK_HAS_LJ) == 0))
    n_with_lj = int(np.sum((cm_valid & CHUNK_MASK_HAS_LJ) != 0))
    # The Coulomb-only kernel is only exercised if some valid pairs lack HAS_LJ.
    assert n_coulomb_only > 0, "no Coulomb-only tile pairs; the split kernel path is not exercised"
    assert n_with_lj > 0, "no LJ tile pairs; the comparison would not cover mixed tiles"

    n_act_pad = n_act_blocks * 32
    pos_pad = np.pad(np.asarray(pos, dtype=np.float32), ((0, n_act_pad - n_atoms), (0, 0)))
    pos_m = jnp.take_along_axis(
        jnp.asarray(pos_pad[None, ...], dtype=jnp.float32),
        tp.perm[:, :, None],
        axis=1,
    )
    bonded = prepare_fused_bonded_buffers(1)

    def _eval():
        return pallas_bonded_and_tile_pairs_fused(
            pos_m,
            tp.q_m,
            tp.sig_m,
            tp.eps_m,
            tp.mask_m,
            tp.inv_perm,
            tp.pair_ti,
            tp.pair_tj,
            tp.excl_full_bits,
            tp.excl_14_bits,
            tp.n_valid_pairs,
            box,
            bonded,
            n_act=n_atoms,
            pme_alpha=0.34,
            cutoff=9.0,
            cutoff_elec=6.0,
            coulomb_constant=COULOMB_CONSTANT,
            include_pme_excl_erf=True,
            pair_chunk_mask=tp.pair_chunk_mask,
            return_forces=True,
        )

    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "0")
    e_ref, f_ref = _eval()

    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "1")
    assert ffi_enabled()
    e_ffi, f_ffi = _eval()

    np.testing.assert_allclose(np.asarray(e_ffi), np.asarray(e_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_ffi), np.asarray(f_ref), rtol=1e-5, atol=1e-5)
