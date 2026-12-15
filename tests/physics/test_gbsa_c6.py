"""Focused parity and guardrail tests for Track C6 optimizations in ``pallas_gbsa_tile.py``."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.export import export_context
from prolix.physics.generalized_born import (
    GB_COULOMB_CONSTANT,
    SURFACE_TENSION,
    compute_ace_nonpolar_energy,
    compute_debye_kappa,
    compute_gb_energy,
)
from prolix.physics.pallas_bonded import _triton_gpu_available
from prolix.physics.pallas_gbsa_tile import (
    GBSATilePairList,
    _resolve_gbsa_tp_group,
    build_gbsa_tile_pair_list,
    gbsa_tile_reference,
    pallas_gbsa_tile,
)


def _make_system(
    n_atoms: int = 96,
    n_real: int = 89,
    seed: int = 123,
    *,
    zero_eps_frac: float = 0.0,
    two_clusters_sep: float | None = None,
):
    rng = np.random.default_rng(seed)
    side = math.ceil(n_atoms ** (1.0 / 3.0))
    coords = []
    for idx in range(n_atoms):
        ix = idx % side
        iy = (idx // side) % side
        iz = idx // (side * side)
        pt = [3.2 * ix, 3.2 * iy, 3.2 * iz]
        if two_clusters_sep is not None and idx >= n_atoms // 2:
            pt[0] += float(two_clusters_sep)
        coords.append(pt)
    pos = np.asarray(coords, dtype=np.float64) + rng.uniform(-0.3, 0.3, size=(n_atoms, 3))
    charges = rng.uniform(-0.6, 0.6, size=(n_atoms,))
    if n_real > 0:
        charges[:n_real] -= np.mean(charges[:n_real])
    radii = rng.uniform(1.3, 1.95, size=(n_atoms,))
    scaled_radii = radii * rng.uniform(0.78, 0.88, size=(n_atoms,))
    sigmas = rng.uniform(2.7, 3.6, size=(n_atoms,))
    epsilons = rng.uniform(0.04, 0.18, size=(n_atoms,))
    if zero_eps_frac > 0.0:
        zero_mask = rng.random(size=(n_atoms,)) < zero_eps_frac
        epsilons[zero_mask] = 0.0
    mask = np.zeros((n_atoms,), dtype=np.int32)
    mask[:n_real] = 1

    idx_12_13 = np.asarray(
        [[i, i + 1] for i in range(0, min(n_real - 1, 60), 2)]
        + ([[0, 31], [31, min(63, n_real - 1)]] if n_real > 32 else []),
        dtype=np.int32,
    )
    idx_14 = np.asarray(
        [[i, i + 3] for i in range(0, min(n_real - 3, 54), 3)],
        dtype=np.int32,
    )
    return pos, charges, radii, scaled_radii, sigmas, epsilons, mask, idx_12_13, idx_14


def test_tp_group_resolution_and_row_major_tile_pair_ordering():
    """Verify auto tp_group selection (4..8) and row-major (ti, tj) ordering for i-tile caching."""
    assert _resolve_gbsa_tp_group(1, 3081, None) == 4
    assert _resolve_gbsa_tp_group(16, 3081, None) == 8
    assert _resolve_gbsa_tp_group(32, 3081, None) == 8
    assert _resolve_gbsa_tp_group(1, 10, 1) == 1
    assert _resolve_gbsa_tp_group(1, 10, 6) == 6

    pos, _q, _r, _sr, _sig, _eps, mask, i12, i14 = _make_system(n_atoms=130, n_real=128)
    tl_dense = build_gbsa_tile_pair_list(
        jnp.asarray(pos, dtype=jnp.float32),
        atom_mask=jnp.asarray(mask),
        idx_12_13=jnp.asarray(i12),
        idx_14=jnp.asarray(i14),
    )
    tp_dense = np.asarray(tl_dense.tile_pairs)
    assert tp_dense.shape == (10, 2)  # 4 tiles -> 4*5/2 = 10 pairs
    # Consecutive pairs should be row-major (ti, tj)
    assert list(map(tuple, tp_dense.tolist())) == [
        (ti, tj) for ti in range(4) for tj in range(ti, 4)
    ]

    tl_cut = build_gbsa_tile_pair_list(
        jnp.asarray(pos, dtype=jnp.float32),
        atom_mask=jnp.asarray(mask),
        cutoff=14.0,
        use_morton=True,
    )
    tp_cut = np.asarray(tl_cut.tile_pairs)
    # Valid pairs must be sorted non-decreasing in ti, then tj
    for k in range(1, tp_cut.shape[0]):
        assert (tp_cut[k, 0], tp_cut[k, 1]) > (tp_cut[k - 1, 0], tp_cut[k - 1, 1])


@pytest.mark.parametrize("tp_group", [1, 4, 8, None])
def test_tp_group_parity_and_six_param_vjp(tp_group: int | None):
    """Verify exact energy, forces, Born radii, and 6-param VJP across tp_group=1/4/8/auto."""
    pos, q, r, sr, sig, eps, mask, i12, i14 = _make_system(
        n_atoms=96, n_real=89, seed=17, zero_eps_frac=0.35
    )
    p32, q32, r32, sr32, sig32, eps32 = (
        jnp.asarray(x, dtype=jnp.float32) for x in (pos, q, r, sr, sig, eps)
    )
    m32 = jnp.asarray(mask, dtype=jnp.int32)
    kappa = compute_debye_kappa(0.15, solvent_dielectric=78.5, temperature_k=300.0)
    tl = build_gbsa_tile_pair_list(
        p32, atom_mask=m32, idx_12_13=jnp.asarray(i12), idx_14=jnp.asarray(i14)
    )

    e_pal, f_pal, br_pal = pallas_gbsa_tile(
        p32, q32, r32, sr32, sig32, eps32,
        tl,
        atom_mask=m32,
        kappa=kappa,
        softcore_lambda=0.85,
        return_forces=True,
        interpret=True,
        tp_group=tp_group,
    )
    e_ref, f_ref, br_ref = gbsa_tile_reference(
        p32, q32, r32, sr32, sig32, eps32,
        tl,
        atom_mask=m32,
        kappa=kappa,
        softcore_lambda=0.85,
        return_forces=True,
    )
    np.testing.assert_allclose(float(e_pal), float(e_ref), rtol=5e-5, atol=5e-4)
    np.testing.assert_allclose(f_pal, f_ref, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(br_pal[:89], br_ref[:89], rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(f_pal[89:], 0.0, atol=1e-7)

    def _loss_pal(p_, q_, r_, sr_, sg_, ep_):
        return pallas_gbsa_tile(
            p_, q_, r_, sr_, sg_, ep_, tl,
            atom_mask=m32,
            kappa=kappa,
            softcore_lambda=0.85,
            interpret=True,
            tp_group=tp_group,
        )

    def _loss_ref(p_, q_, r_, sr_, sg_, ep_):
        return gbsa_tile_reference(
            p_, q_, r_, sr_, sg_, ep_, tl,
            atom_mask=m32,
            kappa=kappa,
            softcore_lambda=0.85,
            return_forces=False,
        )

    g_pal = jax.grad(_loss_pal, argnums=(0, 1, 2, 3, 4, 5))(p32, q32, r32, sr32, sig32, eps32)
    g_ref = jax.grad(_loss_ref, argnums=(0, 1, 2, 3, 4, 5))(p32, q32, r32, sr32, sig32, eps32)
    for idx, (gp, gr) in enumerate(zip(g_pal, g_ref, strict=True)):
        assert np.all(np.isfinite(np.asarray(gp))), f"Non-finite gradient for arg {idx}"
        np.testing.assert_allclose(gp, gr, rtol=5e-4, atol=2e-3)

    # Zero-epsilon atoms must have exact zero dE/deps (no 0/0 NaNs from precomputed sq_eps)
    zero_eps_idx = np.asarray(eps) == 0.0
    assert np.any(zero_eps_idx)
    np.testing.assert_allclose(np.asarray(g_pal[5])[zero_eps_idx], 0.0, atol=1e-7)


def test_i_tile_cache_flush_on_shuffled_and_diagonal_striped_pairs():
    """Verify sti != cti reload+flush produces identical results on non-grouped pair orderings."""
    pos, q, r, sr, sig, eps, mask, i12, i14 = _make_system(n_atoms=100, n_real=95, seed=31)
    p32, q32, r32, sr32, sig32, eps32 = (
        jnp.asarray(x, dtype=jnp.float32) for x in (pos, q, r, sr, sig, eps)
    )
    m32 = jnp.asarray(mask, dtype=jnp.int32)
    tl_row = build_gbsa_tile_pair_list(
        p32, atom_mask=m32, idx_12_13=jnp.asarray(i12), idx_14=jnp.asarray(i14)
    )

    # Permute tile_pairs into diagonal-striped order so sti != cti on every step inside tp_group=4
    tp_np = np.asarray(tl_row.tile_pairs)
    diag_order = np.lexsort((tp_np[:, 0], tp_np[:, 1] - tp_np[:, 0]))
    tl_diag = GBSATilePairList(
        tile_pairs=jnp.asarray(tp_np[diag_order]),
        excl_full_mask=jnp.asarray(np.asarray(tl_row.excl_full_mask)[diag_order]),
        excl_14_mask=jnp.asarray(np.asarray(tl_row.excl_14_mask)[diag_order]),
        num_valid_pairs=tl_row.num_valid_pairs,
        scale_14_vdw=tl_row.scale_14_vdw,
        scale_14_elec=tl_row.scale_14_elec,
        pair_queue=tl_row.pair_queue,
        atom_queue=tl_row.atom_queue,
        is_batched=False,
    )

    e_row, f_row, br_row = pallas_gbsa_tile(
        p32, q32, r32, sr32, sig32, eps32, tl_row, atom_mask=m32, return_forces=True, interpret=True, tp_group=4
    )
    e_diag, f_diag, br_diag = pallas_gbsa_tile(
        p32, q32, r32, sr32, sig32, eps32, tl_diag, atom_mask=m32, return_forces=True, interpret=True, tp_group=4
    )
    np.testing.assert_allclose(float(e_diag), float(e_row), rtol=2e-5, atol=5e-4)
    np.testing.assert_allclose(f_diag, f_row, rtol=5e-5, atol=5e-4)
    np.testing.assert_allclose(br_diag, br_row, rtol=2e-5, atol=2e-5)

    g_row = jax.grad(
        lambda p_, q_, r_, sr_, sg_, ep_: pallas_gbsa_tile(
            p_, q_, r_, sr_, sg_, ep_, tl_row, atom_mask=m32, interpret=True, tp_group=4
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(p32, q32, r32, sr32, sig32, eps32)
    g_diag = jax.grad(
        lambda p_, q_, r_, sr_, sg_, ep_: pallas_gbsa_tile(
            p_, q_, r_, sr_, sg_, ep_, tl_diag, atom_mask=m32, interpret=True, tp_group=4
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(p32, q32, r32, sr32, sig32, eps32)
    for gr, gd in zip(g_row, g_diag, strict=True):
        np.testing.assert_allclose(gd, gr, rtol=1e-4, atol=1e-3)


def test_cutoff_skip_asymmetric_cutoffs_and_switch():
    """Exercise jnp.max(active) > 0 chunk skip on separated clusters with asymmetric cutoffs."""
    pos, q, r, sr, sig, eps, mask, i12, i14 = _make_system(
        n_atoms=64, n_real=64, seed=55, two_clusters_sep=35.0
    )
    p32, q32, r32, sr32, sig32, eps32 = (
        jnp.asarray(x, dtype=jnp.float32) for x in (pos, q, r, sr, sig, eps)
    )
    m32 = jnp.asarray(mask, dtype=jnp.int32)
    # Build dense tile list (includes cross-cluster pairs > 35 A apart) so cutoff skip triggers
    tl_all = build_gbsa_tile_pair_list(
        p32, atom_mask=m32, idx_12_13=jnp.asarray(i12), idx_14=jnp.asarray(i14)
    )

    for cutoff, born_cut, switch_dist in [
        (10.0, 10.0, 8.0),
        (8.0, 12.0, 6.5),
        (10.0, None, None),
    ]:
        e_p, f_p, br_p = pallas_gbsa_tile(
            p32, q32, r32, sr32, sig32, eps32,
            tl_all,
            atom_mask=m32,
            cutoff=cutoff,
            born_cutoff=born_cut,
            switch_dist=switch_dist,
            return_forces=True,
            interpret=True,
            tp_group=4,
        )
        e_r, f_r, br_r = gbsa_tile_reference(
            p32, q32, r32, sr32, sig32, eps32,
            tl_all,
            atom_mask=m32,
            cutoff=cutoff,
            born_cutoff=born_cut,
            switch_dist=switch_dist,
            return_forces=True,
        )
        np.testing.assert_allclose(float(e_p), float(e_r), rtol=5e-5, atol=5e-4)
        np.testing.assert_allclose(f_p, f_r, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(br_p, br_r, rtol=2e-5, atol=2e-5)

        gp = jax.grad(
            lambda p_, q_, r_, sr_, sg_, ep_, c=cutoff, bc=born_cut, sw=switch_dist: pallas_gbsa_tile(
                p_, q_, r_, sr_, sg_, ep_, tl_all,
                atom_mask=m32, cutoff=c, born_cutoff=bc, switch_dist=sw,
                interpret=True, tp_group=4,
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )(p32, q32, r32, sr32, sig32, eps32)
        gr = jax.grad(
            lambda p_, q_, r_, sr_, sg_, ep_, c=cutoff, bc=born_cut, sw=switch_dist: gbsa_tile_reference(
                p_, q_, r_, sr_, sg_, ep_, tl_all,
                atom_mask=m32, cutoff=c, born_cutoff=bc, switch_dist=sw,
                return_forces=False,
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )(p32, q32, r32, sr32, sig32, eps32)
        for a, b in zip(gp, gr, strict=True):
            np.testing.assert_allclose(a, b, rtol=5e-4, atol=2e-3)


def test_subterm_combinations_and_ragged_batch_with_empty_replica():
    """Verify all sub-term flag combinations and ragged batching (including 0-atom replica)."""
    pos, q, r, sr, sig, eps, mask, i12, i14 = _make_system(n_atoms=72, n_real=68, seed=71)
    p32, q32, r32, sr32, sig32, eps32 = (
        jnp.asarray(x, dtype=jnp.float32) for x in (pos, q, r, sr, sig, eps)
    )
    m32 = jnp.asarray(mask, dtype=jnp.int32)
    tl = build_gbsa_tile_pair_list(
        p32, atom_mask=m32, idx_12_13=jnp.asarray(i12), idx_14=jnp.asarray(i14)
    )

    combos = [
        (True, True, False, False),
        (False, False, True, False),
        (False, False, False, True),
        (True, False, True, False),
        (True, True, True, True),
    ]
    for inc_gb, inc_ace, inc_coul, inc_lj in combos:
        e_p, f_p, _ = pallas_gbsa_tile(
            p32, q32, r32, sr32, sig32, eps32,
            tl,
            atom_mask=m32,
            include_gb=inc_gb,
            include_ace=inc_ace,
            include_coulomb=inc_coul,
            include_lj=inc_lj,
            return_forces=True,
            interpret=True,
            tp_group=4,
        )
        e_only = pallas_gbsa_tile(
            p32, q32, r32, sr32, sig32, eps32,
            tl,
            atom_mask=m32,
            include_gb=inc_gb,
            include_ace=inc_ace,
            include_coulomb=inc_coul,
            include_lj=inc_lj,
            return_forces=False,
            interpret=True,
            tp_group=4,
        )
        e_r, f_r, _ = gbsa_tile_reference(
            p32, q32, r32, sr32, sig32, eps32,
            tl,
            atom_mask=m32,
            include_gb=inc_gb,
            include_ace=inc_ace,
            include_coulomb=inc_coul,
            include_lj=inc_lj,
            return_forces=True,
        )
        np.testing.assert_allclose(float(e_p), float(e_r), rtol=5e-5, atol=5e-4)
        np.testing.assert_allclose(float(e_only), float(e_r), rtol=5e-5, atol=5e-4)
        np.testing.assert_allclose(f_p, f_r, rtol=1e-4, atol=1e-3)

    # Ragged batch with [0, 20, 68] real atoms in bucket N=72
    n_reals = [0, 20, 68]
    pos_b = np.stack([pos + 0.05 * b for b in range(3)], axis=0).astype(np.float32)
    msk_b = np.zeros((3, 72), dtype=np.int32)
    for b, nr in enumerate(n_reals):
        msk_b[b, :nr] = 1
    tl_rag = build_gbsa_tile_pair_list(
        jnp.asarray(pos_b), atom_mask=jnp.asarray(msk_b), n_real_per_replica=n_reals
    )
    e_rag, f_rag, _ = pallas_gbsa_tile(
        jnp.asarray(pos_b),
        q32, r32, sr32, sig32, eps32,
        tl_rag,
        atom_mask=jnp.asarray(msk_b),
        return_forces=True,
        interpret=True,
        tp_group=8,
    )
    e_rag_ref, f_rag_ref, _ = gbsa_tile_reference(
        jnp.asarray(pos_b),
        q32, r32, sr32, sig32, eps32,
        tl_rag,
        atom_mask=jnp.asarray(msk_b),
        return_forces=True,
    )
    np.testing.assert_allclose(float(e_rag[0]), 0.0, atol=1e-7)
    np.testing.assert_allclose(f_rag[0], 0.0, atol=1e-7)
    np.testing.assert_allclose(e_rag, e_rag_ref, rtol=5e-5, atol=5e-4)
    np.testing.assert_allclose(f_rag, f_rag_ref, rtol=1e-4, atol=1e-3)


def test_obc2_ace_constants_and_export_stablehlo_guardrail():
    """Verify exact OBC2/ACE constants and zero Pallas/Triton custom_calls in StableHLO export."""
    assert math.isclose(SURFACE_TENSION, 0.0054, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(GB_COULOMB_CONSTANT, 332.06371329919216, rel_tol=0.0, abs_tol=1e-12)

    pos, q, r, sr, sig, eps, mask, i12, i14 = _make_system(n_atoms=40, n_real=37, seed=19)
    p32, q32, r32, sr32, sig32, eps32 = (
        jnp.asarray(x, dtype=jnp.float32) for x in (pos, q, r, sr, sig, eps)
    )
    m32 = jnp.asarray(mask, dtype=jnp.int32)
    tl = build_gbsa_tile_pair_list(
        p32, atom_mask=m32, idx_12_13=jnp.asarray(i12), idx_14=jnp.asarray(i14)
    )

    # Exact OBC2 + ACE parity with dielectric_offset=0.09, sigma_np=0.0054
    e_gb_p, f_gb_p, br_p = pallas_gbsa_tile(
        p32, q32, r32, sr32, sig32, eps32,
        tl,
        atom_mask=m32,
        dielectric_offset=0.09,
        surface_tension=0.0054,
        include_coulomb=False,
        include_lj=False,
        return_forces=True,
        interpret=True,
        tp_group=4,
    )
    e_gb_ref, br_ref = compute_gb_energy(
        p32, q32, r32, mask=m32 > 0, scaled_radii=sr32, dielectric_offset=0.09
    )
    e_ace_ref = jnp.sum(compute_ace_nonpolar_energy(r32, br_ref, mask=m32 > 0, surface_tension=0.0054))
    np.testing.assert_allclose(float(e_gb_p), float(e_gb_ref + e_ace_ref), rtol=5e-5, atol=5e-4)
    np.testing.assert_allclose(br_p[:37], br_ref[:37], rtol=2e-5, atol=2e-5)
    assert np.all(np.isfinite(np.asarray(f_gb_p)))

    # StableHLO export guardrail for both energy and grad
    def _export_fn(p_, q_, r_, sr_, sg_, ep_):
        return jax.value_and_grad(
            lambda x0, x1, x2, x3, x4, x5: pallas_gbsa_tile(
                x0, x1, x2, x3, x4, x5, tl, atom_mask=m32, tp_group=4
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )(p_, q_, r_, sr_, sg_, ep_)

    with export_context():
        lowered_txt = jax.jit(_export_fn).lower(p32, q32, r32, sr32, sig32, eps32).as_text()
        exported = jax.export.export(jax.jit(_export_fn))(
            *(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in (p32, q32, r32, sr32, sig32, eps32))
        )
    mlir_body = "\n".join(
        line for line in str(exported.mlir_module()).splitlines() if not line.lstrip().startswith("#loc")
    )
    for txt in (lowered_txt, mlir_body):
        low = txt.lower()
        assert "custom_call" not in low, "Unexpected custom_call in portable StableHLO"
        for forbidden in ("triton", "pallas", "mosaic", "tpu_custom_call", "xla.gpu"):
            assert forbidden not in low, f"Forbidden target {forbidden!r} in StableHLO MLIR"


def test_c6_source_and_triton_guardrails():
    """Verify C6 structural invariants: zero (4,8) j-accumulators, precomputed sq_eps, Triton hygiene."""
    src_path = Path(__file__).resolve().parents[2] / "src" / "prolix" / "physics" / "pallas_gbsa_tile.py"
    src = src_path.read_text(encoding="utf-8")

    # 1. No (4, 8) live j-accumulators (row_idx4 / z4x8 / acc_j_4x8)
    for legacy_tok in ("row_idx4", "z4x8", "acc_j_4x8", "dedb_j4", "fxj4", "grj4"):
        assert legacy_tok not in src, f"Legacy (4, 8) j-accumulator token {legacy_tok!r} still present"

    # 2. Precomputed sq_eps_flat & cutoff skip & i-tile caching present
    assert "sq_eps_flat = jnp.sqrt" in src
    assert "jnp.sqrt(eps_p" not in src
    assert "sti != cti0" in src
    assert "jnp.max(active_pre.astype(jnp.int32)) > 0" in src
    assert 'resolve_pallas_compiler_params("megakernel")' in src

    # 3. AST check: zero unary `-` applied directly to jnp.asarray(...) inside Pallas kernels
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Call):
                func = node.operand.func
                if isinstance(func, ast.Attribute) and func.attr == "asarray":
                    pytest.fail(f"Forbidden unary -jnp.asarray(...) at line {node.lineno}")


@pytest.mark.skipif(not _triton_gpu_available(), reason="No Triton GPU available")
def test_gpu_triton_lowering_and_parity():
    """Verify real Triton GPU lowering (interpret=False) with tp_group=4 and tp_group=8."""
    pos, q, r, sr, sig, eps, mask, i12, i14 = _make_system(
        n_atoms=96, n_real=89, seed=101, zero_eps_frac=0.3
    )
    p32, q32, r32, sr32, sig32, eps32 = (
        jnp.asarray(x, dtype=jnp.float32) for x in (pos, q, r, sr, sig, eps)
    )
    m32 = jnp.asarray(mask, dtype=jnp.int32)
    tl = build_gbsa_tile_pair_list(
        p32, atom_mask=m32, idx_12_13=jnp.asarray(i12), idx_14=jnp.asarray(i14)
    )
    e_ref, f_ref, br_ref = gbsa_tile_reference(
        p32, q32, r32, sr32, sig32, eps32, tl, atom_mask=m32, return_forces=True
    )
    for grp in (4, 8):
        e_g, f_g, br_g = pallas_gbsa_tile(
            p32, q32, r32, sr32, sig32, eps32, tl, atom_mask=m32, return_forces=True, interpret=False, tp_group=grp
        )
        np.testing.assert_allclose(float(e_g), float(e_ref), rtol=5e-5, atol=5e-4)
        np.testing.assert_allclose(f_g, f_ref, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(br_g[:89], br_ref[:89], rtol=2e-5, atol=2e-5)
