"""Focused unit tests for EnsemblePlan Morton skin resolution, selective NL rebuild, and CMM handling.

Covers Track B3 improvements in ``src/prolix/api/ensemble_plan.py``:
1. Removal of the ``eff_skin = max(..., 2.0)`` hard floor:
   - Explicit ``NeighborListConfig.skin`` is respected with a ``0.5 A`` safety lower bound.
   - Default (``nb_cfg is None`` or legacy-synthesized ``nonbonded=None``) selects
     ``1.5 A`` for ``cutoff <= 7.5 A`` and ``2.0 A`` for ``cutoff > 7.5 A``.
2. Per-replica selective Morton tile-pair rebuild:
   - ``step_i == 0`` skips displacement check and rebuild.
   - ``1 <= n_dirty <= sparse_rebuild_max`` rebuilds only dirty replicas (``B_sub == 1``).
   - ``n_dirty > sparse_rebuild_max`` uses a single vectorized full-batch rebuild (``B_sub == B``).
   - Zero missed pairs and exact force/trajectory parity across both sparse and full rebuilds,
     including ``mixed`` precision and triclinic boxes.
3. ``cmm_frequency`` handling:
   - ``cmm_frequency=0`` emits zero COM-removal ops or ``lax.cond`` branches.
   - ``cmm_frequency=1`` removes COM momentum unconditionally (no extra ``lax.cond``).
   - ``cmm_frequency > 1`` removes COM momentum on cadence crossings.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.api import ensemble_plan as ep_mod
from prolix.api.ensemble_plan import (
    _SINGLE_INFERENCE_CACHE,
    _STACKED_INFERENCE_CACHE,
    EnsemblePlan,
    _morton_sparse_rebuild_max,
    _resolve_morton_eff_skin,
)
from prolix.knob_surface import KnobSurface, NonbondedControls, ThermostatControls
from prolix.physics import neighbor_list as nl_mod
from prolix.physics.nonbonded_config import (
    NeighborListConfig,
    NonbondedConfig,
    NonbondedEngine,
)
from prolix.physics.pallas_tile_pairs import MortonTilePairState
from prolix.physics.system import make_bundle_from_system
from prolix.typing import PhysicsSystem


def _make_test_bundle(
    *,
    cutoff: float = 7.0,
    box_len: float = 24.0,
    triclinic: bool = False,
    dtype=jnp.float32,
    seed: int = 0,
):
    """Build a compact periodic solute + 2 rigid TIP3P waters bundle."""
    rng = np.random.default_rng(seed)
    n_atoms = 12
    if triclinic:
        box = jnp.array(
            [[box_len, 0.0, 0.0], [1.5, box_len, 0.0], [0.5, 0.8, box_len]],
            dtype=dtype,
        )
    else:
        box = jnp.array([box_len, box_len, box_len], dtype=dtype)

    solute_pos = np.array(
        [
            [4.0, 5.0, 5.0],
            [5.5, 5.0, 5.0],
            [6.2, 6.3, 5.0],
            [7.7, 6.3, 5.2],
            [8.4, 7.6, 5.5],
            [9.9, 7.6, 5.5],
        ],
        dtype=np.float64,
    ) + rng.normal(scale=0.02, size=(6, 3))
    w1 = np.array(
        [[12.0, 12.0, 12.0], [12.9572, 12.0, 12.0], [11.76, 12.926, 12.0]],
        dtype=np.float64,
    )
    w2 = np.array(
        [[16.0, 15.0, 14.0], [16.9572, 15.0, 14.0], [15.76, 15.926, 14.0]],
        dtype=np.float64,
    )
    pos = jnp.asarray(np.vstack([solute_pos, w1, w2]), dtype=dtype)

    charges = jnp.array(
        [0.15, -0.15, 0.20, -0.20, 0.10, -0.10, -0.834, 0.417, 0.417, -0.834, 0.417, 0.417],
        dtype=dtype,
    )
    sigmas = jnp.array(
        [3.4, 3.2, 3.3, 3.1, 3.4, 3.0, 3.1507, 1.0, 1.0, 3.1507, 1.0, 1.0],
        dtype=dtype,
    )
    epsilons = jnp.array(
        [0.10, 0.08, 0.12, 0.09, 0.11, 0.07, 0.1521, 0.0, 0.0, 0.1521, 0.0, 0.0],
        dtype=dtype,
    )
    masses = jnp.array(
        [12.01, 14.01, 12.01, 16.00, 12.01, 1.008, 15.999, 1.008, 1.008, 15.999, 1.008, 1.008],
        dtype=dtype,
    )
    bonds = jnp.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]], dtype=jnp.int32)
    bond_params = jnp.array(
        [[1.50, 300.0], [1.50, 310.0], [1.52, 290.0], [1.49, 305.0], [1.50, 300.0]],
        dtype=dtype,
    )
    angles = jnp.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]], dtype=jnp.int32)
    angle_params = jnp.array(
        [[1.91, 55.0], [1.93, 60.0], [1.90, 50.0], [1.92, 58.0]],
        dtype=dtype,
    )
    dihedrals = jnp.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]], dtype=jnp.int32)
    dihedral_params = jnp.array(
        [[2.0, 0.0, 1.2], [3.0, 3.14159265, 0.8], [1.0, 0.5, 1.5]],
        dtype=dtype,
    )
    water_indices = jnp.array([[6, 7, 8], [9, 10, 11]], dtype=jnp.int32)
    excl_spec = nl_mod.ExclusionSpec(
        n_atoms=n_atoms,
        idx_12_13=jnp.array(
            [
                [0, 1], [1, 2], [2, 3], [3, 4], [4, 5],
                [0, 2], [1, 3], [2, 4], [3, 5],
                [6, 7], [6, 8], [7, 8], [9, 10], [9, 11], [10, 11],
            ],
            dtype=jnp.int32,
        ),
        idx_14=jnp.array([[0, 3], [1, 4], [2, 5]], dtype=jnp.int32),
        scale_14_elec=0.83333333,
        scale_14_vdw=0.5,
        exception_pairs=jnp.zeros((0, 2), dtype=jnp.int32),
        exception_sigmas=jnp.zeros((0,), dtype=dtype),
        exception_epsilons=jnp.zeros((0,), dtype=dtype),
        exception_chargeprods=jnp.zeros((0,), dtype=dtype),
    )
    sys = PhysicsSystem.from_dict(
        {
            "charges": charges,
            "sigmas": sigmas,
            "epsilons": epsilons,
            "masses": masses,
            "bonds": bonds,
            "bond_params": bond_params,
            "angles": angles,
            "angle_params": angle_params,
            "dihedrals": dihedrals,
            "dihedral_params": dihedral_params,
            "impropers": jnp.zeros((0, 4), dtype=jnp.int32),
            "improper_params": jnp.zeros((0, 3), dtype=dtype),
        },
        positions=pos,
        box_size=box,
        cutoff_distance=cutoff,
    ).replace(
        water_indices=water_indices,
        water_mask=jnp.ones(2, dtype=bool),
        pme_alpha=0.34,
    )
    return make_bundle_from_system(sys, boundary_condition="periodic", exclusion_spec=excl_spec)


def _with_ref_positions(tp: MortonTilePairState, ref_positions: jax.Array) -> MortonTilePairState:
    """Return a shallow copy of ``MortonTilePairState`` with updated ``ref_positions``."""
    return MortonTilePairState(
        perm=tp.perm,
        inv_perm=tp.inv_perm,
        q_m=tp.q_m,
        sig_m=tp.sig_m,
        eps_m=tp.eps_m,
        mask_m=tp.mask_m,
        pair_ti=tp.pair_ti,
        pair_tj=tp.pair_tj,
        excl_full_bits=tp.excl_full_bits,
        excl_14_bits=tp.excl_14_bits,
        n_valid_pairs=tp.n_valid_pairs,
        ref_positions=ref_positions,
        n_act=tp.n_act,
        n_act_blocks=tp.n_act_blocks,
        max_pairs=tp.max_pairs,
        pair_chunk_mask=tp.pair_chunk_mask,
        sig_half_m=tp.sig_half_m,
        sq_eps_m=tp.sq_eps_m,
    )


def _count_cond_ops(jaxpr) -> int:
    """Recursively count ``cond`` and ``switch`` primitives in a ClosedJaxpr."""
    total = 0
    for eqn in jaxpr.jaxpr.eqns:
        if eqn.primitive.name == "cond":
            total += 1
        for val in eqn.params.values():
            if hasattr(val, "jaxpr"):
                total += _count_cond_ops(val)
            elif isinstance(val, tuple):
                for item in val:
                    if hasattr(item, "jaxpr"):
                        total += _count_cond_ops(item)
    return total


@pytest.mark.fast
def test_resolve_morton_eff_skin_respects_explicit_and_cutoff_defaults():
    """Verify explicit skin, 0.5 A floor, and cutoff-aware defaults (1.5 A <= 7.5 A, 2.0 A > 7.5 A)."""
    # Defaults when nb_cfg is None
    assert math.isclose(_resolve_morton_eff_skin(7.0, None), 1.5, rel_tol=1e-12)
    assert math.isclose(_resolve_morton_eff_skin(7.5, None), 1.5, rel_tol=1e-12)
    assert math.isclose(_resolve_morton_eff_skin(8.0, None), 2.0, rel_tol=1e-12)
    assert math.isclose(_resolve_morton_eff_skin(9.0, None), 2.0, rel_tol=1e-12)

    # Legacy auto-synthesized nb_cfg (explicit_nb_cfg=False) uses cutoff-aware default, not 0.5 A
    legacy_7 = NonbondedConfig(
        engine=NonbondedEngine.NEIGHBOR_LIST,
        neighbor_list=NeighborListConfig(cutoff=7.0, skin=0.5),
    )
    legacy_9 = NonbondedConfig(
        engine=NonbondedEngine.NEIGHBOR_LIST,
        neighbor_list=NeighborListConfig(cutoff=9.0, skin=0.5),
    )
    assert math.isclose(_resolve_morton_eff_skin(7.0, legacy_7, explicit_nb_cfg=False), 1.5, rel_tol=1e-12)
    assert math.isclose(_resolve_morton_eff_skin(9.0, legacy_9, explicit_nb_cfg=False), 2.0, rel_tol=1e-12)

    # Explicit NeighborListConfig.skin is respected without a 2.0 A hard floor
    for req_skin, expected in [(0.0, 0.5), (0.2, 0.5), (0.5, 0.5), (1.0, 1.0), (1.2, 1.2), (1.5, 1.5), (2.5, 2.5)]:
        cfg = NonbondedConfig(
            engine=NonbondedEngine.NEIGHBOR_LIST,
            neighbor_list=NeighborListConfig(cutoff=7.0, skin=req_skin),
        )
        assert math.isclose(
            _resolve_morton_eff_skin(7.0, cfg, explicit_nb_cfg=True), expected, rel_tol=1e-12
        )

    # Invalid negative or non-finite skin raises ValueError
    for bad_skin in (-0.1, float("nan"), float("inf")):
        cfg_bad = NonbondedConfig(
            engine=NonbondedEngine.NEIGHBOR_LIST,
            neighbor_list=NeighborListConfig(cutoff=7.0, skin=bad_skin),
        )
        with pytest.raises(ValueError, match="skin"):
            _resolve_morton_eff_skin(7.0, cfg_bad, explicit_nb_cfg=True)


@pytest.mark.fast
def test_ensemble_plan_runner_uses_explicit_and_default_skin():
    """Verify _build_morton_soa_runner and EnsemblePlan.run wire explicit & cutoff-aware eff_skin."""
    _SINGLE_INFERENCE_CACHE.clear()
    _STACKED_INFERENCE_CACHE.clear()

    bun7 = _make_test_bundle(cutoff=7.0, seed=1)
    bun9 = _make_test_bundle(cutoff=9.0, seed=2)

    ks7 = KnobSurface(
        nonbonded=NonbondedControls(
            nonbonded_method="prolate_pme",
            cutoff_angstrom=7.0,
            pme_grid_dims=(8, 8, 8),
            pme_order=3,
        ),
        thermostat=ThermostatControls(cmm_frequency=0),
    )
    ks9 = KnobSurface(
        nonbonded=NonbondedControls(
            nonbonded_method="pme",
            cutoff_angstrom=9.0,
            pme_grid_dims=(8, 8, 8),
            pme_order=4,
        ),
        thermostat=ThermostatControls(cmm_frequency=0),
    )
    plan7 = EnsemblePlan.from_bundle(
        bun7,
        use_pallas=True,
        use_pallas_pme=True,
        nonbonded_engine="morton_tile_pairs",
        precision="single",
        knob_surface=ks7,
    )
    entry7_def = plan7._build_morton_soa_runner(
        [bun7], integration_prefix=None, gamma=1.0, nl_update_every=10, nb_cfg=None
    )
    assert math.isclose(entry7_def["eff_skin"], 1.5, rel_tol=1e-12)

    nb_12 = NonbondedConfig(
        engine=NonbondedEngine.NEIGHBOR_LIST,
        neighbor_list=NeighborListConfig(cutoff=7.0, skin=1.2),
    )
    entry7_exp = plan7._build_morton_soa_runner(
        [bun7], integration_prefix=None, gamma=1.0, nl_update_every=10, nb_cfg=nb_12
    )
    assert math.isclose(entry7_exp["eff_skin"], 1.2, rel_tol=1e-12)

    plan9 = EnsemblePlan.from_bundle(
        bun9,
        use_pallas=True,
        use_pallas_pme=True,
        nonbonded_engine="morton_tile_pairs",
        precision="single",
        knob_surface=ks9,
        cmm_frequency=0,
    )
    entry9_def = plan9._build_morton_soa_runner(
        [bun9], integration_prefix=None, gamma=1.0, nl_update_every=10, nb_cfg=None
    )
    assert math.isclose(entry9_def["eff_skin"], 2.0, rel_tol=1e-12)

    # Through EnsemblePlan.run: nonbonded=None -> 1.5 A for 7 A cutoff; explicit nonbonded -> 1.2 A
    plan7.run(
        n_steps=2,
        dt=1.0,
        kT=0.596,
        gamma=1.0,
        seed=0,
        run_mode="inference",
        use_neighbor_list=True,
        nl_update_every=2,
        nonbonded_engine="morton_tile_pairs",
    )
    plan7.run(
        n_steps=2,
        dt=1.0,
        kT=0.596,
        gamma=1.0,
        seed=0,
        run_mode="inference",
        nonbonded=nb_12,
        nonbonded_engine="morton_tile_pairs",
    )
    cached_skins = sorted(v["eff_skin"] for v in _SINGLE_INFERENCE_CACHE.values() if "eff_skin" in v)
    assert any(math.isclose(s, 1.5, rel_tol=1e-12) for s in cached_skins)
    assert any(math.isclose(s, 1.2, rel_tol=1e-12) for s in cached_skins)


@pytest.mark.fast
def test_morton_selective_sparse_vs_full_rebuild_and_zero_missed_pairs(monkeypatch):
    """Verify step_i==0 skips rebuild, 1 dirty replica triggers B_sub=1 sparse rebuild, >sparse_max triggers full B rebuild."""
    assert _morton_sparse_rebuild_max(1) == 0
    assert _morton_sparse_rebuild_max(4) == 1
    assert _morton_sparse_rebuild_max(16) == 4
    assert _morton_sparse_rebuild_max(64) == 4

    B = 4
    bun = _make_test_bundle(cutoff=7.0, seed=11)
    bundles = [bun for _ in range(B)]
    nb_cfg = NonbondedConfig(
        engine=NonbondedEngine.NEIGHBOR_LIST,
        neighbor_list=NeighborListConfig(cutoff=7.0, skin=0.6),
    )

    orig_build = ep_mod.pallas_build_morton_tile_pairs_gpu
    rebuild_batch_sizes: list[int] = []

    def _recording_build(pos, *args, **kwargs):
        b_sz = 1 if pos.ndim == 2 else int(pos.shape[0])
        res = orig_build(pos, *args, **kwargs)
        jax.experimental.io_callback(
            lambda b_val: rebuild_batch_sizes.append(int(np.asarray(b_val))),
            None,
            jnp.int32(b_sz),
            ordered=True,
        )
        return res

    monkeypatch.setattr(ep_mod, "pallas_build_morton_tile_pairs_gpu", _recording_build)

    ks_fast = KnobSurface(
        nonbonded=NonbondedControls(
            nonbonded_method="pme",
            cutoff_angstrom=7.0,
            pme_grid_dims=(8, 8, 8),
            pme_order=4,
        ),
        thermostat=ThermostatControls(cmm_frequency=0),
    )
    plan = EnsemblePlan.from_bundles(
        bundles,
        use_pallas=True,
        use_pallas_pme=True,
        nonbonded_engine="morton_tile_pairs",
        precision="single",
        knob_surface=ks_fast,
        cmm_frequency=0,
    )
    entry = plan._build_morton_soa_runner(
        bundles, integration_prefix=None, gamma=0.0, nl_update_every=2, nb_cfg=nb_cfg
    )
    assert entry["sparse_rebuild_max"] == 1
    assert math.isclose(entry["eff_skin"], 0.6, rel_tol=1e-12)
    # Initial tp0 construction ran once with B=4
    assert rebuild_batch_sizes == [4]

    seeds = jnp.arange(B, dtype=jnp.uint32) + jnp.uint32(7)
    dt_akma = jnp.asarray(0.5 / 48.88821291839, dtype=jnp.float32)
    kT_zero = jnp.asarray(0.0, dtype=jnp.float32)
    tp0 = entry["tp0"]

    # Case 1: Single chunk (n_steps=2, nl_update_every=2) with large fake drift in tp0.ref_positions ->
    # step_i==0 MUST skip check/rebuild completely!
    tp_dirty_all = _with_ref_positions(
        tp0, tp0.ref_positions + jnp.asarray(1.0, dtype=tp0.ref_positions.dtype)
    )
    rebuild_batch_sizes.clear()
    entry["jit_run"](
        seeds, jnp.int32(2), dt_akma, kT_zero, tp_dirty_all,
        entry["fx_m0"], entry["fy_m0"], entry["fz_m0"],
        entry["box_init_b"], entry["G_init"], entry["G6_init"],
    )[0].block_until_ready()
    assert rebuild_batch_sizes == [], f"Expected 0 rebuilds on step_i==0, got {rebuild_batch_sizes}"

    # Case 2: Two chunks (n_steps=4, nl_update_every=2), ONLY replica 2 exceeds half_skin (0.3 A) ->
    # MUST trigger sparse rebuild with B_sub=1!
    ref_one = tp0.ref_positions.at[2, 0, 0].add(jnp.asarray(0.8, dtype=tp0.ref_positions.dtype))
    tp_one_dirty = _with_ref_positions(tp0, ref_one)
    rebuild_batch_sizes.clear()
    pos_sparse, mom_sparse, _ = entry["jit_run"](
        seeds, jnp.int32(4), dt_akma, kT_zero, tp_one_dirty,
        entry["fx_m0"], entry["fy_m0"], entry["fz_m0"],
        entry["box_init_b"], entry["G_init"], entry["G6_init"],
    )
    pos_sparse.block_until_ready()
    assert rebuild_batch_sizes == [1], f"Expected single B=1 sparse rebuild, got {rebuild_batch_sizes}"

    # Case 3: Two chunks (n_steps=4, nl_update_every=2), ALL 4 replicas exceed half_skin ->
    # n_dirty=4 > sparse_reb_max=1 MUST trigger vectorized full-batch rebuild with B_sub=4!
    rebuild_batch_sizes.clear()
    pos_full, mom_full, _ = entry["jit_run"](
        seeds, jnp.int32(4), dt_akma, kT_zero, tp_dirty_all,
        entry["fx_m0"], entry["fy_m0"], entry["fz_m0"],
        entry["box_init_b"], entry["G_init"], entry["G6_init"],
    )
    pos_full.block_until_ready()
    assert rebuild_batch_sizes == [4], f"Expected vectorized B=4 full rebuild, got {rebuild_batch_sizes}"

    # Parity & zero-missed-pairs check: sparse rebuild trajectory matches full rebuild trajectory!
    np.testing.assert_allclose(np.asarray(pos_sparse), np.asarray(pos_full), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(mom_sparse), np.asarray(mom_full), atol=1e-4, rtol=1e-4)

    # Also verify forces evaluated at final coordinates using a fresh full tile-pair build match
    # both wide-skin (2.0 A) and tight-skin (0.6 A) builds with zero missed pairs!
    N = int(entry["N"])
    n_act = int(entry["n_act"])
    n_act_pad = int(entry["n_act_pad"])
    pad_tail = n_act_pad - n_act
    dedup_excl = ep_mod.precompute_dedup_excl_edges(
        bun.excl_dense_indices, bun.excl_dense_scales_vdw, bun.excl_dense_scales_elec, n_act
    )
    q_b = jnp.stack([bun.charges[:N].astype(jnp.float32) for _ in range(B)], axis=0)
    sig_b = jnp.stack([bun.sigmas[:N].astype(jnp.float32) for _ in range(B)], axis=0)
    eps_b = jnp.stack([bun.epsilons[:N].astype(jnp.float32) for _ in range(B)], axis=0)
    am_b = jnp.stack([bun.atom_mask[:N].astype(jnp.bool_) for _ in range(B)], axis=0)

    def _eval_orig_forces(skin_val: float) -> np.ndarray:
        tp_chk = orig_build(
            pos_sparse, q_b, sig_b, eps_b, am_b, entry["box_init_b"], dedup_excl,
            n_act=n_act, max_pairs=entry["max_pairs"], cutoff=7.0, skin=skin_val,
            host_min_box=24.0, is_triclinic=False, interpret=(jax.default_backend() == "cpu"),
        )
        p_ap = pos_sparse[:, :n_act, :].astype(jnp.float32)
        if pad_tail > 0:
            p_ap = jnp.pad(p_ap, ((0, 0), (0, pad_tail), (0, 0)))
        pm = jnp.take_along_axis(p_ap, tp_chk.perm[:, :, None], axis=1)
        _, fx_m, fy_m, fz_m = entry["eval_morton_forces"](
            pm[:, :, 0].reshape(B * n_act_pad),
            pm[:, :, 1].reshape(B * n_act_pad),
            pm[:, :, 2].reshape(B * n_act_pad),
            tp_chk, entry["box_init_b"], entry["G_init"], entry["G6_init"], False,
        )
        f_m = jnp.stack(
            [fx_m.reshape(B, n_act_pad), fy_m.reshape(B, n_act_pad), fz_m.reshape(B, n_act_pad)],
            axis=-1,
        )
        return np.asarray(jnp.take_along_axis(f_m, tp_chk.inv_perm[:, :n_act, None], axis=1))

    f_tight = _eval_orig_forces(0.6)
    f_wide = _eval_orig_forces(2.0)
    np.testing.assert_allclose(f_tight, f_wide, atol=1e-5, rtol=1e-5)


@pytest.mark.fast
@pytest.mark.parametrize("triclinic", [False, True])
def test_morton_sparse_rebuild_mixed_precision_and_triclinic(triclinic: bool):
    """Verify sparse per-replica rebuild works cleanly in mixed precision (f64 state) and triclinic boxes."""
    prev_x64 = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        B = 4
        bun = _make_test_bundle(cutoff=7.0, triclinic=triclinic, dtype=jnp.float64, seed=23)
        bundles = [bun for _ in range(B)]
        nb_cfg = NonbondedConfig(
            engine=NonbondedEngine.NEIGHBOR_LIST,
            neighbor_list=NeighborListConfig(cutoff=7.0, skin=0.8),
        )
        ks_mix = KnobSurface(
            nonbonded=NonbondedControls(
                nonbonded_method="pme",
                cutoff_angstrom=7.0,
                pme_grid_dims=(8, 8, 8),
                pme_order=4,
            ),
            thermostat=ThermostatControls(cmm_frequency=0),
        )
        plan = EnsemblePlan.from_bundles(
            bundles,
            use_pallas=True,
            use_pallas_pme=True,
            nonbonded_engine="morton_tile_pairs",
            precision="mixed",
            knob_surface=ks_mix,
            cmm_frequency=0,
        )
        entry = plan._build_morton_soa_runner(
            bundles, integration_prefix=None, gamma=1.0, nl_update_every=2, nb_cfg=nb_cfg
        )
        assert entry["state_dtype"] == jnp.float64
        assert entry["is_triclinic"] is triclinic
        assert math.isclose(entry["eff_skin"], 0.8, rel_tol=1e-12)

        tp0 = entry["tp0"]
        ref_one = tp0.ref_positions.at[1, 0, 0].add(jnp.asarray(1.0, dtype=jnp.float64))
        tp_one = _with_ref_positions(tp0, ref_one)
        tp_all = _with_ref_positions(tp0, tp0.ref_positions + jnp.asarray(1.0, dtype=jnp.float64))

        seeds = jnp.arange(B, dtype=jnp.uint32) + jnp.uint32(3)
        dt_akma = jnp.asarray(0.5 / 48.88821291839, dtype=jnp.float64)
        kT_zero = jnp.asarray(0.0, dtype=jnp.float64)

        pos_sp, mom_sp, _ = entry["jit_run"](
            seeds, jnp.int32(4), dt_akma, kT_zero, tp_one,
            entry["fx_m0"], entry["fy_m0"], entry["fz_m0"],
            entry["box_init_b"], entry["G_init"], entry["G6_init"],
        )
        pos_fl, mom_fl, _ = entry["jit_run"](
            seeds, jnp.int32(4), dt_akma, kT_zero, tp_all,
            entry["fx_m0"], entry["fy_m0"], entry["fz_m0"],
            entry["box_init_b"], entry["G_init"], entry["G6_init"],
        )
        assert np.all(np.isfinite(np.asarray(pos_sp)))
        np.testing.assert_allclose(np.asarray(pos_sp), np.asarray(pos_fl), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(mom_sp), np.asarray(mom_fl), atol=1e-4, rtol=1e-4)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


@pytest.mark.fast
def test_morton_cmm_frequency_zero_one_and_periodic():
    """Verify cmm_frequency=0 emits no cond, cmm_frequency=1 removes COM without cond, and cmm_frequency>1 removes on cadence."""
    bun = _make_test_bundle(cutoff=7.0, seed=31)
    seeds = jnp.asarray([17], dtype=jnp.uint32)
    dt_akma = jnp.asarray(0.5 / 48.88821291839, dtype=jnp.float32)
    kT_val = jnp.asarray(0.596, dtype=jnp.float32)
    n_steps = jnp.int32(4)

    def _build_and_trace(cmm_freq: int):
        ks_cmm = KnobSurface(
            nonbonded=NonbondedControls(
                nonbonded_method="pme",
                cutoff_angstrom=7.0,
                pme_grid_dims=(8, 8, 8),
                pme_order=4,
            ),
            thermostat=ThermostatControls(cmm_frequency=cmm_freq),
        )
        plan = EnsemblePlan.from_bundle(
            bun,
            use_pallas=True,
            use_pallas_pme=True,
            nonbonded_engine="morton_tile_pairs",
            precision="single",
            knob_surface=ks_cmm,
            cmm_frequency=cmm_freq,
        )
        entry = plan._build_morton_soa_runner(
            [bun], integration_prefix=None, gamma=0.0, nl_update_every=2, nb_cfg=None
        )
        assert entry["cmm_frequency"] == cmm_freq
        args = (
            seeds, n_steps, dt_akma, kT_val, entry["tp0"],
            entry["fx_m0"], entry["fy_m0"], entry["fz_m0"],
            entry["box_init_b"], entry["G_init"], entry["G6_init"],
        )
        jaxpr = jax.make_jaxpr(entry["jit_run"])(*args)
        _, mom_out, _ = entry["jit_run"](*args)
        n_real = int(entry["n_reals"][0])
        com_p = np.sum(np.asarray(mom_out[0, :n_real, :]), axis=0)
        return _count_cond_ops(jaxpr), com_p

    cond_0, com_0 = _build_and_trace(0)
    cond_1, com_1 = _build_and_trace(1)
    cond_4, com_4 = _build_and_trace(4)

    # cmm_frequency=0 and cmm_frequency=1 must NOT add extra lax.cond branches vs each other;
    # cmm_frequency=4 adds exactly 1 cadence cond.
    assert cond_1 == cond_0
    assert cond_4 == cond_0 + 1

    # With gamma=0 and random initial momenta, cmm_frequency=0 preserves nonzero COM momentum
    assert float(np.linalg.norm(com_0)) > 1e-2
    # cmm_frequency=1 and cmm_frequency=4 (dividing n_steps=4) remove COM momentum to ~0
    assert float(np.linalg.norm(com_1)) < 1e-4
    assert float(np.linalg.norm(com_4)) < 1e-4

    # Explicit cmm_frequency=0 overrides KnobSurface ThermostatControls default (cmm_frequency=1)
    ks_default_cmm = KnobSurface(
        nonbonded=NonbondedControls(nonbonded_method="prolate_pme", cutoff_angstrom=7.0, pme_grid_dims=(8, 8, 8)),
    )
    plan_override = EnsemblePlan.from_bundle(
        bun,
        use_pallas=True,
        use_pallas_pme=True,
        nonbonded_engine="morton_tile_pairs",
        precision="single",
        knob_surface=ks_default_cmm,
        cmm_frequency=0,
    )
    entry_ov = plan_override._build_morton_soa_runner(
        [bun], integration_prefix=None, gamma=0.0, nl_update_every=2, nb_cfg=None
    )
    assert entry_ov["cmm_frequency"] == 0
